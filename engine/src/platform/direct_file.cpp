// src/platform/direct_file.cpp - see include/strata/platform/direct_file.hpp.
#include "strata/platform/direct_file.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <atomic>
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::platform {

double now_us() {
    using namespace std::chrono;
    return (double) duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

namespace {
/// A queued read: `submit` only queues it; the pool's threads issue it (perf-review C-4 / F-2).  One thread
/// issuing every read was the limit of the n-gram table's prompt reads: ~12 us of kernel time per read, ~80K
/// reads/s, while an NVMe drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

/// The number of issuing threads: STRATA_IO_THREADS, else 4 (Windows: overlapped submits) / 16 (Linux: each
/// thread does one blocking pread, so the thread count is the queue depth).
int io_threads(int dflt) {
    const char* v = std::getenv("STRATA_IO_THREADS");
    const int n = v ? std::atoi(v) : dflt;
    return std::clamp(n, 1, 64);
}
}  // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
/// One in-flight request. The OVERLAPPED must be the first member so a completion packet's OVERLAPPED*
/// converts back to the request.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
};
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    uint64_t size = 0;
    uint32_t sector_align = 4096;
    std::mutex mu;                      // everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // requests that completed without a port packet (EOF) or failed
    std::deque<Pending> queue;          // submitted, not yet issued
    std::condition_variable cv;
    bool stop = false;
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = (DWORD) (p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = (DWORD) (p.offset >> 32);
        r->tag = p.tag;
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                // at or past end of file: a zero-byte completion; anything else: a failed one
                immediate.push_back(Completion{p.tag, 0, e == ERROR_HANDLE_EOF});
                PostQueuedCompletionStatus(port, 0, 0, nullptr);   // wake a waiter to collect it
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    for (Req* r : impl_->all_reqs) delete r;
    delete impl_;
}

namespace {
// The path as a wide string in code page `cp`; empty when the bytes are not valid there (strict for UTF-8, so an ANSI path is not read as UTF-8 with U+FFFD in it) or the path is empty.
std::wstring wide_path_in(const std::string& path, UINT cp) {
    const DWORD flags = cp == CP_UTF8 ? MB_ERR_INVALID_CHARS : 0;
    const int n = MultiByteToWideChar(cp, flags, path.c_str(), -1, nullptr, 0);
    if (n <= 1) return std::wstring();
    std::wstring w((size_t) n, L'\0');
    if (MultiByteToWideChar(cp, flags, path.c_str(), -1, w.data(), n) <= 0) return std::wstring();
    w.resize((size_t) n - 1);
    return w;
}
}  // namespace

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
    // #8132: a path that came in through argv is in the system's ANSI code page (the Control starts the engine with a wide command line, Windows hands main() the narrow form, and the trunk
    // and the other files are opened with the narrow API in that same code page), so a Chinese or other non-ASCII folder name is not UTF-8 and "D:\<mojibake>\..." was not found (error 3).
    // The path is tried as UTF-8 first (a UTF-8 caller, and every ASCII path, open exactly as before), then, when that file is not there, in the ANSI code page.  A byte string that
    // happens to be valid UTF-8 and also valid ANSI (rare) is found by whichever of the two names a file that exists.
    const std::wstring as_utf8 = wide_path_in(path, CP_UTF8);
    std::wstring as_acp = GetACP() == CP_UTF8 ? std::wstring() : wide_path_in(path, CP_ACP);
    if (as_acp == as_utf8) as_acp.clear();
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    DWORD first_error = ERROR_PATH_NOT_FOUND;
    bool tried = false;
    const std::wstring* const candidates[2] = {&as_utf8, &as_acp};
    for (const std::wstring* wp : candidates) {
        if (wp->empty()) continue;
        impl_->file = CreateFileW(wp->c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (impl_->file != INVALID_HANDLE_VALUE) break;
        if (!tried) first_error = GetLastError();
        tried = true;
    }
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (error " + std::to_string((unsigned long) first_error) + ")";
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz)) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = (uint64_t) sz.QuadPart;
    FILE_STORAGE_INFO fsi{};
    if (GetFileInformationByHandleEx(impl_->file, FileStorageInfo, &fsi, sizeof(fsi))) {
        impl_->sector_align = round_up_sector_alignment(fsi.LogicalBytesPerSector,
                                                        fsi.PhysicalBytesPerSectorForAtomicity);
    } else {
        impl_->sector_align = alignment();
    }
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    // Completions of reads that finish synchronously are still queued to the port, so every issued read
    // produces exactly one packet; `wait` is the only completion path.
    const int n = io_threads(4);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();
    if (impl_->port != nullptr) CloseHandle(impl_->port);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->port = nullptr;
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->size = 0;
    impl_->sector_align = alignment();
    impl_->immediate.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
uint64_t DirectFile::size() const { return impl_->size; }
uint32_t DirectFile::sector_alignment() const { return impl_->sector_align; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    if (!is_open()) { err = "DirectFile: not open"; return false; }
    const uint32_t align = impl_->sector_align;
    if (offset % align || length % align || ((uintptr_t) buffer) % align || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv.notify_one();
    return true;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    int n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        while (n < max && !impl_->immediate.empty()) {
            out[n++] = impl_->immediate.front();
            impl_->immediate.pop_front();
        }
    }
    if (n == max || !is_open()) return n;
    OVERLAPPED_ENTRY entries[64];
    const ULONG want = (ULONG) (max - n < 64 ? max - n : 64);
    ULONG got = 0;
    const DWORD t = timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms;
    if (!GetQueuedCompletionStatusEx(impl_->port, entries, want, &got, n > 0 ? 0 : t, FALSE)) return n;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (ULONG i = 0; i < got; ++i) {
        if (entries[i].lpOverlapped == nullptr) {          // a wake() packet (or an immediate completion's nudge)
            while (n < max && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
            if (n < max) out[n++] = Completion{WAKE_TAG, 0, true};
            continue;
        }
        Req* r = (Req*) entries[i].lpOverlapped;
        const uint32_t status = (uint32_t) r->ov.Internal;   // an NTSTATUS
        Completion c;
        c.tag = r->tag;
        c.bytes = entries[i].dwNumberOfBytesTransferred;
        // STATUS_END_OF_FILE (0xC0000011) is a legal short read at the table's last page.
        c.ok = status == 0 || status == 0xC0000011u;
        out[n++] = c;
        impl_->free_reqs.push_back(r);
    }
    return n;
}

void DirectFile::wake() {
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, 0, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX
#if defined(__linux__)
namespace {
// Opt-in raw-syscall Linux io_uring backend (STRATA_IO_URING=1): zero extra link dependencies, zero pread
// worker threads fighting on aux_cpus, and batched SQE submission (one io_uring_enter per PleReader batch).
struct UringState {
    int ring_fd = -1;
    int efd = -1;
    void* sq_ptr = MAP_FAILED;
    size_t sq_map_sz = 0;
    void* cq_ptr = MAP_FAILED;
    size_t cq_map_sz = 0;
    bool single_mmap = false;
    struct io_uring_sqe* sqes = nullptr;
    size_t sqes_sz = 0;

    uint32_t* sq_head = nullptr;
    uint32_t* sq_tail = nullptr;
    uint32_t* sq_mask = nullptr;
    uint32_t* sq_array = nullptr;
    uint32_t sq_entries = 0;

    uint32_t* cq_head = nullptr;
    uint32_t* cq_tail = nullptr;
    uint32_t* cq_mask = nullptr;
    struct io_uring_cqe* cqes = nullptr;

    uint32_t sq_pending = 0;
    bool poll_armed = false;

    static bool enabled() {
        static const bool on = [] {
            const char* v = std::getenv("STRATA_IO_URING");
            return v != nullptr && v[0] == '1';
        }();
        return on;
    }

    static int sys_setup(uint32_t entries, struct io_uring_params* p) {
        return (int) syscall(__NR_io_uring_setup, entries, p);
    }
    static int sys_enter(int fd, uint32_t to_submit, uint32_t min_complete, uint32_t flags) {
        return (int) syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, (size_t) 0);
    }

    bool open_ring(uint32_t want_entries) {
        close_ring();
        struct io_uring_params p{};
        int fd = sys_setup(want_entries, &p);
        if (fd < 0) return false;
        ring_fd = fd;
        single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
        sq_map_sz = (size_t) p.sq_off.array + (size_t) p.sq_entries * sizeof(uint32_t);
        cq_map_sz = (size_t) p.cq_off.cqes + (size_t) p.cq_entries * sizeof(struct io_uring_cqe);
        if (single_mmap) {
            if (cq_map_sz > sq_map_sz) sq_map_sz = cq_map_sz;
            cq_map_sz = sq_map_sz;
        }
        sq_ptr = mmap(nullptr, sq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { close_ring(); return false; }
        if (single_mmap) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_map_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { close_ring(); return false; }
        }
        sqes_sz = (size_t) p.sq_entries * sizeof(struct io_uring_sqe);
        void* sqe_mem = mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqe_mem == MAP_FAILED) { close_ring(); return false; }
        sqes = static_cast<struct io_uring_sqe*>(sqe_mem);

        auto* sb = static_cast<uint8_t*>(sq_ptr);
        auto* cb = static_cast<uint8_t*>(cq_ptr);
        sq_head = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
        sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
        sq_mask = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
        sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
        sq_entries = p.sq_entries;

        cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
        cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
        cq_mask = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
        cqes = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);

        efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (efd < 0) { close_ring(); return false; }
        sq_pending = 0;
        poll_armed = false;
        arm_wake_poll();
        return true;
    }

    void close_ring() {
        if (efd >= 0) { ::close(efd); efd = -1; }
        if (sqes != nullptr) { munmap(sqes, sqes_sz); sqes = nullptr; sqes_sz = 0; }
        if (!single_mmap && cq_ptr != MAP_FAILED) { munmap(cq_ptr, cq_map_sz); }
        cq_ptr = MAP_FAILED; cq_map_sz = 0;
        if (sq_ptr != MAP_FAILED) { munmap(sq_ptr, sq_map_sz); sq_ptr = MAP_FAILED; sq_map_sz = 0; }
        if (ring_fd >= 0) { ::close(ring_fd); ring_fd = -1; }
        single_mmap = false;
        sq_pending = 0;
        poll_armed = false;
    }

    struct io_uring_sqe* acquire_sqe() {
        uint32_t tail = *sq_tail;
        uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        if (tail - head >= sq_entries) {
            if (!flush_sq(0)) return nullptr;
            tail = *sq_tail;
            head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            if (tail - head >= sq_entries) return nullptr;
        }
        const uint32_t idx = tail & *sq_mask;
        sq_array[idx] = idx;
        struct io_uring_sqe* sqe = &sqes[idx];
        std::memset(sqe, 0, sizeof(*sqe));
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
        ++sq_pending;
        return sqe;
    }

    bool flush_sq(uint32_t min_complete) {
        const uint32_t flags = min_complete > 0 ? IORING_ENTER_GETEVENTS : 0u;
        while (sq_pending > 0 || min_complete > 0) {
            const uint32_t sub = sq_pending;
            const int r = sys_enter(ring_fd, sub, min_complete, flags);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if ((uint32_t) r >= sq_pending) sq_pending = 0;
            else sq_pending -= (uint32_t) r;
            if (min_complete > 0) {
                const uint32_t h = *cq_head;
                const uint32_t t = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                if (t - h >= min_complete) break;
            } else if (sq_pending == 0) {
                break;
            }
        }
        return true;
    }

    void arm_wake_poll() {
        if (poll_armed || ring_fd < 0 || efd < 0) return;
        struct io_uring_sqe* sqe = acquire_sqe();
        if (sqe == nullptr) return;
        sqe->opcode = IORING_OP_POLL_ADD;
        sqe->fd = efd;
        sqe->poll32_events = POLLIN;
        sqe->user_data = DirectFile::WAKE_TAG;
        poll_armed = true;
    }

    void trigger_wake() {
        if (efd < 0) return;
        const uint64_t one = 1;
        const ssize_t r = ::write(efd, &one, sizeof(one));
        (void) r;
    }

    void drain_wake() {
        if (efd < 0) return;
        uint64_t val = 0;
        const ssize_t r = ::read(efd, &val, sizeof(val));
        (void) r;
    }
};
}  // namespace
#endif

// perf-review F-2: a pool of threads, each doing blocking O_DIRECT preads, so reads run in parallel (the thread
// count is the queue depth).  It replaced one synchronous pread inside `submit`, which read the n-gram table's
// rows one at a time.
struct DirectFile::Impl {
    int fd = -1;
    uint64_t size = 0;
    uint32_t sector_align = 4096;
#if defined(__linux__)
    bool use_uring = false;
    UringState uring;
#endif
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    std::vector<std::thread> pool;

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            const ssize_t got = pread(fd, p.buffer, p.length, (off_t) p.offset);
            lk.lock();
            done.push_back(Completion{p.tag, got < 0 ? 0u : (uint32_t) got, got >= 0});
            cv_done.notify_all();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
#if defined(__APPLE__)   // macOS has no O_DIRECT: F_NOCACHE keeps the reads out of the unified buffer cache
    impl_->fd = ::open(path.c_str(), O_RDONLY);
    if (impl_->fd >= 0 && fcntl(impl_->fd, F_NOCACHE, 1) != 0) { ::close(impl_->fd); impl_->fd = -1; }
#else
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
#endif
    if (impl_->fd < 0) { err = "DirectFile: cannot open " + path; return false; }
    struct stat st;
    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = (uint64_t) st.st_size;
#if defined(__linux__)
    if (UringState::enabled() && impl_->uring.open_ring(2048)) {
        impl_->use_uring = true;
        return true;
    }
    impl_->use_uring = false;
#endif
    const int n = io_threads(16);
    for (int i = 0; i < n; ++i) impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    return true;
}

void DirectFile::close() {
#if defined(__linux__)
    if (impl_->use_uring) {
        impl_->uring.close_ring();
        impl_->use_uring = false;
    }
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->size = 0;
    impl_->done.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
uint64_t DirectFile::size() const { return impl_->size; }
uint32_t DirectFile::sector_alignment() const { return impl_->sector_align; }

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const uint32_t align = impl_->sector_align;
    if (offset % align || length % align || ((uintptr_t) buffer) % align || length == 0) {
        err = "DirectFile: unaligned request";
        return false;
    }
#if defined(__linux__)
    if (impl_->use_uring) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        struct io_uring_sqe* sqe = impl_->uring.acquire_sqe();
        if (sqe == nullptr) { err = "DirectFile: io_uring submission queue full"; return false; }
        sqe->opcode = IORING_OP_READ;
        sqe->fd = impl_->fd;
        sqe->off = offset;
        sqe->addr = (uint64_t) (uintptr_t) buffer;
        sqe->len = length;
        sqe->user_data = tag;
        return true;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queue.push_back(Pending{offset, buffer, length, tag});
    }
    impl_->cv_work.notify_one();
    return true;
}

void DirectFile::wake() {
#if defined(__linux__)
    if (impl_->use_uring) {
        impl_->uring.trigger_wake();
        return;
    }
#endif
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.push_back(Completion{WAKE_TAG, 0, true});
    impl_->cv_done.notify_all();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
#if defined(__linux__)
    if (impl_->use_uring) {
        auto reap = [&]() -> int {
            UringState& u = impl_->uring;
            uint32_t head = *u.cq_head;
            const uint32_t tail = __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE);
            int n = 0;
            bool need_rearm = false;
            while (head != tail && n < max) {
                const struct io_uring_cqe& cqe = u.cqes[head & *u.cq_mask];
                if (cqe.user_data == WAKE_TAG) {
                    u.poll_armed = false;
                    u.drain_wake();
                    need_rearm = true;
                    out[n++] = Completion{WAKE_TAG, 0, true};
                } else {
                    const int32_t res = cqe.res;
                    out[n++] = Completion{cqe.user_data, res < 0 ? 0u : (uint32_t) res, res >= 0};
                }
                ++head;
            }
            if (n > 0) __atomic_store_n(u.cq_head, head, __ATOMIC_RELEASE);
            if (need_rearm) {
                u.arm_wake_poll();
                (void) u.flush_sq(0);
            }
            return n;
        };
        {
            std::lock_guard<std::mutex> lk(impl_->mu);
            impl_->uring.arm_wake_poll();
            if (impl_->uring.sq_pending > 0 && timeout_ms >= 0) {
                (void) impl_->uring.flush_sq(0);
            }
            int n = reap();
            if (n > 0 || timeout_ms == 0) {
                if (impl_->uring.sq_pending > 0) (void) impl_->uring.flush_sq(0);
                return n;
            }
            if (timeout_ms < 0) {
                (void) impl_->uring.flush_sq(1);
                return reap();
            }
        }
        struct pollfd pfd{};
        pfd.fd = impl_->uring.ring_fd;
        pfd.events = POLLIN;
        int pr = 0;
        do {
            pr = ::poll(&pfd, 1, timeout_ms);
        } while (pr < 0 && errno == EINTR);
        std::lock_guard<std::mutex> lk(impl_->mu);
        return reap();
    }
#endif
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}
#endif

}  // namespace strata::platform
