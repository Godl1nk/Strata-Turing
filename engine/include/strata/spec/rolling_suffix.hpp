// include/strata/spec/rolling_suffix.hpp - Persistent cross-request rolling suffix cache (zero GPU cost, lossless).
//
// Ported from zongxinqian/strata-ampere (MIT, commits c97837249 & a60ca2164), gated opt-in via STRATA_SUFFIX_CACHE=1.
// Unlike the per-request `SuffixDrafter` (which resets on every new request), `RollingSuffixSource` persists committed
// tokens (prompts and accepted outputs) across requests in a bounded ring-compacted trigram index (~10 MiB RAM at
// 256K tokens). Verification still accepts only exact target-model matches, so output tokens remain 100% lossless.
#pragma once

#include "strata/spec/draft_source.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <filesystem>
#include <process.h>
#endif

namespace strata::spec {

class RollingSuffixSource final : public DraftSource {
public:
    explicit RollingSuffixSource(int min_match = 4, int max_match = 64, size_t capacity_tokens = 1u << 18)
        : min_match_(std::max(3, min_match)),
          cap_(std::max<size_t>(capacity_tokens, 8192)),
          d_(std::max(3, min_match), max_match, std::max<size_t>(capacity_tokens, 8192)) {
        // propose_query() reads the trigram hash table, so keep the cross-request rolling cache in hash-table mode
        // even when global SAM mode is enabled (Mac / AMD / RTX 30 fast defaults or STRATA_R9700_Q4_SAM=1).
        d_.set_sam_mode(false);
    }

    const char* name() const override { return "rolling-suffix"; }

    /// Persists across requests (intentional no-op on request reset).
    void reset() override {}

    /// Intentionally ignores per-token streaming inside extra_sources_append; committed turns are bulk-committed via
    /// `commit_turn()` at request end so current-request `SuffixDrafter` handles in-request recency with zero duplication.
    void append(const int32_t* tokens, size_t n) override { (void) tokens; (void) n; }

    /// Bulk-append committed tokens from a finished request (prompt + accepted outputs), compacting to the most recent
    /// half whenever the index approaches capacity so load factor stays <= 0.5 indefinitely.
    void commit_turn(const int32_t* tokens, size_t n) {
        if (tokens == nullptr || n == 0) return;
        const size_t headroom = std::min<size_t>(4096, cap_ / 8);
        if (n >= cap_ - headroom) {
            d_.reset();
            const size_t keep = cap_ / 2;
            d_.append(tokens + (n - keep), keep);
            return;
        }
        if (d_.size() + n >= cap_ - headroom) {
            const size_t keep = std::min(d_.size(), cap_ / 2);
            d_.compact_keep_recent(keep);
        }
        d_.append(tokens, n);
    }

    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override {
        (void) n_pending;
        const int k = d_.propose_query(tail, n_tail, max_k, out);
        *match = k > 0 ? d_.last_match() : 0;
        return k;
    }

    /// Direct query for primary suffix lookup fallback (when current-request suffix lookup misses or has a shorter match).
    int propose_direct(const int32_t* tail, int n_tail, int max_k, int32_t* out, int* match) {
        const int k = d_.propose_query(tail, n_tail, max_k, out);
        const int m = k > 0 ? d_.last_match() : 0;
        if (m < min_match_) {
            if (match) *match = 0;
            return 0;
        }
        if (match) *match = m;
        return k;
    }

    /// Atomically persist committed token history to disk:
    /// STRSFX02 header = magic[8] + u64 model_fp + i32 n_vocab + u32 flags(0) + u64 count + int32[count].
    bool save_file(const std::string& path, uint64_t model_fp = 0, int32_t n_vocab = 0) const {
        if (path.empty()) return false;
        const auto& h = d_.history();
        if (h.empty()) return true;
        static constexpr char kMagic[8] = {'S', 'T', 'R', 'S', 'F', 'X', '0', '2'};
        const uint64_t count = static_cast<uint64_t>(std::min(h.size(), cap_));
        const uint32_t flags = 0;
        const int32_t* ptr = h.data() + (h.size() - static_cast<size_t>(count));
#if !defined(_WIN32)
        const std::string tmp = path + ".tmp." + std::to_string(static_cast<long long>(::getpid()));
        (void) ::unlink(tmp.c_str());
        const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) return false;
        auto write_all = [&](const void* buf, size_t n) -> bool {
            const uint8_t* p = static_cast<const uint8_t*>(buf);
            while (n > 0) {
                const ssize_t w = ::write(fd, p, n);
                if (w <= 0) return false;
                p += w;
                n -= static_cast<size_t>(w);
            }
            return true;
        };
        const bool ok = write_all(kMagic, sizeof(kMagic)) &&
                        write_all(&model_fp, sizeof(model_fp)) &&
                        write_all(&n_vocab, sizeof(n_vocab)) &&
                        write_all(&flags, sizeof(flags)) &&
                        write_all(&count, sizeof(count)) &&
                        write_all(ptr, static_cast<size_t>(count) * sizeof(int32_t));
        const int rc = ::close(fd);
        if (!ok || rc != 0) {
            (void) ::unlink(tmp.c_str());
            return false;
        }
        if (::rename(tmp.c_str(), path.c_str()) != 0) {
            (void) ::unlink(tmp.c_str());
            return false;
        }
        return true;
#else
        const std::string tmp = path + ".tmp." + std::to_string(::_getpid());
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return false;
            f.write(kMagic, sizeof(kMagic));
            f.write(reinterpret_cast<const char*>(&model_fp), sizeof(model_fp));
            f.write(reinterpret_cast<const char*>(&n_vocab), sizeof(n_vocab));
            f.write(reinterpret_cast<const char*>(&flags), sizeof(flags));
            f.write(reinterpret_cast<const char*>(&count), sizeof(count));
            f.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(count * sizeof(int32_t)));
            if (!f.good()) {
                f.close();
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                return false;
            }
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            std::filesystem::remove(path, ec);
            ec.clear();
            std::filesystem::rename(tmp, path, ec);
            if (ec) {
                std::filesystem::remove(tmp, ec);
                return false;
            }
        }
        return true;
#endif
    }

    /// Restore committed token history from save_file(). Checks model_fp (when expected != 0) and token bounds
    /// [0, n_vocab) (when n_vocab > 0). If file holds more tokens than cap_, loads the newest cap_ tokens instead of failing.
    bool load_file(const std::string& path, uint64_t expected_fp = 0, int32_t n_vocab = 0) {
        if (path.empty()) return false;
        static constexpr char kMagicV2[8] = {'S', 'T', 'R', 'S', 'F', 'X', '0', '2'};
        static constexpr char kMagicV1[8] = {'S', 'T', 'R', 'S', 'F', 'X', '0', '1'};
        constexpr uint64_t kMaxFileTokens = 16ull << 20;   // 64 MiB sanity bound
        auto validate_tokens = [&](const std::vector<int32_t>& buf) -> bool {
            for (int32_t t : buf) {
                if (t < 0 || (n_vocab > 0 && t >= n_vocab)) return false;
            }
            return true;
        };
#if !defined(_WIN32)
        const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
        if (fd < 0) return false;
        struct stat st {};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid()) {
            (void) ::close(fd);
            return false;
        }
        auto read_all = [&](void* buf, size_t n) -> bool {
            uint8_t* p = static_cast<uint8_t*>(buf);
            while (n > 0) {
                const ssize_t r = ::read(fd, p, n);
                if (r <= 0) return false;
                p += r;
                n -= static_cast<size_t>(r);
            }
            return true;
        };
        char magic[8] = {};
        if (!read_all(magic, sizeof(magic))) { (void) ::close(fd); return false; }
        uint64_t hdr_bytes = 0, count = 0;
        if (std::memcmp(magic, kMagicV2, sizeof(kMagicV2)) == 0) {
            uint64_t file_fp = 0;
            int32_t file_vocab = 0;
            uint32_t flags = 0;
            if (!read_all(&file_fp, sizeof(file_fp)) || !read_all(&file_vocab, sizeof(file_vocab)) ||
                !read_all(&flags, sizeof(flags)) || !read_all(&count, sizeof(count)) || flags != 0) {
                (void) ::close(fd);
                return false;
            }
            if (expected_fp != 0 && file_fp != expected_fp) { (void) ::close(fd); return false; }
            if (n_vocab > 0 && file_vocab > 0 && file_vocab != n_vocab) { (void) ::close(fd); return false; }
            hdr_bytes = 32u;
        } else if (std::memcmp(magic, kMagicV1, sizeof(kMagicV1)) == 0) {
            if (expected_fp != 0 || !read_all(&count, sizeof(count))) { (void) ::close(fd); return false; }
            hdr_bytes = 16u;
        } else {
            (void) ::close(fd);
            return false;
        }
        if (count == 0 || count > kMaxFileTokens ||
            static_cast<uint64_t>(st.st_size) != hdr_bytes + count * sizeof(int32_t)) {
            (void) ::close(fd);
            return false;
        }
        const uint64_t keep = std::min<uint64_t>(count, static_cast<uint64_t>(cap_));
        const uint64_t skip = count - keep;
        if (skip > 0 && ::lseek(fd, static_cast<off_t>(skip * sizeof(int32_t)), SEEK_CUR) < 0) {
            (void) ::close(fd);
            return false;
        }
        std::vector<int32_t> buf(static_cast<size_t>(keep));
        const bool ok = read_all(buf.data(), buf.size() * sizeof(int32_t));
        (void) ::close(fd);
        if (!ok || !validate_tokens(buf)) return false;
        commit_turn(buf.data(), buf.size());
        return true;
#else
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        if (!f.read(magic, sizeof(magic))) return false;
        uint64_t count = 0;
        if (std::memcmp(magic, kMagicV2, sizeof(kMagicV2)) == 0) {
            uint64_t file_fp = 0;
            int32_t file_vocab = 0;
            uint32_t flags = 0;
            if (!f.read(reinterpret_cast<char*>(&file_fp), sizeof(file_fp)) ||
                !f.read(reinterpret_cast<char*>(&file_vocab), sizeof(file_vocab)) ||
                !f.read(reinterpret_cast<char*>(&flags), sizeof(flags)) ||
                !f.read(reinterpret_cast<char*>(&count), sizeof(count)) || flags != 0) {
                return false;
            }
            if (expected_fp != 0 && file_fp != expected_fp) return false;
            if (n_vocab > 0 && file_vocab > 0 && file_vocab != n_vocab) return false;
        } else if (std::memcmp(magic, kMagicV1, sizeof(kMagicV1)) == 0) {
            if (expected_fp != 0 || !f.read(reinterpret_cast<char*>(&count), sizeof(count))) return false;
        } else {
            return false;
        }
        if (count == 0 || count > kMaxFileTokens) return false;
        const uint64_t keep = std::min<uint64_t>(count, static_cast<uint64_t>(cap_));
        const uint64_t skip = count - keep;
        if (skip > 0) f.seekg(static_cast<std::streamoff>(skip * sizeof(int32_t)), std::ios::cur);
        std::vector<int32_t> buf(static_cast<size_t>(keep));
        if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(int32_t)))) {
            return false;
        }
        if (!validate_tokens(buf)) return false;
        commit_turn(buf.data(), buf.size());
        return true;
#endif
    }

    size_t size() const { return d_.size(); }
    size_t capacity() const { return cap_; }
    int min_match() const { return min_match_; }

private:
    int min_match_;
    size_t cap_;
    SuffixDrafter d_;
};

}  // namespace strata::spec
