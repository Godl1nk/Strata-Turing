// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#define NC_MMPROJ_STB_IMPL
#include "nc_mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#ifdef __linux__
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist for NVIDIA sm_80+ by default (and opt-in sm_70/sm_75 FP16-TC via STRATA_NC_SM75_TC=1).
// HIP reports gfx906 as "sm_90" (major 9), so a plain sm_version >= 80 check would select kernels that are compiled out on HIP.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}

static inline bool nc_tc_ok_cfg(int sm, bool allow_sm75) {
#if defined(STRATA_USE_HIP)
    (void)sm; (void)allow_sm75; return false;
#else
    return sm >= 80 || (allow_sm75 && sm >= 70);
#endif
}

static inline bool nc_env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    struct HostArena {
        uint8_t* ptr = nullptr;
        size_t   bytes = 0;
        bool     pinned = false;
        void reset() {
            if (!ptr) return;
            if (pinned) cudaFreeHost(ptr);
            else delete[] ptr;
            ptr = nullptr; bytes = 0; pinned = false;
        }
        void alloc(size_t nb, bool try_pin) {
            reset();
            if (nb == 0) return;
            if (try_pin) {
                void* p = nullptr;
                if (cudaHostAlloc(&p, nb, cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
                    ptr = static_cast<uint8_t*>(p);
                    bytes = nb;
                    pinned = true;
                    return;
                }
                cudaGetLastError();
            }
            ptr = new uint8_t[nb];
            bytes = nb;
            pinned = false;
        }
        uint8_t* get() const { return ptr; }
        explicit operator bool() const { return ptr != nullptr; }
        HostArena() = default;
        ~HostArena() { reset(); }
        HostArena(const HostArena&) = delete;
        HostArena& operator=(const HostArena&) = delete;
        HostArena(HostArena&& o) noexcept : ptr(o.ptr), bytes(o.bytes), pinned(o.pinned) {
            o.ptr = nullptr; o.bytes = 0; o.pinned = false;
        }
        HostArena& operator=(HostArena&& o) noexcept {
            if (this != &o) {
                reset();
                ptr = o.ptr; bytes = o.bytes; pinned = o.pinned;
                o.ptr = nullptr; o.bytes = 0; o.pinned = false;
            }
            return *this;
        }
    };
    HostArena host_arena;
    size_t host_arena_bytes = 0;
    bool host_pinned = false;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    // STRATA_NC_EXPERT_PLAN (empty / null / 0 when off): this layer's slot offsets in the shared elastic pool, the
    // use counts learned in earlier runs, and how many of the last slots hold the layer's coldest GPU experts.
    std::vector<size_t> slot_off;
    const uint64_t* learned_use = nullptr;
    int gpu_tail = 0;
    uint64_t lru_clock = 0;
    uint64_t heat_rows = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    // How much this expert is used: this run's lookups plus what earlier runs learned (weighted as unload() saves it).
    uint64_t expert_use(int e) const {
        return profile_hits[(size_t)e] + (learned_use ? learned_use[e] * 7u / 8u : 0u);
    }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const {
        return d_expert_pool + (slot_off.empty() ? (size_t)slot * eb.total() : slot_off[(size_t)slot]);
    }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    void* d_cublas_ws = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW)
    static constexpr int COLD_STAGE_BUFS = 2;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    size_t         idx_scores_elems = 0;
    uint32_t*      d_idx_topk_scratch = nullptr;
    size_t         idx_topk_scratch_row_stride = 0;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    // MTP verify rollback descriptors of this GPU's GDP blocks (built on the first rollback)
    NcRollbackDesc* d_rb_desc = nullptr;
    int    n_rb_desc = 0;
    size_t rb_max_bytes = 0;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
    cudaEvent_t     ev_emb_copy = nullptr;
    bool            emb_copy_pending = false;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    NcLinearWeight output_w_draft; // opt-in STRATA_NC_DRAFT_LM_Q4=1: Q4_0 shadow copy used strictly for MTP draft steps
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // Batched GPU min_p compact speculative sampling staging (STRATA_NC_GPU_SPEC_SAMPLE=1)
    static constexpr int SPEC_MAX_ROWS = 6;
    static constexpr int SPEC_EXTRA_MAX = 4096;
    NcSpecRowFast* d_spec_fast = nullptr;
    NcSpecRowFast* h_spec_fast = nullptr;
    float*         d_spec_blk_val = nullptr;
    int32_t*       d_spec_blk_id = nullptr;
    float*         d_spec_extra_val = nullptr;
    int32_t*       d_spec_extra_id = nullptr;
    float*         h_spec_extra_val = nullptr;
    int32_t*       h_spec_extra_id = nullptr;
    int32_t*       h_pred_pinned = nullptr;

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    cudaEvent_t ev_refill = nullptr;     // STRATA_NC_EXPERT_PLAN: the copies of refill_elastic_experts
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
            if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
            if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
            if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
            if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
            if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
            if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
            d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
            d_cold_tok[i] = nullptr; d_cold_wt[i] = nullptr;
        }
        cold_stage_slots = 0;
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        if (ev_refill) { cudaEventDestroy(ev_refill); ev_refill = nullptr; }
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_group_pkt);
        free_host(h_router_d2h);
        free_host(h_spec_fast);
        free_host(h_spec_extra_val);
        free_host(h_spec_extra_id);
        free_host(h_pred_pinned);
        output_w_draft = NcLinearWeight{};
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        for (auto& kv : seg_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        seg_graphs.clear();
        seg_graph_bad.clear();
        if (d_rb_desc) { cudaFree(d_rb_desc); d_rb_desc = nullptr; }
        n_rb_desc = 0;
        rb_max_bytes = 0;
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        h2d_groups_pending = false;
        if (ev_emb_copy) { cudaEventDestroy(ev_emb_copy); ev_emb_copy = nullptr; }
        emb_copy_pending = false;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (d_cublas_ws) { cudaFree(d_cublas_ws); d_cublas_ws = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    bool p2p_ok = false; // opt-in STRATA_NC_PEER_P2P=1: bidirectional NVLink/PCIe P2P enabled between primary and peer
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    // Opt-in STRATA_NC_PEER_COLD_PREFILL: ping-pong PCIe staging on Peer GPU 1 for heaviest cold experts
    static constexpr int COLD_STAGE_BUFS = 2;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuGroupPacket* d_group_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;
    GpuGroupPacket* h_group_pkt = nullptr;
    int group_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (copy_stream) cudaStreamSynchronize(copy_stream);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            for (int i = 0; i < COLD_STAGE_BUFS; ++i) {
                if (ev_cold_copy[i])    { cudaEventDestroy(ev_cold_copy[i]); ev_cold_copy[i] = nullptr; }
                if (ev_cold_compute[i]) { cudaEventDestroy(ev_cold_compute[i]); ev_cold_compute[i] = nullptr; }
                if (h_cold_stage[i])    { cudaFreeHost(h_cold_stage[i]); h_cold_stage[i] = nullptr; }
                if (h_cold_groups[i])   { cudaFreeHost(h_cold_groups[i]); h_cold_groups[i] = nullptr; }
                if (h_cold_tok[i])      { cudaFreeHost(h_cold_tok[i]); h_cold_tok[i] = nullptr; }
                if (h_cold_wt[i])       { cudaFreeHost(h_cold_wt[i]); h_cold_wt[i] = nullptr; }
                d_cold_stage[i] = nullptr; d_cold_groups[i] = nullptr;
                d_cold_tok[i] = nullptr; d_cold_wt[i] = nullptr;
            }
            cold_stage_slots = 0;
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt); free_host(h_group_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcMmprojEncoder mmproj;
    bool is_gguf = false;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    uint16_t* h_emb_stage = nullptr;       // pinned
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    bool seg_graphs_on = false;     // --cuda-graph / STRATA_NC_CUDA_GRAPH
    bool capturing = false;         // a segment is being captured on the current GPU's stream
    bool defer_final_sync = false;  // MTP verify: forward_tokens leaves the last stream sync to the caller

    // Run `body` (work enqueued on g.stream only, no host waits) as a CUDA graph keyed by `key`: captured on first
    // use, replayed after. A capture that fails (an op that cannot be captured) marks the key and runs eagerly.
    // False only when a graph launch fails: the segment did not run and the caller must stop.
    template <class F>
    bool run_segment(GpuCtx& g, uint64_t key, F&& body, std::string& err) {
        auto it = g.seg_graphs.find(key);
        if (it == g.seg_graphs.end()) {
            if (g.seg_graph_bad.count(key)) { body(); return true; }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            cudaError_t e = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
            if (e == cudaSuccess) {
                capturing = true;
                body();
                capturing = false;
                e = cudaStreamEndCapture(g.stream, &graph);
            }
            if (e == cudaSuccess && graph != nullptr) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);   // CUDA 11.8+
            if (graph) cudaGraphDestroy(graph);
            if (e != cudaSuccess || exec == nullptr) {
                cudaGetLastError();
                if (exec) cudaGraphExecDestroy(exec);
                g.seg_graph_bad.insert(key);
                std::fprintf(stderr, "[nc] --cuda-graph: segment %llx not capturable (%s), runs without a graph\n",
                             (unsigned long long)key, cudaGetErrorString(e));
                body();
                return true;
            }
            it = g.seg_graphs.emplace(key, exec).first;
        }
        const cudaError_t le = cudaGraphLaunch(it->second, g.stream);
        if (le != cudaSuccess) {
            err = std::string("--cuda-graph: segment launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        return true;
    }
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int f16_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        NcCheckpointKind kind = NcCheckpointKind::TurnEnd;
        uint64_t last_used = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;

        size_t total_bytes() const {
            size_t b = (tokens.size() + mtp_tokens.size()) * sizeof(int) + saved_last_h.size() * sizeof(uint16_t);
            for (const auto& g : gdp) {
                b += g.q_conv.size() + g.k_conv.size() + g.v_conv.size() + g.ssm.size();
            }
            return b;
        }
    };
    struct ParkedConversation {
        int saved_len = 0;
        int mtp_saved_len = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<PrefixCheckpoint> checkpoints;
        std::vector<uint8_t> dsa_kv;   // per trunk DSA block in blocks[] order: k_cache, v_cache, idx_k_cache
        std::vector<uint8_t> mtp_kv;   // if mtp_saved_len > 0: k_cache, v_cache, idx_k_cache
        uint64_t last_used = 0;

        size_t total_bytes() const {
            size_t b = dsa_kv.size() + mtp_kv.size() + (tokens.size() + mtp_tokens.size()) * sizeof(int);
            for (const auto& c : checkpoints) b += c.total_bytes();
            return b;
        }
    };
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    // The first slots of a layer that lie whole inside `mapped_b` bytes of the pool (offsets ascend with the slot).
    static int slots_within(const MoeLayerWeights& m, int max_slots, uint64_t mapped_b) {
        int n = max_slots;
        while (n > 0 && m.slot_off[(size_t)n - 1] + m.eb.total() > mapped_b) --n;
        return n;
    }

    // STRATA_NC_EXPERT_PLAN: the pool is about to end at `mapped_b`. An expert in a slot past that point moves over a
    // less used one that stays, so what leaves the GPU is the layer's least used expert. The GPU is drained here.
    static void keep_used_experts(GpuCtx& g, uint64_t mapped_b) {
        bool copied = false;
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->slot_off.empty()) continue;
            const int keep = slots_within(*mp, mp->vram_slots, mapped_b);
            for (int s = keep; s < mp->vram_slots; ++s) {
                const int e = mp->slot_to_expert[(size_t)s];
                if (e < 0) continue;
                int to = -1;
                uint64_t least = mp->expert_use(e);
                for (int t = 0; t < keep; ++t) {
                    const int o = mp->slot_to_expert[(size_t)t];
                    const uint64_t u = o >= 0 ? mp->expert_use(o) : 0;
                    if (o < 0 || u < least) { to = t; least = u; }
                    if (o < 0) break;
                }
                if (to < 0) continue;
                if (cudaMemcpyAsync(mp->gpu_slot_base(to, mp->eb), mp->gpu_slot_base(s, mp->eb), mp->eb.total(),
                                    cudaMemcpyDeviceToDevice, g.stream) != cudaSuccess) continue;
                copied = true;
                const int o = mp->slot_to_expert[(size_t)to];
                if (o >= 0) mp->expert_to_slot[(size_t)o] = -1;
                mp->expert_to_slot[(size_t)e] = to;
                mp->slot_to_expert[(size_t)to] = e;
                mp->slot_last_use[(size_t)to] = mp->slot_last_use[(size_t)s];
                mp->slot_to_expert[(size_t)s] = -1;
            }
        }
        if (copied) cudaStreamSynchronize(g.stream);
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const size_t off_b = g.elastic_moe_off[i];
            const int max_sl = g.elastic_moe_max_slots[i];
            const size_t eb_tot = mp->eb.total();
            int new_sl = 0;
            if (!mp->slot_off.empty()) {
                new_sl = slots_within(*mp, max_sl, mapped_b);
            } else if (mapped_b > off_b && eb_tot > 0) {
                new_sl = (int)std::min<uint64_t>((uint64_t)max_sl, (mapped_b - off_b) / eb_tot);
            }
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    static uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        keep_used_experts(g, (uint64_t)(mapped_n - 1) * g.elastic_exp_vmm.granularity());
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) return 0;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    static bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, size_t reserve_bytes, std::string& err) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        auto take_fn = [&]() -> uint64_t {
            // During runtime elastic KV growth (stats != nullptr), preserve --vram-reserve-gb headroom
            // for cuBLAS / CUDA runtime by borrowing from elastic_exp_vmm BEFORE draining free VRAM to zero (#10711).
            if (stats != nullptr && reserve_bytes > 0) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < reserve_bytes + (size_t)gran) {
                    uint64_t bh = borrow_expert_chunk(g, *stats);
                    if (bh != 0) return bh;
                }
            }
            uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
            if (h != 0) return h;
            return stats ? borrow_expert_chunk(g, *stats) : 0;
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        dc.kv_type = opts.kv_type;
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * cfg.dsa_head_dim * 2)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<__nv_bfloat16*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, 0, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    static void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
        if (g.copy_stream) cudaStreamSynchronize(g.copy_stream);
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) {
                for (int pi = 0; pi < mp->promo_count; ++pi) {
                    const int c = mp->promo_cands[pi];
                    const int sl = mp->promo_slots[pi];
                    if (sl >= 0 && sl < mp->vram_slots && c >= 0 && c < (int)mp->expert_to_slot.size()) {
                        mp->expert_to_slot[(size_t)c] = sl;
                        mp->slot_to_expert[(size_t)sl] = c;
                        mp->slot_last_use[(size_t)sl] = ++mp->lru_clock;
                    }
                }
                mp->promo_in_flight = false;
                mp->promo_count = 0;
            }
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        const size_t reserve_bytes = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, reserve_bytes, err)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    bool reclaim_elastic_vram_for_scratch(GpuCtx& g, size_t want_free_bytes, NcStats& stats) {
        if (g.elastic_exp_vmm.mapped_prefix() <= 0) return false;
        cudaSetDevice(g.dev_id);
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) return false;
        if (fb >= want_free_bytes) return true;
        drain_elastic_gpu(g);
        bool freed_any = false;
        while (fb < want_free_bytes && g.elastic_exp_vmm.mapped_prefix() > 0) {
            uint64_t h = borrow_expert_chunk(g, stats);
            if (h == 0) break;
            nc_vmm_chunk_free(h);
            freed_any = true;
            if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) break;
        }
        return freed_any && fb >= want_free_bytes;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, int keep_tokens = 0) {
        if (!opts.elastic) return;
        const int init_tok = std::min(opts.max_ctx, std::max({256, opts.kv_init_tokens, keep_tokens}));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)prefix_kv.kv_tokens.size() > init_tok) prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)prefix_kv.mtp_kv_tokens.size() > init_tok) prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                checkpoints.end());
        }
    }

    // STRATA_NC_EXPERT_PLAN: after a long chat gave its KV memory back, the returned slots are empty and would fill one
    // miss at a time. Copy the most used experts into them now; the next kernels on g.stream wait for the copies.
    void refill_elastic_experts(bool quiet) {
        for (auto& g : gpus) {
            bool empty = false;
            for (MoeLayerWeights* mp : g.elastic_moes) {
                for (int s = 0; !empty && s < mp->vram_slots; ++s) empty = mp->slot_to_expert[(size_t)s] < 0;
            }
            if (!empty || !g.copy_stream) continue;
            auto t0 = std::chrono::steady_clock::now();
            drain_elastic_gpu(g);               // lands promotions still in flight: their slots read as empty until then
            int filled = 0;
            for (MoeLayerWeights* mp : g.elastic_moes) {
                if (mp->slot_off.empty() || mp->pinned_mxfp4_no_host) continue;
                std::vector<int> cand;
                for (int e = 0; e < (int)mp->expert_to_slot.size(); ++e) {
                    if (mp->expert_to_slot[(size_t)e] >= 0) continue;
                    if (!mp->peer_expert_to_slot.empty() && mp->peer_expert_to_slot[(size_t)e] >= 0) continue;
                    if (mp->slices[(size_t)e].fmt != ExpertFmt::MXFP4 && mp->slices[(size_t)e].fmt != ExpertFmt::KQUANT) continue;
                    cand.push_back(e);
                }
                std::stable_sort(cand.begin(), cand.end(), [mp](int a, int b) { return mp->expert_use(a) > mp->expert_use(b); });
                size_t ci = 0;
                for (int s = 0; s < mp->vram_slots && ci < cand.size(); ++s) {
                    if (mp->slot_to_expert[(size_t)s] >= 0) continue;
                    const int e = cand[ci++];
                    if (cudaMemcpyAsync(mp->gpu_slot_base(s, mp->eb), mp->host_w1_p(e), mp->eb.total(),
                                        cudaMemcpyHostToDevice, g.copy_stream) != cudaSuccess) break;
                    mp->expert_to_slot[(size_t)e] = s;
                    mp->slot_to_expert[(size_t)s] = e;
                    mp->slot_last_use[(size_t)s] = ++mp->lru_clock;
                    ++filled;
                }
            }
            if (filled == 0) continue;
            if (!g.ev_refill && cudaEventCreateWithFlags(&g.ev_refill, cudaEventDisableTiming) != cudaSuccess) g.ev_refill = nullptr;
            if (!g.ev_refill || cudaEventRecord(g.ev_refill, g.copy_stream) != cudaSuccess ||
                cudaStreamWaitEvent(g.stream, g.ev_refill, 0) != cudaSuccess) {
                cudaStreamSynchronize(g.copy_stream);
            }
            if (!quiet) {
                std::fprintf(stderr, "[nc] elastic: %d experts back on GPU %d in %.1f ms\n", filled, g.dev_id,
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
        }
    }

    static constexpr size_t kDefaultMaxCheckpoints = 32;
    size_t max_checkpoints = kDefaultMaxCheckpoints;
    uint64_t ckpt_clock = 0;
    std::vector<PrefixCheckpoint> checkpoints;
    NcPrefixKvTracker prefix_kv;
    size_t conv_cache_bytes = 0;
    int conv_cache_slots = 8;
    int conv_cache_min_tokens = 1024;
    std::vector<std::unique_ptr<ParkedConversation>> parked;
    size_t parked_bytes = 0;
    uint64_t park_clock = 0;
    uint64_t park_evictions = 0;
    uint64_t model_fingerprint = 0;
    mutable std::mutex parked_mu;
    std::thread spill_bg_thr;
    std::thread mmproj_bg_thr;

    void wait_spill_restore() {
        if (spill_bg_thr.joinable()) spill_bg_thr.join();
    }
    void wait_mmproj_preload() {
        if (mmproj_bg_thr.joinable()) mmproj_bg_thr.join();
    }

    size_t dsa_layer_bytes(const NcConfig& cfg, NcKvType kv_type, int len) const {
        if (len <= 0) return 0;
        const size_t kv_rb = nc_kv_row_bytes(cfg.head_dim, kv_type);
        return (size_t)len * (2u * kv_rb + (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
    }

    bool capture_gdp_checkpoint(const NcConfig& cfg, int cur_pos, const std::vector<int>& active_tokens,
                                NcCheckpointKind kind, PrefixCheckpoint& cp, std::string& err) {
        if (cur_pos <= 0 || (int)active_tokens.size() != cur_pos) return false;
        if ((int)prefix_kv.kv_tokens.size() < cur_pos) return false;
        for (int i = 0; i < cur_pos; ++i) {
            const int t = active_tokens[(size_t)i];
            if (t < 0 || prefix_kv.kv_tokens[(size_t)i] != t) return false;
        }
        if (mtp.loaded && (mtp.pos < 0 || mtp.pos > (int)prefix_kv.mtp_kv_tokens.size())) {
            return false;
        }
        cp.pos = cur_pos;
        cp.mtp_pos = mtp.loaded ? mtp.pos : 0;
        cp.kind = kind;
        cp.last_used = ++ckpt_clock;
        cp.tokens = active_tokens;
        cp.mtp_tokens.clear();
        if (mtp.loaded && cp.mtp_pos > 0) {
            cp.mtp_tokens.assign(prefix_kv.mtp_kv_tokens.begin(),
                                 prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
        }

        const size_t q_bytes = (size_t)cfg.gdp_q_dim() * 3 * 2;
        const size_t k_bytes = (size_t)cfg.gdp_k_dim() * 3 * 2;
        const size_t v_bytes = (size_t)cfg.gdp_v_dim() * 3 * 2;
        const size_t s_bytes = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float);
        cp.gdp.resize((size_t)cfg.num_gdp_layers);

        for (int b = 0; b < (int)blocks.size(); ++b) {
            const auto& bw = blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            auto& g = gpus[(size_t)bw.gpu_slot];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            const auto& gs = gdp_states[(size_t)bw.spec.gdp_idx];
            auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
            snap.q_conv.resize(q_bytes);
            snap.k_conv.resize(k_bytes);
            snap.v_conv.resize(v_bytes);
            snap.ssm.resize(s_bytes);
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
        }

        auto& gl = gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        cp.saved_last_h.resize((size_t)cfg.dim);
        NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), gl.d_saved_last_h,
                                      (size_t)cfg.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

        for (auto& g : gpus) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
        return true;
    }

    bool restore_gdp_checkpoint(const NcConfig& cfg, const PrefixCheckpoint& cp, std::string& err) {
        const size_t q_bytes = (size_t)cfg.gdp_q_dim() * 3 * 2;
        const size_t k_bytes = (size_t)cfg.gdp_k_dim() * 3 * 2;
        const size_t v_bytes = (size_t)cfg.gdp_v_dim() * 3 * 2;
        const size_t s_bytes = (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float);
        if ((int)cp.gdp.size() != cfg.num_gdp_layers || (int)cp.saved_last_h.size() != cfg.dim) {
            err = "restore_gdp_checkpoint: checkpoint dimensions mismatch";
            return false;
        }
        for (int i = 0; i < cfg.num_gdp_layers; ++i) {
            const auto& snap = cp.gdp[(size_t)i];
            if (snap.q_conv.size() != q_bytes || snap.k_conv.size() != k_bytes ||
                snap.v_conv.size() != v_bytes || snap.ssm.size() != s_bytes) {
                err = "restore_gdp_checkpoint: GDP state buffer size mismatch";
                return false;
            }
        }
        for (int b = 0; b < (int)blocks.size(); ++b) {
            const auto& bw = blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::GDP) continue;
            auto& g = gpus[(size_t)bw.gpu_slot];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            auto& gs = gdp_states[(size_t)bw.spec.gdp_idx];
            const auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream));
        }
        auto& gl = gpus.back();
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.d_saved_last_h, cp.saved_last_h.data(),
                                      (size_t)cfg.dim * 2, cudaMemcpyHostToDevice, gl.stream));
        for (auto& g : gpus) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
        return true;
    }

    bool copy_live_kv_to_host(const NcConfig& cfg, int len, int mtp_len,
                              std::vector<uint8_t>& dsa_kv, std::vector<uint8_t>& mtp_kv, std::string& err) {
        dsa_kv.clear();
        mtp_kv.clear();
        if (len <= 0) return true;
        const size_t kv_rb = nc_kv_row_bytes(cfg.head_dim, dsa_caches.empty() ? NcKvType::BF16 : dsa_caches[0].kv_type);
        const size_t kc_b = (size_t)len * kv_rb;
        const size_t ikc_b = (size_t)len * (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
        const size_t lb = 2u * kc_b + ikc_b;
        dsa_kv.resize((size_t)cfg.num_dsa_layers * lb);
        size_t off = 0;
        for (int b = 0; b < (int)blocks.size(); ++b) {
            const auto& bw = blocks[(size_t)b];
            if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
            auto& g = gpus[(size_t)bw.gpu_slot];
            const auto& dc = dsa_caches[(size_t)bw.spec.dsa_idx];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            uint8_t* dst = dsa_kv.data() + off;
            NC_CUDA_CHECK(cudaMemcpyAsync(dst,              dc.k_cache,     kc_b,  cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst + kc_b,       dc.v_cache,     kc_b,  cudaMemcpyDeviceToHost, g.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(dst + 2u * kc_b,  dc.idx_k_cache, ikc_b, cudaMemcpyDeviceToHost, g.stream));
            off += lb;
        }
        if (mtp.loaded && mtp_len > 0) {
            auto& gm = gpus[(size_t)mtp.gpu_slot];
            const size_t m_kv_rb = nc_kv_row_bytes(cfg.head_dim, mtp.cache.kv_type);
            const size_t m_kc_b = (size_t)mtp_len * m_kv_rb;
            const size_t m_ikc_b = (size_t)mtp_len * (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
            mtp_kv.resize(2u * m_kc_b + m_ikc_b);
            NC_CUDA_CHECK(cudaSetDevice(gm.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(mtp_kv.data(),              mtp.cache.k_cache,     m_kc_b,  cudaMemcpyDeviceToHost, gm.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(mtp_kv.data() + m_kc_b,     mtp.cache.v_cache,     m_kc_b,  cudaMemcpyDeviceToHost, gm.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(mtp_kv.data() + 2u * m_kc_b, mtp.cache.idx_k_cache, m_ikc_b, cudaMemcpyDeviceToHost, gm.stream));
        }
        for (auto& g : gpus) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
        return true;
    }

    bool copy_host_kv_to_device(const NcConfig& cfg,
                                const std::vector<uint8_t>& dsa_kv, int saved_len, int copy_len,
                                const std::vector<uint8_t>& mtp_kv, int mtp_saved_len, int mtp_copy_len,
                                size_t* out_h2d_bytes, std::string& err) {
        size_t h2d = 0;
        if (copy_len > 0) {
            const size_t kv_rb = nc_kv_row_bytes(cfg.head_dim, dsa_caches.empty() ? NcKvType::BF16 : dsa_caches[0].kv_type);
            const size_t s_kc_b = (size_t)saved_len * kv_rb;
            const size_t s_ikc_b = (size_t)saved_len * (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
            const size_t s_lb = 2u * s_kc_b + s_ikc_b;
            const size_t c_kc_b = (size_t)copy_len * kv_rb;
            const size_t c_ikc_b = (size_t)copy_len * (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
            if (copy_len > saved_len || dsa_kv.size() < (size_t)cfg.num_dsa_layers * s_lb) {
                err = "copy_host_kv_to_device: truncated dsa_kv buffer";
                return false;
            }
            size_t off = 0;
            for (int b = 0; b < (int)blocks.size(); ++b) {
                const auto& bw = blocks[(size_t)b];
                if (bw.spec.mixer != MixerKind::DSA_MQA) continue;
                auto& g = gpus[(size_t)bw.gpu_slot];
                auto& dc = dsa_caches[(size_t)bw.spec.dsa_idx];
                NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
                const uint8_t* src = dsa_kv.data() + off;
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.k_cache,     src,              c_kc_b,  cudaMemcpyHostToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.v_cache,     src + s_kc_b,     c_kc_b,  cudaMemcpyHostToDevice, g.stream));
                NC_CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_cache, src + 2u * s_kc_b, c_ikc_b, cudaMemcpyHostToDevice, g.stream));
                h2d += 2u * c_kc_b + c_ikc_b;
                off += s_lb;
            }
        }
        if (mtp.loaded && mtp_copy_len > 0) {
            const size_t m_kv_rb = nc_kv_row_bytes(cfg.head_dim, mtp.cache.kv_type);
            const size_t s_kc_b = (size_t)mtp_saved_len * m_kv_rb;
            const size_t s_ikc_b = (size_t)mtp_saved_len * (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
            const size_t c_kc_b = (size_t)mtp_copy_len * m_kv_rb;
            const size_t c_ikc_b = (size_t)mtp_copy_len * (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16);
            if (mtp_copy_len > mtp_saved_len || mtp_kv.size() < 2u * s_kc_b + s_ikc_b) {
                err = "copy_host_kv_to_device: truncated mtp_kv buffer";
                return false;
            }
            auto& gm = gpus[(size_t)mtp.gpu_slot];
            NC_CUDA_CHECK(cudaSetDevice(gm.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(mtp.cache.k_cache,     mtp_kv.data(),              c_kc_b,  cudaMemcpyHostToDevice, gm.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(mtp.cache.v_cache,     mtp_kv.data() + s_kc_b,     c_kc_b,  cudaMemcpyHostToDevice, gm.stream));
            NC_CUDA_CHECK(cudaMemcpyAsync(mtp.cache.idx_k_cache, mtp_kv.data() + 2u * s_kc_b, c_ikc_b, cudaMemcpyHostToDevice, gm.stream));
            h2d += 2u * c_kc_b + c_ikc_b;
        }
        for (auto& g : gpus) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
        if (out_h2d_bytes) *out_h2d_bytes = h2d;
        return true;
    }

    void park_live_conversation(const NcConfig& cfg, const NcEngineOpts& opts,
                                int cur_pos, const std::vector<int>& active_tokens,
                                const ParkedConversation* protect = nullptr) {
        wait_spill_restore();
        if (conv_cache_bytes == 0 || cur_pos < conv_cache_min_tokens || (int)active_tokens.size() != cur_pos) return;
        if ((int)prefix_kv.kv_tokens.size() < cur_pos) return;
        for (int i = 0; i < cur_pos; ++i) {
            const int t = active_tokens[(size_t)i];
            if (t < 0 || prefix_kv.kv_tokens[(size_t)i] != t) return;
        }
        const int mlen = mtp.loaded ? mtp.pos : 0;
        if (mtp.loaded && (mlen < 0 || mlen > (int)prefix_kv.mtp_kv_tokens.size())) return;

        // Already parked with exact same tokens? Just bump LRU clock.
        for (auto& p : parked) {
            if (p->saved_len == cur_pos && p->tokens == active_tokens) {
                p->last_used = ++park_clock;
                return;
            }
        }
        // Estimate needed host-RAM footprint BEFORE dropping superseded snapshots or evicting victims.
        const NcKvType kvt = dsa_caches.empty() ? opts.kv_type : dsa_caches[0].kv_type;
        size_t need = (size_t)cfg.num_dsa_layers * dsa_layer_bytes(cfg, kvt, cur_pos) + (size_t)cur_pos * sizeof(int);
        if (mtp.loaded && mlen > 0) {
            need += dsa_layer_bytes(cfg, mtp.cache.kv_type, mlen) + (size_t)mlen * sizeof(int);
        }
        bool has_end = false;
        for (const auto& c : checkpoints) {
            if (c.pos < 16 || c.pos > cur_pos) continue;
            if (!prefix_kv.checkpoint_valid(c, mtp.loaded)) continue;
            need += c.total_bytes();
            if (c.pos == cur_pos && c.tokens == active_tokens) has_end = true;
        }
        if (!has_end) {
            const size_t gdp_one = (size_t)cfg.num_gdp_layers * (
                (size_t)(cfg.gdp_q_dim() + cfg.gdp_k_dim() + cfg.gdp_v_dim()) * 3 * 2 +
                (size_t)cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * sizeof(float));
            need += gdp_one + (size_t)cfg.dim * 2 + (size_t)(cur_pos + mlen) * sizeof(int);
        }
        if (need > conv_cache_bytes) return;

        // Verify we can make room without touching `protect` before copying D2H or dropping prior snapshots.
        size_t protected_bytes = 0;
        size_t protected_cnt = 0;
        for (const auto& p : parked) {
            if (p.get() == protect) {
                protected_bytes += p->total_bytes();
                protected_cnt += 1;
            }
        }
        if (protected_cnt >= (size_t)conv_cache_slots || protected_bytes + need > conv_cache_bytes) return;

        auto t0 = std::chrono::steady_clock::now();
        std::unique_ptr<ParkedConversation> pc(new ParkedConversation());
        pc->saved_len = cur_pos;
        pc->mtp_saved_len = mlen;
        pc->tokens = active_tokens;
        if (mtp.loaded && mlen > 0) {
            pc->mtp_tokens.assign(prefix_kv.mtp_kv_tokens.begin(), prefix_kv.mtp_kv_tokens.begin() + mlen);
        }
        for (const auto& c : checkpoints) {
            if (c.pos < 16 || c.pos > cur_pos) continue;
            if (!prefix_kv.checkpoint_valid(c, mtp.loaded)) continue;
            pc->checkpoints.push_back(c);
        }
        std::string perr;
        if (!has_end) {
            PrefixCheckpoint end_cp;
            if (capture_gdp_checkpoint(cfg, cur_pos, active_tokens, NcCheckpointKind::GenEnd, end_cp, perr)) {
                pc->checkpoints.push_back(std::move(end_cp));
            }
        }
        if (pc->checkpoints.empty()) return;
        if (!copy_live_kv_to_host(cfg, cur_pos, mlen, pc->dsa_kv, pc->mtp_kv, perr)) return;
        const size_t pb = pc->total_bytes();
        if (pb > conv_cache_bytes || protected_bytes + pb > conv_cache_bytes) return;

        // New snapshot succeeded and fits: now drop superseded strict-prefix snapshots and evict LRU victims.
        for (size_t i = 0; i < parked.size();) {
            if (parked[i].get() != protect && parked[i]->saved_len < cur_pos &&
                std::equal(parked[i]->tokens.begin(), parked[i]->tokens.end(), active_tokens.begin())) {
                parked_bytes -= parked[i]->total_bytes();
                parked.erase(parked.begin() + (ptrdiff_t)i);
            } else {
                ++i;
            }
        }
        while ((int)parked.size() >= conv_cache_slots || parked_bytes + pb > conv_cache_bytes) {
            size_t victim = parked.size();
            for (size_t i = 0; i < parked.size(); ++i) {
                if (parked[i].get() == protect) continue;
                if (victim == parked.size() || parked[i]->last_used < parked[victim]->last_used) victim = i;
            }
            if (victim == parked.size()) return;
            parked_bytes -= parked[victim]->total_bytes();
            parked.erase(parked.begin() + (ptrdiff_t)victim);
            park_evictions++;
        }

        pc->last_used = ++park_clock;
        const size_t n_ck = pc->checkpoints.size();
        parked_bytes += pb;
        parked.push_back(std::move(pc));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!opts.quiet) {
            std::fprintf(stderr, "[nc] conv-cache: parked %d tokens (%zu ckpts, %.1f MiB) in %.1f ms | slots=%zu/%d used=%.1f/%.0f MiB evictions=%llu\n",
                         cur_pos, n_ck, pb / 1048576.0, ms, parked.size(), conv_cache_slots,
                         parked_bytes / 1048576.0, conv_cache_bytes / 1048576.0,
                         (unsigned long long)park_evictions);
        }
    }
    std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
    size_t suffix_synced_len = 0;
    double mtp_accept_ema = 0.70;
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;

    void sync_suffix_and_append(const std::vector<int>& committed, int pending_token) {
        if (!suffix_drafter) return;
        if (committed.size() < suffix_synced_len) {
            suffix_drafter->reset();
            suffix_synced_len = 0;
        }
        for (size_t i = suffix_synced_len; i < committed.size(); ++i) {
            if (committed[i] >= 0 && committed[i] < kNcImgCacheIdBase) suffix_drafter->append((int32_t)committed[i]);
        }
        suffix_synced_len = committed.size();
        if (pending_token >= 0 && pending_token < kNcImgCacheIdBase) {
            suffix_drafter->append((int32_t)pending_token);
            suffix_synced_len += 1;
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                std::memcpy(dst_bf16 + (size_t)t * H,
                            tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                            (size_t)H * 2);
            }
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tok_emb_f32_tmp.data(), H);
                uint16_t* out = dst_bf16 + (size_t)t * H;
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        }
    }

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    bool sm75_tc = false;
    bool gpu_spec_sample = false;
    bool peer_p2p_opt = false;
    bool draft_lm_q4 = false;
    bool mtp_eprof_opt = false;
    bool graph_ext = false;
    bool dsa_tile64 = false;
    bool expert_plan = false;            // STRATA_NC_EXPERT_PLAN: expert slots by learned use, coldest lent to KV first
    bool sm75_fp16_dense = false;
    int  dense_q8_mode = 0;
    bool will_load_mtp = false;
    int  peer_cold_max = 0;
    int  peer_cold_min_tok = 6;
    int  prefill_cpu_threads = 0;
    bool prefill_prof = false;
    double  prof_ev_router_ms = 0.0;
    double  prof_peer_cold_ms = 0.0;
    double  prof_cpu_wait_ms = 0.0;
    int64_t prof_gpu_tasks = 0;
    int64_t prof_peer_tasks = 0;
    int64_t prof_pcold_exps = 0;
    int64_t prof_pcold_tasks = 0;
    int64_t prof_cpu_exps = 0;
    int64_t prof_cpu_tasks = 0;
    std::vector<uint64_t> mtp_eprof_counts;
    bool mtp_eprof_loaded = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
        if (h_emb_stage) cudaFreeHost(h_emb_stage);
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            if (find_qscale_tensor(weight_name)) {
                const size_t elems = (size_t)N * (size_t)K;
                std::vector<uint16_t> buf(elems);
                if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err)) return false;
                out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
                if (!out.bf16) return false;
                NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
                return true;
            }
            return upload_bf16(g, weight_name, (size_t)N * K, out.bf16, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err)) return false;
                row_off += (size_t)it.second;
            }
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), (size_t)total_N * (size_t)K * 2, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        std::vector<int> mxfp4_ids;
        mxfp4_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) mxfp4_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(mxfp4_ids.begin(), mxfp4_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)mxfp4_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)mxfp4_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)mxfp4_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(mxfp4_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer, m.gpu_tail);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (sl.fmt == ExpertFmt::MXFP4) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) {
            m.host_arena.alloc(cur_off, peer_cold_max > 0 && peer.active() && !m.is_kquant);
            m.host_pinned = m.host_arena.pinned;
        }

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (sl.fmt == ExpertFmt::MXFP4) {
                        if (!st.read_named_raw(ep + ".w1.weight",       m.host_arena.get() + sl.w1_off, eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", m.host_arena.get() + sl.s1_off, eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       m.host_arena.get() + sl.w2_off, eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", m.host_arena.get() + sl.s2_off, eb.w2_scale,  lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                            uint8_t* dst = stage.data() + (size_t)j * eb.total();
                            std::string lerr;
                            if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                                !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                                !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                                !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                             (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                        uint8_t* dst = stage.data() + (size_t)j * eb.total();
                        std::string lerr;
                        if (!st.read_named_raw(ep + ".w1.weight",       dst,                                           eb.w1_packed, lerr) ||
                            !st.read_named_raw(ep + ".w1.weight_scale", dst + eb.w1_packed,                            eb.w1_scale,  lerr) ||
                            !st.read_named_raw(ep + ".w2.weight",       dst + eb.w1_packed + eb.w1_scale,              eb.w2_packed, lerr) ||
                            !st.read_named_raw(ep + ".w2.weight_scale", dst + eb.w1_packed + eb.w1_scale + eb.w2_packed, eb.w2_scale, lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }


    // ---- Native GGUF loaders (weights kept quantized in VRAM) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    bool upload_bf16_dense_opt(GpuCtx& g, const uint8_t* h_bf16, int N, int K,
                               bool is_output_head, bool allow_q8, bool track_prefill_deq,
                               int item_count, NcLinearWeight& out, std::string& err) {
        const size_t elems = (size_t)N * (size_t)K;
        const size_t nb = elems * 2u;
        const bool want_draft_q4 = is_output_head && draft_lm_q4 && will_load_mtp &&
                                   (K & 31) == 0 && g.output_w_draft.raw == nullptr;
        const bool want_q8 = allow_q8 && (K & 31) == 0 &&
                             (dense_q8_mode == 1 || (dense_q8_mode == 2 && !is_output_head));
        const bool want_f16 = sm75_fp16_dense && !g.has_bf16_tc && !nc_use_fp32_prefill(g.dev_id);

        auto build_draft_q4_from_bf16 = [&](const __nv_bfloat16* d_src) -> bool {
            if (!want_draft_q4) return true;
            const size_t q4_bytes = (size_t)N * (size_t)(K / 32) * 18u;
            uint8_t* d_q4 = g.dev_alloc<uint8_t>(q4_bytes, err);
            if (!d_q4) return false;
            if (g.d_act_q8 == nullptr) {
                if (!(g.d_act_q8 = g.dev_alloc<uint8_t>(nc_act_img_col_bytes(K), err))) return false;
            }
            nc_quant_bf16_to_q4_0(d_src, d_q4, N, K, g.stream);
            g.output_w_draft = NcLinearWeight{};
            g.output_w_draft.qtype = NcQuantType::Q4_0;
            g.output_w_draft.raw = d_q4;
            g.output_w_draft.N = N;
            g.output_w_draft.K = K;
            return true;
        };

        if (track_prefill_deq) {
            g.max_linear_io = std::max(g.max_linear_io, (size_t)(N + K));
        }

        if (want_q8) {
            __nv_bfloat16* d_tmp = nullptr;
            cudaError_t ce = cudaMalloc(&d_tmp, nb);
            if (ce != cudaSuccess) {
                err = std::string("cudaMalloc temp BF16 failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ce = cudaMemcpy(d_tmp, h_bf16, nb, cudaMemcpyHostToDevice);
            if (ce != cudaSuccess) {
                cudaFree(d_tmp);
                err = std::string("cudaMemcpy temp BF16 failed: ") + cudaGetErrorString(ce);
                return false;
            }
            if (!build_draft_q4_from_bf16(d_tmp)) {
                cudaFree(d_tmp);
                return false;
            }
            const size_t q8_bytes = (size_t)N * (size_t)(K / 32) * 34u;
            out.raw = g.dev_alloc<uint8_t>(q8_bytes, err);
            if (!out.raw) {
                cudaFree(d_tmp);
                return false;
            }
            nc_quant_bf16_to_q8_0(d_tmp, out.raw, N, K, g.stream);
            ce = cudaStreamSynchronize(g.stream);
            cudaFree(d_tmp);
            if (ce != cudaSuccess) {
                err = std::string("nc_quant_bf16_to_q8_0 sync failed: ") + cudaGetErrorString(ce);
                return false;
            }
            out.qtype = NcQuantType::Q8_0;
            kquant_linear_count += item_count;
            if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, elems);
            return true;
        }

        out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!out.bf16) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.bf16, h_bf16, nb, cudaMemcpyHostToDevice));
        if (!build_draft_q4_from_bf16(out.bf16)) return false;

        if (want_f16) {
            if (nc_bf16_to_f16_inplace_checked(out.bf16, (int64_t)elems, g.stream)) {
                out.qtype = NcQuantType::F16;
                out.raw = reinterpret_cast<uint8_t*>(out.bf16);
                out.bf16 = nullptr;
                f16_linear_count += item_count;
                return true;
            }
        } else if (want_draft_q4) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }

        out.qtype = NcQuantType::BF16;
        if (track_prefill_deq) g.max_linear_elems = std::max(g.max_linear_elems, elems);
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        const bool is_output_head = (name == "output.weight");
        const bool allow_q8 = (N > 256);

        if (qt == NcQuantType::BF16) {
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            return upload_bf16_dense_opt(g, buf.data(), N, K, is_output_head, allow_q8, track_prefill_deq, 1, out, err);
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            return upload_bf16_dense_opt(g, reinterpret_cast<const uint8_t*>(bf.data()), N, K, is_output_head, allow_q8, track_prefill_deq, 1, out, err);
        }

        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;

        if (qt == NcQuantType::BF16) {
            if (!upload_bf16_dense_opt(g, buf.data(), total_N, K, false, true, true, (int)items.size(), out, err)) {
                return false;
            }
        } else {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.is_kquant = true;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer, m.gpu_tail);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) {
            m.host_arena.alloc(cur_off, peer_cold_max > 0 && peer.active() && !m.is_kquant);
            m.host_pinned = m.host_arena.pinned;
        }

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Double-buffered async H2D startup upload (overlaps next 16-expert read with previous PCIe DMA).
                constexpr int BATCH = 16;
                const size_t chunk_bytes = (size_t)BATCH * m.eb.total();
                cudaStream_t up_st = g.copy_stream ? g.copy_stream : g.stream;
                uint8_t* h_stage[2] = {nullptr, nullptr};
                std::vector<uint8_t> h_fallback[2];
                bool pinned_ok = (cudaHostAlloc((void**)&h_stage[0], chunk_bytes, cudaHostAllocDefault) == cudaSuccess &&
                                  cudaHostAlloc((void**)&h_stage[1], chunk_bytes, cudaHostAllocDefault) == cudaSuccess);
                if (!pinned_ok) {
                    if (h_stage[0]) { cudaFreeHost(h_stage[0]); h_stage[0] = nullptr; }
                    if (h_stage[1]) { cudaFreeHost(h_stage[1]); h_stage[1] = nullptr; }
                    cudaGetLastError();
                    h_fallback[0].resize(chunk_bytes);
                    h_fallback[1].resize(chunk_bytes);
                    h_stage[0] = h_fallback[0].data();
                    h_stage[1] = h_fallback[1].data();
                }
                cudaEvent_t ev[2] = {nullptr, nullptr};
                cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming);
                bool ev_armed[2] = {false, false};
                auto cleanup_stage = [&]() {
                    cudaStreamSynchronize(up_st);
                    if (ev[0]) cudaEventDestroy(ev[0]);
                    if (ev[1]) cudaEventDestroy(ev[1]);
                    if (pinned_ok) {
                        cudaFreeHost(h_stage[0]);
                        cudaFreeHost(h_stage[1]);
                    }
                };
                int bi = 0;
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH, ++bi) {
                    const int slot = bi & 1;
                    if (ev_armed[slot]) cudaEventSynchronize(ev[slot]);
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j, slot]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, h_stage[slot] + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { cleanup_stage(); err = be; return false; }
                    if (pinned_ok) {
                        cudaError_t ce = cudaMemcpyAsync(m.gpu_slot_base(s0, m.eb), h_stage[slot],
                                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice, up_st);
                        if (ce != cudaSuccess) { cleanup_stage(); err = cudaGetErrorString(ce); return false; }
                        cudaEventRecord(ev[slot], up_st);
                        ev_armed[slot] = true;
                    } else {
                        cudaError_t ce = cudaMemcpy(m.gpu_slot_base(s0, m.eb), h_stage[slot],
                                                    (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice);
                        if (ce != cudaSuccess) { cleanup_stage(); err = cudaGetErrorString(ce); return false; }
                    }
                }
                cleanup_stage();
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            const size_t chunk_bytes = (size_t)BATCH * m.eb.total();
            cudaStream_t up_st = peer_p->copy_stream ? peer_p->copy_stream : peer_p->stream;
            uint8_t* h_stage[2] = {nullptr, nullptr};
            std::vector<uint8_t> h_fallback[2];
            bool pinned_ok = (cudaHostAlloc((void**)&h_stage[0], chunk_bytes, cudaHostAllocDefault) == cudaSuccess &&
                              cudaHostAlloc((void**)&h_stage[1], chunk_bytes, cudaHostAllocDefault) == cudaSuccess);
            if (!pinned_ok) {
                if (h_stage[0]) { cudaFreeHost(h_stage[0]); h_stage[0] = nullptr; }
                if (h_stage[1]) { cudaFreeHost(h_stage[1]); h_stage[1] = nullptr; }
                cudaGetLastError();
                h_fallback[0].resize(chunk_bytes);
                h_fallback[1].resize(chunk_bytes);
                h_stage[0] = h_fallback[0].data();
                h_stage[1] = h_fallback[1].data();
            }
            cudaEvent_t ev[2] = {nullptr, nullptr};
            cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming);
            bool ev_armed[2] = {false, false};
            auto cleanup_peer_stage = [&]() {
                cudaStreamSynchronize(up_st);
                if (ev[0]) cudaEventDestroy(ev[0]);
                if (ev[1]) cudaEventDestroy(ev[1]);
                if (pinned_ok) {
                    cudaFreeHost(h_stage[0]);
                    cudaFreeHost(h_stage[1]);
                }
                cudaSetDevice(g.dev_id);
            };
            int bi = 0;
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH, ++bi) {
                const int slot = bi & 1;
                if (ev_armed[slot]) cudaEventSynchronize(ev[slot]);
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j, slot]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, h_stage[slot] + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { cleanup_peer_stage(); err = be; return false; }
                if (pinned_ok) {
                    cudaError_t ce = cudaMemcpyAsync(m.peer_slot_base(s0, m.eb), h_stage[slot],
                                                     (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice, up_st);
                    if (ce != cudaSuccess) { cleanup_peer_stage(); err = cudaGetErrorString(ce); return false; }
                    cudaEventRecord(ev[slot], up_st);
                    ev_armed[slot] = true;
                } else {
                    cudaError_t ce = cudaMemcpy(m.peer_slot_base(s0, m.eb), h_stage[slot],
                                                (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice);
                    if (ce != cudaSuccess) { cleanup_peer_stage(); err = cudaGetErrorString(ce); return false; }
                }
            }
            cleanup_peer_stage();
        }
        return true;
    }

    void wait_emb_stage() {
        for (auto& g : gpus) {
            if (g.emb_copy_pending && g.ev_emb_copy) {
                cudaEventSynchronize(g.ev_emb_copy);
                g.emb_copy_pending = false;
            }
        }
    }

    void mark_emb_stage(GpuCtx& g) {
        if (g.ev_emb_copy) {
            cudaEventRecord(g.ev_emb_copy, g.stream);
            g.emb_copy_pending = true;
        }
    }

    void run_dsa_kv_only(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                         const __nv_bfloat16* x_in, int pos_start, int T,
                         const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) ||
             nc_qtype_is_kquant(d.wk.qtype) || nc_qtype_is_kquant(d.idx_wk.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                const __nv_bfloat16* p_q = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                const __nv_bfloat16* p_q = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (d.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            nc_linear(g.cublas, x_in, d.w_fused_in, g.d_dsa_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, d.wq, g.d_dsa_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wk, g.d_dsa_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.wv, g.d_dsa_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, d.idx_wk, g.d_idx_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            if (d.fused_in_mode == 0) {
                nc_linear(g.cublas, x_in, d.idx_w_proj, g.d_idx_w, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            }
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            nc_linear(g.cublas, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, g.d_fp8_deq, g.stream, idxq_q8, g.d_act_q8, g.fp8_deq_elems);
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            const int chunk_stride = (pos_start + T + 3) & ~3;
            int dyn_tile = (chunk_stride > 0 && g.idx_scores_elems > 0)
                ? (int)(g.idx_scores_elems / (size_t)chunk_stride)
                : GpuCtx::IDX_TILE;
            if (dyn_tile >= 64) dyn_tile &= ~63;
            else if (dyn_tile >= 32) dyn_tile &= ~31;
            dyn_tile = std::max(1, std::min(T, dyn_tile));
            for (int t0 = 0; t0 < T; t0 += dyn_tile) {
                const int tc = std::min(dyn_tile, T - t0);
                const int row_stride = (pos_start + t0 + tc + 3) & ~3;
                nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                    p_iw + (size_t)t0 * idx_w_dim,
                                    c.idx_k_cache,
                                    g.d_idx_scores,
                                    g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                    pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                    g.stream, g.d_idx_topk_scratch, nc_tc_ok_cfg(g.sm_version, sm75_tc),
                                    false, row_stride, g.idx_topk_scratch_row_stride);
            }
            sparse_ptr = g.d_idx_topk;
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type,
                         nc_tc_ok(g.sm_version));
        nc_linear(g.cublas, g.d_dsa_o, d.wo, x_out, T, g.d_fp8_deq, g.stream, wo_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        if (w.fused_in_mode == 6) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            nc_linear(g.cublas, x_in, w.w_fused_in, g.d_gdp_fused, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            nc_linear(g.cublas, x_in, w.wq, g.d_gdp_q, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wk, g.d_gdp_k, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wv, g.d_gdp_v, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.wo_gate, g.d_gdp_gate, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_decay, g.d_gdp_decay, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
            nc_linear(g.cublas, x_in, w.w_beta, g.d_gdp_beta, T, g.d_fp8_deq, g.stream, x_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                               p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                               T, g.stream,
                               rec ? st.q_conv_hist : nullptr,
                               rec ? st.k_conv_hist : nullptr,
                               rec ? st.v_conv_hist : nullptr);

        static const int env_wy_min_t = []() {
            const char* e = std::getenv("STRATA_NC_GDP_WY_MIN_T");
            return (e && *e) ? std::atoi(e) : -1;
        }();
        // After warp-vectorized k_gdp_recurrence_warp128x8, register-resident recurrence beats chunked WY
        // on Turing/Ampere/Ada up through 1024-token chunks (+5.0% pp512, +1.0% pp4096 on RTX 3090).
        const int wy_min_t = (env_wy_min_t >= 0) ? env_wy_min_t : (g.sm_version >= 90 ? 512 : 2048);
        const bool use_wy = (T >= wy_min_t && !rec && g.d_gdp_wy != nullptr &&
                             cfg.gdp_qk_head_dim == 128 && cfg.gdp_v_head_dim == 64 &&
                             cfg.gdp_num_householder == 3);
        if (!use_wy ||
            !nc_gdp_wy_prefill(g.cublas, g.d_gdp_wy, g.gdp_wy_bytes,
                               g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                               p_d, p_b, w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                               T, cfg.gdp_n_v_heads, cfg.gdp_decay_lower_bound, g.stream,
                               cfg.is_gguf, cfg.gdp_hh_outer)) {
            nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                              p_d, p_b,
                              w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                              T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                              cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                              rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer);
        }

        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8);

        nc_linear(g.cublas, g.d_gdp_onorm, w.wo, x_out, T, g.d_fp8_deq, g.stream, onorm_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  grp_pkt_slot = -1;
        int  peer_grp_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool use_group_pkt = false;
        bool use_peer_group_pkt = false;
        bool cpu_async_started = false;
        bool peer_signal_deferred = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<int>   cpu_tok_idx;
        std::vector<float> cpu_weights;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> cold_pcie;
        std::vector<std::pair<int, std::vector<std::pair<int32_t, float>>>> peer_cold;
        std::vector<int> promote_candidates;
        uint64_t pre_chunk_lru = 0;
    };

    static size_t single_d2h_ids_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(int32_t)) + 63u) & ~63u;
    }
    static size_t single_d2h_wts_bytes(int T, int K) {
        return (((size_t)T * (size_t)K * sizeof(float)) + 63u) & ~63u;
    }

    // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
    void commit_moe_promotions(MoeLayerWeights& m) {
        if (m.promo_in_flight && m.promo_ev != nullptr && cudaEventQuery(m.promo_ev) == cudaSuccess) {
            for (int pi = 0; pi < m.promo_count; ++pi) {
                int c = m.promo_cands[pi];
                int sl = m.promo_slots[pi];
                m.expert_to_slot[(size_t)c] = sl;
                m.slot_to_expert[(size_t)sl] = c;
                m.slot_last_use[(size_t)sl]  = ++m.lru_clock;
            }
            m.promo_in_flight = false;
            m.promo_count = 0;
        }
    }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Host-side; inside a --cuda-graph capture the caller commits before the graph launch (a capture may not query events).
        if (!capturing) commit_moe_promotions(m);

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + ids_b + wts_b) : g.d_latent_in_f32;

        nc_linear_f32(g.cublas, shortcut_in, m.gate, g.d_router_logits, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        nc_linear(g.cublas, shortcut_in, m.down_proj, g.d_latent_in, T, g.d_fp8_deq, g.stream, shortcut_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* lat_q8_out = (T <= 6 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out, L);

        if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, ids_b + wts_b + (size_t)T * (size_t)L * sizeof(float),
                            cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, (size_t)T * L * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
        }
        // Inside a --cuda-graph capture the event must be an external node, or the host wait below would not see it.
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        cudaEventRecord(g.ev_router, g.stream);
#else
        cudaEventRecordWithFlags(g.ev_router, g.stream, capturing ? cudaEventRecordExternal : cudaEventRecordDefault);
#endif
        cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
    }

    // Queue shared FFN (independent of router output; runs on GPU while CPU syncs ev_router!)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        nc_linear(g.cublas, ffn_in, m.shared_w1, g.d_shared_inter, T, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
        uint8_t* sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        nc_linear(g.cublas, g.d_shared_inter, m.shared_w2, shared_out, T, g.d_fp8_deq, g.stream, sh_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Phase 2: sync ONLY ev_router (GPU is busy with mixer + shared FFN!), build plan, kick off CPU pool + single H2D packet
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        if (prefill_prof && T >= 64) {
            auto t_er0 = std::chrono::steady_clock::now();
            cudaEventSynchronize(g.ev_router);
            prof_ev_router_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_er0).count();
        } else {
            cudaEventSynchronize(g.ev_router);
        }

        plan.cpu_groups.clear();
        plan.cold_pcie.clear();
        plan.peer_cold.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.grp_pkt_slot = -1;
        plan.peer_grp_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);
        plan.use_group_pkt = false;
        plan.use_peer_group_pkt = false;

        const bool single_d2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const size_t ids_b = single_d2h ? single_d2h_ids_bytes(T, K) : 0u;
        const size_t wts_b = single_d2h ? single_d2h_wts_bytes(T, K) : 0u;
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + ids_b + wts_b) : g.h_latent_in;

        if (T <= GpuCtx::SINGLE_D2H_MAX_T && promote_thresh > 0 && !m.expert_hits.empty()) {
            if ((m.heat_rows / 128u) != ((m.heat_rows + (uint64_t)T) / 128u)) {
                for (auto& h : m.expert_hits) h >>= 1;
            }
            m.heat_rows += (uint64_t)T;
        }

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            if (gcnt > 0) {
                if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            const bool can_grp_pkt = (T <= GpuCtx::SINGLE_D2H_MAX_T && T * K <= GpuGroupPacket::MAX_TASKS && g.h_group_pkt != nullptr);
            if (!can_grp_pkt) {
                if (g.h2d_groups_pending) {
                    cudaEventSynchronize(g.ev_h2d_groups);
                    g.h2d_groups_pending = false;
                }
                if (peer.active() && peer.h2d_groups_pending) {
                    cudaSetDevice(peer.dev_id);
                    cudaEventSynchronize(peer.ev_h2d_groups);
                    peer.h2d_groups_pending = false;
                    cudaSetDevice(g.dev_id);
                }
            }
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = h_tids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = h_twts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            const size_t max_gpu_g  = (T >= 32 && nc_tc_ok_cfg(g.sm_version, sm75_tc) && mxfp4_tc_shape) ? 64 : base_gpu_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && nc_tc_ok_cfg(peer.sm_version, sm75_tc) && mxfp4_tc_shape) ? 64 : base_gpu_g;

            GpuGroupPacket* hgp = nullptr;
            GpuGroupPacket* php = nullptr;
            if (can_grp_pkt) {
                const int gslot = g.group_pkt_cur;
                g.group_pkt_cur = (gslot + 1) % GpuCtx::GROUP_PKT_RING;
                plan.grp_pkt_slot = gslot;
                plan.use_group_pkt = true;
                hgp = g.h_group_pkt + gslot;
                if (peer.active() && peer.h_group_pkt != nullptr) {
                    const int pslot_g = peer.group_pkt_cur;
                    peer.group_pkt_cur = (pslot_g + 1) % PeerCtx::GROUP_PKT_RING;
                    plan.peer_grp_pkt_slot = pslot_g;
                    plan.use_peer_group_pkt = true;
                    php = peer.h_group_pkt + pslot_g;
                }
            }
            GpuExpertGroup* g_grps_dst = hgp ? hgp->groups  : g.h_groups;
            int32_t*        g_toks_dst = hgp ? hgp->tok_idx : g.h_task_tok;
            float*          g_wts_dst  = hgp ? hgp->weights : g.h_task_wt;
            GpuExpertGroup* p_grps_dst = php ? php->groups  : peer.h_groups;
            int32_t*        p_toks_dst = php ? php->tok_idx : peer.h_task_tok;
            float*          p_wts_dst  = php ? php->weights : peer.h_task_wt;

            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            const bool use_pcie_cold =
                (T >= g.cold_stage_min_t) && g.cold_stage_slots > 0 && nc_tc_ok_cfg(g.sm_version, sm75_tc) &&
                !m.pinned_mxfp4_no_host && !m.slices.empty() &&
                (m.slices[0].fmt == ExpertFmt::MXFP4 || m.slices[0].fmt == ExpertFmt::KQUANT);
            const bool use_peer_cold =
                !use_pcie_cold && peer_cold_max > 0 && T >= 128 && peer.active() && peer.cold_stage_slots > 0 &&
                !m.is_kquant && nc_tc_ok_cfg(peer.sm_version, sm75_tc) && !m.pinned_mxfp4_no_host &&
                !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4;
            std::vector<std::pair<size_t, int>> peer_cold_cands;
            std::vector<uint8_t> sent_to_peer_cold;
            if (use_peer_cold) {
                sent_to_peer_cold.assign((size_t)E, 0);
                for (int e = 0; e < E; ++e) {
                    const size_t sz = cpu_buckets[(size_t)e].size();
                    if (sz >= (size_t)peer_cold_min_tok && m.slices[(size_t)e].fmt == ExpertFmt::MXFP4) {
                        peer_cold_cands.push_back({sz, e});
                    }
                }
                if ((int)peer_cold_cands.size() > peer_cold_max) {
                    std::nth_element(peer_cold_cands.begin(), peer_cold_cands.begin() + peer_cold_max, peer_cold_cands.end(),
                                     [](const auto& a, const auto& b) { return a.first > b.first; });
                    peer_cold_cands.resize((size_t)peer_cold_max);
                }
                for (const auto& pr : peer_cold_cands) sent_to_peer_cold[(size_t)pr.second] = 1;
            }
            plan.cpu_tok_idx.clear();
            plan.cpu_weights.clear();
            std::vector<size_t> cpu_grp_offs;
            for (int e = 0; e < E; ++e) {
                const auto& gb = gpu_buckets[(size_t)e];
                if (!gb.empty()) {
                    int slot = m.expert_to_slot[(size_t)e];
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = m.gpu_w1_p(slot, m.eb);
                        grp.w1_scale   = m.gpu_w1_s(slot, m.eb);
                        grp.w2_packed  = m.gpu_w2_p(slot, m.eb);
                        grp.w2_scale   = m.gpu_w2_s(slot, m.eb);
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g_grps_dst[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g_toks_dst[tok_off + j] = gb[i + j].first;
                            g_wts_dst[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            p_grps_dst[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                p_toks_dst[p_tok_off + j] = pb[i + j].first;
                                p_wts_dst[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                auto& cb = cpu_buckets[(size_t)e];
                if (!cb.empty()) {
                    if (use_pcie_cold && (m.slices[(size_t)e].fmt == ExpertFmt::MXFP4 || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                        plan.cold_pcie.push_back({e, std::move(cb)});
                    } else if (use_peer_cold && sent_to_peer_cold[(size_t)e]) {
                        plan.peer_cold.push_back({e, std::move(cb)});
                    } else {
                        // One unsplit CpuExpertGroup per cold expert -> reads 3.19 MiB expert from Host RAM ONCE!
                        CpuExpertGroup cg;
                        cg.fmt       = m.slices[(size_t)e].fmt;
                        cg.w1_qtype  = m.w1_qtype;
                        cg.w2_qtype  = m.w2_qtype;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = (int)cb.size();
                        const size_t off0 = plan.cpu_tok_idx.size();
                        cpu_grp_offs.push_back(off0);
                        for (size_t j = 0; j < cb.size(); ++j) {
                            plan.cpu_tok_idx.push_back(cb[j].first);
                            plan.cpu_weights.push_back(cb[j].second);
                        }
                        plan.cpu_groups.push_back(cg);
                    }
                }
            }
            for (size_t gi_c = 0; gi_c < plan.cpu_groups.size(); ++gi_c) {
                plan.cpu_groups[gi_c].tok_ptr = plan.cpu_tok_idx.data() + cpu_grp_offs[gi_c];
                plan.cpu_groups[gi_c].wt_ptr  = plan.cpu_weights.data() + cpu_grp_offs[gi_c];
            }
            if (prefill_prof && T >= 64) {
                prof_gpu_tasks += tok_off;
                prof_peer_tasks += p_tok_off;
                prof_pcold_exps += (int64_t)plan.peer_cold.size();
                for (const auto& pr : plan.peer_cold) prof_pcold_tasks += (int64_t)pr.second.size();
                prof_cpu_exps += (int64_t)plan.cpu_groups.size();
                prof_cpu_tasks += (int64_t)plan.cpu_tok_idx.size();
            }
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            if (grp_cnt > 0) {
                if (hgp) {
                    cudaMemcpyAsync(g.d_group_pkt + plan.grp_pkt_slot, hgp, sizeof(GpuGroupPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)grp_cnt * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                    cudaEventRecord(g.ev_h2d_groups, g.stream);
                    g.h2d_groups_pending = true;
                }
            }
        }

        // Kick off CPU cold experts FIRST so CPU cores start immediately while Peer GPU 1 launches!
        plan.cpu_async_started = false;
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale, true);
                plan.cpu_async_started = true;
            } else {
                std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        plan.peer_signal_deferred = false;
        if ((plan.n_peer_tasks > 0 || !plan.peer_cold.empty()) && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            if (peer.p2p_ok) {
                // Direct NVLink/P2P BF16 copy from GPU0 VRAM (already ready after ev_router sync) -> Peer GPU VRAM
                cudaMemcpyPeerAsync(peer.d_latent_in, peer.dev_id, g.d_latent_in, g.dev_id,
                                    (size_t)n_lat * sizeof(__nv_bfloat16), peer.stream);
            } else {
                if (peer.in_ring_busy[islot]) {
                    cudaEventSynchronize(peer.in_h2d_ev[islot]);
                    peer.in_ring_busy[islot] = false;
                }
                uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
                nc_f32_to_bf16_cpu(h_latf, dst_bf16, (size_t)n_lat);

                cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice, peer.stream);
                cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
                peer.in_ring_busy[islot] = true;
            }

            if (plan.n_peer_tasks > 0) {
                if (!plan.use_grouped_gpu) {
                    const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                    const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                    const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                    const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                    const int32_t*        pp_tk = peer.d_task_tok;
                    const float*          pp_wt = peer.d_task_wt;
                    if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                        cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                        peer.h_task_pkt + plan.peer_pkt_slot,
                                        sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                        pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                        pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                        pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                        pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                        pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                        pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                    } else {
                        int pcnt = plan.n_peer_tasks;
                        cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                    }
                    if (m.is_kquant) {
                        nc_kquant_experts_gpu_batched(
                            m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                            pp_w1, pp_w2, pp_tk, pp_wt,
                            peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                            plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                    } else {
                        nc_mxfp4_experts_gpu_batched(
                            peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                            peer.d_moe_inter, peer.d_latent_accum,
                            plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                    }
                } else {
                    const GpuExpertGroup* p_grps = peer.d_groups;
                    const int32_t*        p_toks = peer.d_task_tok;
                    const float*          p_wts  = peer.d_task_wt;
                    if (plan.use_peer_group_pkt && plan.peer_grp_pkt_slot >= 0) {
                        cudaMemcpyAsync(peer.d_group_pkt + plan.peer_grp_pkt_slot,
                                        peer.h_group_pkt + plan.peer_grp_pkt_slot,
                                        sizeof(GpuGroupPacket), cudaMemcpyHostToDevice, peer.stream);
                        p_grps = peer.d_group_pkt[plan.peer_grp_pkt_slot].groups;
                        p_toks = peer.d_group_pkt[plan.peer_grp_pkt_slot].tok_idx;
                        p_wts  = peer.d_group_pkt[plan.peer_grp_pkt_slot].weights;
                    } else {
                        cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                        cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                        cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                        peer.h2d_groups_pending = true;
                    }
                    if (m.is_kquant) {
                        nc_kquant_experts_gpu_grouped(
                            m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                            p_grps, plan.n_peer_groups, plan.n_peer_tasks,
                            p_toks, p_wts, peer.d_moe_inter,
                            peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                            L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                    } else {
                        nc_mxfp4_experts_gpu_grouped(
                            peer.d_latent_in, p_grps, plan.n_peer_groups,
                            p_toks, p_wts, peer.d_moe_inter, peer.d_latent_accum,
                            L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                            (T >= 32 && nc_tc_ok_cfg(peer.sm_version, sm75_tc) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                    }
                }
            }
            if (!plan.peer_cold.empty()) {
                plan.peer_signal_deferred = true;
            } else {
                if (peer_direct_signal) {
                    plan.peer_wait_seq = ++peer.seq;
                    nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                            peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                            peer.stream);
                } else {
                    cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                    cudaMemcpyDeviceToHost, peer.stream);
                    cudaEventRecord(peer.done_ev, peer.stream);
                }
            }
            cudaSetDevice(g.dev_id);
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan,
                           bool run_tail = true) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;

        if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            const GpuExpertGroup* dg_grps = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].groups  : g.d_groups;
            const int32_t*        dg_toks = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].tok_idx : g.d_task_tok;
            const float*          dg_wts  = plan.use_group_pkt ? g.d_group_pkt[plan.grp_pkt_slot].weights : g.d_task_wt;

            if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, (T <= 6) ? nullptr : g.d_latent_in, T,
                        dg_grps, plan.n_gpu_groups, plan.n_gpu_tasks,
                        dg_toks, dg_wts, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, dg_grps, plan.n_gpu_groups,
                    dg_toks, dg_wts, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream,
                    (T >= 32 && nc_tc_ok_cfg(g.sm_version, sm75_tc) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
            }
        }

        // Stream cold host-RAM experts over PCIe into ping-pong GPU staging and run on WMMA TC (overlaps with Peer GPU!)
        if (!plan.cold_pcie.empty()) {
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const size_t max_cg = m.is_kquant ? ((L > 1024) ? 4u : 8u) : (mxfp4_tc_shape ? 64u : 8u);
            const int n_total = (int)plan.cold_pcie.size();
            for (int base = 0; base < n_total; base += g.cold_stage_slots) {
                const int buf = g.cold_stage_cur;
                g.cold_stage_cur ^= 1;
                const int n_exp = std::min(g.cold_stage_slots, n_total - base);
                cudaEventSynchronize(g.ev_cold_compute[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = g.h_cold_stage[buf];
                uint8_t* d_stage_base = g.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.cold_pcie[(size_t)(base + si)].first;
                    const auto& toks = plan.cold_pcie[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        g.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            g.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                cudaMemcpyAsync(g.d_cold_stage[buf], g.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_groups[buf], g.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_tok[buf], g.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaMemcpyAsync(g.d_cold_wt[buf], g.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.ev_cold_copy[buf], g.copy_stream);

                cudaStreamWaitEvent(g.stream, g.ev_cold_copy[buf], 0);
                if (m.is_kquant) {
                    const __nv_bfloat16* kq_lat_in = (base == 0 && plan.n_gpu_tasks == 0) ? g.d_latent_in : nullptr;
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, kq_lat_in, T,
                        g.d_cold_groups[buf], c_grps, c_toks,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        g.d_latent_in, g.d_cold_groups[buf], c_grps,
                        g.d_cold_tok[buf], g.d_cold_wt[buf], g.d_moe_inter, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream, mxfp4_tc_shape);
                }
                cudaEventRecord(g.ev_cold_compute[buf], g.stream);
            }
        }

        // Opt-in STRATA_NC_PEER_COLD_PREFILL: stream heaviest cold experts over Peer GPU 1's idle PCIe + FP16 TC
        // (runs AFTER GPU0 hot experts are queued, fully 3-way overlapped with GPU0 + CPU lighter cold experts!)
        if (!plan.peer_cold.empty() && peer.active() && peer.cold_stage_slots > 0) {
            auto t_pc0 = prefill_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            cudaSetDevice(peer.dev_id);
            const bool mxfp4_tc_shape = (!m.is_kquant && (L & 31) == 0 && (I & 31) == 0);
            const size_t max_cg = mxfp4_tc_shape ? 64u : 8u;
            const int n_total = (int)plan.peer_cold.size();
            for (int base = 0; base < n_total; base += peer.cold_stage_slots) {
                const int buf = peer.cold_stage_cur;
                peer.cold_stage_cur ^= 1;
                const int n_exp = std::min(peer.cold_stage_slots, n_total - base);
                cudaEventSynchronize(peer.ev_cold_compute[buf]);

                int c_grps = 0, c_toks = 0;
                uint8_t* h_stage_base = peer.h_cold_stage[buf];
                uint8_t* d_stage_base = peer.d_cold_stage[buf];
                for (int si = 0; si < n_exp; ++si) {
                    const int e = plan.peer_cold[(size_t)(base + si)].first;
                    const auto& toks = plan.peer_cold[(size_t)(base + si)].second;
                    const size_t off = (size_t)si * m.eb.total();
                    if (m.host_pinned) {
                        cudaMemcpyAsync(d_stage_base + off, m.host_w1_p(e), m.eb.total(),
                                        cudaMemcpyHostToDevice, peer.copy_stream);
                    } else {
                        std::memcpy(h_stage_base + off, m.host_w1_p(e), m.eb.total());
                    }
                    const uint8_t* dw1_p = d_stage_base + off;
                    const uint8_t* dw1_s = dw1_p + m.eb.w1_packed;
                    const uint8_t* dw2_p = dw1_s + m.eb.w1_scale;
                    const uint8_t* dw2_s = dw2_p + m.eb.w2_packed;
                    for (size_t ti = 0; ti < toks.size(); ti += max_cg) {
                        const int c = (int)std::min<size_t>(max_cg, toks.size() - ti);
                        GpuExpertGroup grp;
                        grp.w1_packed  = dw1_p;
                        grp.w1_scale   = dw1_s;
                        grp.w2_packed  = dw2_p;
                        grp.w2_scale   = dw2_s;
                        grp.tok_offset = c_toks;
                        grp.count      = c;
                        peer.h_cold_groups[buf][c_grps++] = grp;
                        for (int j = 0; j < c; ++j) {
                            peer.h_cold_tok[buf][c_toks + j] = toks[ti + j].first;
                            peer.h_cold_wt[buf][c_toks + j]  = toks[ti + j].second;
                        }
                        c_toks += c;
                    }
                }
                if (!m.host_pinned) {
                    cudaMemcpyAsync(peer.d_cold_stage[buf], peer.h_cold_stage[buf], (size_t)n_exp * m.eb.total(),
                                    cudaMemcpyHostToDevice, peer.copy_stream);
                }
                cudaMemcpyAsync(peer.d_cold_groups[buf], peer.h_cold_groups[buf], (size_t)c_grps * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, peer.copy_stream);
                cudaMemcpyAsync(peer.d_cold_tok[buf], peer.h_cold_tok[buf], (size_t)c_toks * sizeof(int32_t),
                                cudaMemcpyHostToDevice, peer.copy_stream);
                cudaMemcpyAsync(peer.d_cold_wt[buf], peer.h_cold_wt[buf], (size_t)c_toks * sizeof(float),
                                cudaMemcpyHostToDevice, peer.copy_stream);
                cudaEventRecord(peer.ev_cold_copy[buf], peer.copy_stream);

                cudaStreamWaitEvent(peer.stream, peer.ev_cold_copy[buf], 0);
                nc_mxfp4_experts_gpu_grouped(
                    peer.d_latent_in, peer.d_cold_groups[buf], c_grps,
                    peer.d_cold_tok[buf], peer.d_cold_wt[buf], peer.d_moe_inter, peer.d_latent_accum,
                    L, I, cfg.clamp_scale, peer.stream, mxfp4_tc_shape);
                cudaEventRecord(peer.ev_cold_compute[buf], peer.stream);
            }
            if (plan.peer_signal_deferred) {
                const int n_lat = T * L;
                const int oslot = plan.peer_out_slot;
                if (peer_direct_signal) {
                    plan.peer_wait_seq = ++peer.seq;
                    nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                            peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                            peer.stream);
                } else {
                    cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                    cudaMemcpyDeviceToHost, peer.stream);
                    cudaEventRecord(peer.done_ev, peer.stream);
                }
                plan.peer_signal_deferred = false;
            }
            cudaSetDevice(g.dev_id);
            if (prefill_prof && T >= 64) {
                prof_peer_cold_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pc0).count();
            }
        }

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if ((plan.n_peer_tasks > 0 || !plan.peer_cold.empty()) && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            auto t_cw0 = (prefill_prof && T >= 64) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            if (plan.cpu_async_started) {
                cpu_pool->wait_groups_async();
                plan.cpu_async_started = false;
            } else {
                const bool sd2h = (T <= GpuCtx::SINGLE_D2H_MAX_T && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
                const size_t lat_off = sd2h ? (single_d2h_ids_bytes(T, cfg.num_experts_per_tok) + single_d2h_wts_bytes(T, cfg.num_experts_per_tok)) : 0u;
                const float* h_lat_sync = sd2h ? reinterpret_cast<const float*>(g.h_router_d2h + lat_off) : g.h_latent_in;
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale);
            }
            if (prefill_prof && T >= 64) {
                prof_cpu_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cw0).count();
            }
            cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                            cudaMemcpyHostToDevice, g.stream);
            cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
            g.cpu_ring_busy[plan.cpu_slot] = true;
            nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
        }

        if (run_tail) {
            uint8_t* lat_q8 = (T <= 6 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
            nc_linear(g.cublas, g.d_latent_normed, m.up_proj, routed_out, T, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
        }

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        if (!plan.promote_candidates.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr) {
            const int max_b = (T >= 32) ? std::min<int>((int)plan.promote_candidates.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
            const uint64_t safe_ts_cap = (T >= 32) ? plan.pre_chunk_lru
                                                   : std::min(plan.pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
            int launched = 0;
            for (int ci = 0; ci < max_b; ++ci) {
                int cand = plan.promote_candidates[(size_t)ci];
                if (m.expert_to_slot[(size_t)cand] >= 0) continue;
                int ri = g.promo_ring_cur;
                if (!m.host_pinned && (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess)) break;
                int victim_slot = -1;
                uint64_t best_ts = UINT64_MAX;
                for (int sl = 0; sl < m.vram_slots; ++sl) {
                    if (m.slot_to_expert[(size_t)sl] < 0) {
                        bool already_claimed = false;
                        for (int pi = 0; pi < launched; ++pi) {
                            if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                        }
                        if (!already_claimed) { victim_slot = sl; break; }
                    }
                    if (m.slot_to_expert[(size_t)sl] >= 0 &&
                        m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                        m.slot_last_use[(size_t)sl] < best_ts) {
                        best_ts = m.slot_last_use[(size_t)sl];
                        victim_slot = sl;
                    }
                }
                if (victim_slot < 0) break;
                int old_e = m.slot_to_expert[(size_t)victim_slot];
                if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
                m.slot_to_expert[(size_t)victim_slot] = -1;
                if (m.host_pinned) {
                    // Host arena is already pinned — DMA straight from host_w1_p without CPU memcpy staging.
                    cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                    m.host_w1_p(cand), m.eb.total(),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                } else {
                    std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                    cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                    g.h_promo_ring[ri], m.eb.total(),
                                    cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                    g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
                }
                m.promo_cands[launched] = cand;
                m.promo_slots[launched] = victim_slot;
                m.expert_hits[(size_t)cand] = 0;
                ++launched;
                stats.lru_promotions++;
            }
            if (launched > 0) {
                cudaEventRecord(m.promo_ev, g.copy_stream);
                m.promo_count = launched;
                m.promo_in_flight = true;
            }
        }
    }

    // Batched MTP forward (T=1 for drafting/boundary, T=chunk-1 for fast prefill KV catchup)
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false) {
        if (T <= 0) return;
        const int H = cfg.dim;
        auto& m = mtp;
        wait_emb_stage();
        stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, h_emb_stage);
        cudaMemcpyAsync(gl.d_emb_in, h_emb_stage, (size_t)T * H * 2, cudaMemcpyHostToDevice, gl.stream);
        mark_emb_stage(gl);

        if (out_h == nullptr) {
            const bool can_kv_graph = seg_graphs_on && graph_ext && T == 1 &&
                                      (prev_h == gl.d_saved_last_h || prev_h == gl.d_final_h || prev_h == gl.d_mtp_x);
            auto mtp_kv_prefix = [&]() {
                nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
                nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
                nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
                nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
            };
            if (can_kv_graph) {
                const uint64_t p_id = (prev_h == gl.d_final_h) ? 1ULL : (prev_h == gl.d_mtp_x ? 2ULL : 0ULL);
                const uint64_t kvkey = 0x20000040ULL | p_id;
                std::string gerr;
                if (!run_segment(gl, kvkey, mtp_kv_prefix, gerr)) mtp_kv_prefix();
            } else {
                mtp_kv_prefix();
            }
            prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
            run_dsa_kv_only(gl, m.dsa, m.cache, cfg, gl.d_normed, m.pos, T);
            m.pos += T;
            return;
        }

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        const bool can_mtp_prefix_graph = seg_graphs_on && graph_ext && T == 1 &&
                                          (prev_h == gl.d_saved_last_h || prev_h == gl.d_final_h);
        auto mtp_prefix = [&]() {
            nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
            nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
            nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
            nc_linear(gl.cublas, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);

            cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
            nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);

            if (has_sc) {
                nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
                const uint8_t* sc_q8 = nullptr;
                if (T <= 6 && gl.d_act_q8 != nullptr &&
                    (nc_qtype_is_kquant(m.moe.gate.qtype) || nc_qtype_is_kquant(m.moe.down_proj.qtype))) {
                    nc_quant_bf16_to_act_img(gl.d_shortcut, gl.d_act_q8, T, H, gl.stream);
                    sc_q8 = gl.d_act_q8;
                }
                queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T, sc_q8);
            }
        };
        if (can_mtp_prefix_graph) {
            if (has_sc) commit_moe_promotions(m.moe);
            const uint64_t pkey = 0x20000000ULL | (prev_h == gl.d_final_h ? 1ULL : 0ULL) | (has_sc ? 2ULL : 0ULL);
            std::string gerr;
            if (!run_segment(gl, pkey, mtp_prefix, gerr)) mtp_prefix();
        } else {
            mtp_prefix();
        }

        prefix_kv.on_mtp_write(m.pos, tok_ids, T, is_speculative_draft, checkpoints);
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        m.pos += T;

        auto mtp_mid = [&]() {
            nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
            nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
            const uint8_t* ffn_q8 = nullptr;
            if (T <= 6 && gl.d_act_q8 != nullptr &&
                (nc_qtype_is_kquant(m.moe.shared_w1.qtype) ||
                 (!has_sc && (nc_qtype_is_kquant(m.moe.gate.qtype) || nc_qtype_is_kquant(m.moe.down_proj.qtype))))) {
                nc_quant_bf16_to_act_img(gl.d_ffn_in, gl.d_act_q8, T, H, gl.stream);
                ffn_q8 = gl.d_act_q8;
            }
            if (!has_sc) {
                queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T, ffn_q8);
            }
            queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T, ffn_q8);
        };
        if (seg_graphs_on && graph_ext && T == 1) {
            if (!has_sc) commit_moe_promotions(m.moe);
            const uint64_t mkey = 0x20000010ULL | (has_sc ? 1ULL : 0ULL);
            std::string gerr;
            if (!run_segment(gl, mkey, mtp_mid, gerr)) mtp_mid();
        } else {
            mtp_mid();
        }
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        const bool can_mtp_tail_graph = seg_graphs_on && graph_ext && T == 1 &&
                                        (out_h == nullptr || out_h == gl.d_final_h);
        if (can_mtp_tail_graph) {
            finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan, false);
            const uint64_t tkey = 0x20000020ULL | (out_h != nullptr ? 1ULL : 0ULL);
            auto mtp_tail = [&]() {
                uint8_t* lat_q8 = nc_qtype_is_kquant(m.moe.up_proj.qtype) ? gl.d_act_q8 : nullptr;
                nc_rmsnorm_f32_to_bf16(gl.d_latent_accum, m.moe.latent_norm, gl.d_latent_normed,
                                       1, cfg.expert_latent_dim, cfg.norm_eps, gl.stream, lat_q8);
                nc_linear(gl.cublas, gl.d_latent_normed, m.moe.up_proj, gl.d_routed_out,
                          1, gl.d_fp8_deq, gl.stream, lat_q8, gl.d_act_q8, gl.fp8_deq_elems);
                nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)H, gl.stream);
                nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)H, gl.stream);
                if (out_h != nullptr) {
                    nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, 1, H, cfg.norm_eps, gl.stream);
                }
            };
            std::string gerr;
            if (!run_segment(gl, tkey, mtp_tail, gerr)) mtp_tail();
        } else {
            finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);
            nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
            nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
            if (out_h != nullptr) {
                nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
            }
        }
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    if (!impl_) return;
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        if (impl_->mtp_eprof_opt && impl_->mtp.loaded &&
            impl_->mtp.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
            const std::string mtp_ep = impl_->eprof_path + ".mtp";
            std::vector<uint64_t> m_merged((size_t)cfg_.num_experts, 0);
            Impl::read_eprof_file(mtp_ep, 1, cfg_.num_experts, m_merged);
            bool m_new = false;
            for (int e = 0; e < cfg_.num_experts; ++e) {
                const uint64_t h = impl_->mtp.moe.profile_hits[(size_t)e];
                if (h > 0) m_new = true;
                m_merged[(size_t)e] = (m_merged[(size_t)e] * 7u) / 8u + h;
            }
            if (m_new) Impl::write_eprof_file(mtp_ep, 1, cfg_.num_experts, m_merged);
        }
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    impl_->wait_spill_restore();
    impl_->wait_mmproj_preload();
    for (auto& g : impl_->gpus) {
        if (g.copy_stream) { cudaSetDevice(g.dev_id); cudaStreamSynchronize(g.copy_stream); }
    }
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    for (auto& bw : impl_->blocks) {
        bw.moe.host_arena.reset();
        bw.moe.host_pinned = false;
    }
    impl_->mtp.moe.host_arena.reset();
    impl_->mtp.moe.host_pinned = false;
    impl_->mmproj.unload();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    if (impl_->h_emb_stage) { cudaFreeHost(impl_->h_emb_stage); impl_->h_emb_stage = nullptr; }
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    impl_->parked.clear();
    impl_->parked_bytes = 0;
    impl_->park_clock = 0;
    impl_->park_evictions = 0;
    impl_->ckpt_clock = 0;
    impl_->model_fingerprint = 0;
    cur_pos_ = 0;
    active_tokens_.clear();
}

NcHostLink nc_probe_host_link(int dev) {
    NcHostLink r;
    if (cudaSetDevice(dev) != cudaSuccess) { cudaGetLastError(); return r; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        r.total_mem = prop.totalGlobalMem;
        r.sm_version = prop.major * 10 + prop.minor;
    }
    constexpr size_t kBig = 64ull << 20;
    constexpr size_t kSmall = 4096;
    void* h = nullptr;
    void* d = nullptr;
    cudaStream_t s = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    bool ok = cudaMallocHost(&h, kBig) == cudaSuccess && cudaMalloc(&d, kBig) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    if (ok) {
        std::memset(h, 0, kBig);
        ok = cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
             cudaStreamSynchronize(s) == cudaSuccess;                                   // warm-up
        std::vector<float> ms_runs;
        for (int i = 0; ok && i < 3; ++i) {
            float ms = 0.0f;
            ok = cudaEventRecord(e0, s) == cudaSuccess &&
                 cudaMemcpyAsync(d, h, kBig, cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaEventRecord(e1, s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
            if (ok) ms_runs.push_back(ms);
        }
        std::vector<double> us;
        for (int i = 0; ok && i < 21; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(h, d, kSmall, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaStreamSynchronize(s) == cudaSuccess;
            us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        if (ok && ms_runs.size() == 3 && !us.empty()) {
            std::sort(ms_runs.begin(), ms_runs.end());
            std::sort(us.begin(), us.end());
            if (ms_runs[1] > 0.0f) {
                r.h2d_gbs = (double)kBig / 1e9 / (ms_runs[1] / 1e3);
                r.d2h_small_us = us[us.size() / 2];
                r.ok = true;
            }
        }
    }
    if (e0) cudaEventDestroy(e0);
    if (e1) cudaEventDestroy(e1);
    if (s) cudaStreamDestroy(s);
    if (d) cudaFree(d);
    if (h) cudaFreeHost(h);
    cudaGetLastError();
    return r;
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    opts_ = opts;
    {
        const char* eg = std::getenv("STRATA_NC_CUDA_GRAPH");   // used only when --cuda-graph is not given
        impl_->seg_graphs_on = opts.cuda_graph >= 0 ? opts.cuda_graph != 0 : (eg != nullptr && std::atoi(eg) != 0);
#if defined(STRATA_USE_HIP) && !defined(cudaEventRecordExternal)
        if (impl_->seg_graphs_on) {
            std::fprintf(stderr, "[nc] --cuda-graph requires ROCm 6.2+ (hipEventRecordExternal); disabled on this HIP build\n");
            impl_->seg_graphs_on = false;
        }
#endif
        if (impl_->seg_graphs_on) std::fprintf(stderr, "[nc] --cuda-graph: GDP decode / verify segments run as CUDA graphs\n");
    }
    impl_->sm75_tc         = nc_env_flag("STRATA_NC_SM75_TC");
    impl_->gpu_spec_sample = nc_env_flag("STRATA_NC_GPU_SPEC_SAMPLE");
    impl_->peer_p2p_opt    = nc_env_flag("STRATA_NC_PEER_P2P");
    impl_->draft_lm_q4     = nc_env_flag("STRATA_NC_DRAFT_LM_Q4");
    impl_->mtp_eprof_opt   = nc_env_flag("STRATA_NC_MTP_EPROF");
    impl_->graph_ext       = nc_env_flag("STRATA_NC_GRAPH_EXT");
    impl_->dsa_tile64      = nc_env_flag("STRATA_NC_DSA_TILE64");
    impl_->expert_plan     = nc_env_flag("STRATA_NC_EXPERT_PLAN");
    impl_->sm75_fp16_dense = nc_env_flag("STRATA_NC_SM75_FP16_DENSE");
    {
        const char* dq = std::getenv("STRATA_NC_DENSE_Q8");
        impl_->dense_q8_mode = (dq && *dq) ? std::atoi(dq) : 0;
        if (impl_->dense_q8_mode < 0 || impl_->dense_q8_mode > 2) impl_->dense_q8_mode = 0;
    }
    {
        const char* pc = std::getenv("STRATA_NC_PEER_COLD_PREFILL");
        int v = (pc && *pc) ? std::atoi(pc) : 0;
        impl_->peer_cold_max = (v == 1) ? 32 : std::max(0, v);
        const char* pmt = std::getenv("STRATA_NC_PEER_COLD_MIN_TOK");
        impl_->peer_cold_min_tok = (pmt && *pmt) ? std::max(1, std::atoi(pmt)) : 6;
        const char* pct = std::getenv("STRATA_NC_PREFILL_CPU_THREADS");
        impl_->prefill_cpu_threads = (pct && *pct) ? std::max(0, std::atoi(pct)) : 0;
        impl_->prefill_prof = nc_env_flag("STRATA_NC_PREFILL_PROF");
        int max_ck = opts_.max_checkpoints;
        if (const char* emc = std::getenv("STRATA_NC_MAX_CHECKPOINTS"); emc && *emc) {
            int v = std::atoi(emc);
            if (v > 0) max_ck = v;
        }
        impl_->max_checkpoints = (size_t)std::max(4, std::min(256, max_ck));
        int cc_mib = opts_.conv_cache_mib;
        if (cc_mib <= 0) {
            if (const char* ecc = std::getenv("STRATA_NC_CONV_CACHE_MIB"); ecc && *ecc) {
                cc_mib = std::max(0, std::atoi(ecc));
            }
        }
        impl_->conv_cache_bytes = (cc_mib > 0) ? ((size_t)cc_mib * 1048576ull) : 0ull;
        impl_->conv_cache_slots = std::max(1, opts_.conv_cache_slots);
        impl_->conv_cache_min_tokens = std::max(16, opts_.conv_cache_min_tokens);
    }
    if (!opts.quiet && (impl_->sm75_tc || impl_->gpu_spec_sample || impl_->peer_p2p_opt ||
                        impl_->draft_lm_q4 || impl_->mtp_eprof_opt || impl_->graph_ext || impl_->dsa_tile64 || impl_->expert_plan ||
                        impl_->sm75_fp16_dense || impl_->dense_q8_mode > 0 ||
                        impl_->peer_cold_max > 0 || impl_->prefill_cpu_threads > 0 || impl_->prefill_prof)) {
        std::fprintf(stderr, "[nc] Opt-in perf flags: sm75_tc=%d gpu_spec=%d peer_p2p=%d draft_lm_q4=%d mtp_eprof=%d graph_ext=%d dsa_tile64=%d expert_plan=%d sm75_fp16_dense=%d dense_q8=%d peer_cold=%d(min=%d) pf_thr=%d pf_prof=%d\n",
                     (int)impl_->sm75_tc, (int)impl_->gpu_spec_sample, (int)impl_->peer_p2p_opt,
                     (int)impl_->draft_lm_q4, (int)impl_->mtp_eprof_opt, (int)impl_->graph_ext, (int)impl_->dsa_tile64, (int)impl_->expert_plan,
                     (int)impl_->sm75_fp16_dense, impl_->dense_q8_mode,
                     impl_->peer_cold_max, impl_->peer_cold_min_tok, impl_->prefill_cpu_threads, (int)impl_->prefill_prof);
    }
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->kquant_linear_count = 0;
    impl_->f16_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;
    impl_->will_load_mtp = opts.load_mtp && cfg_.has_mtp;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
#if !defined(STRATA_USE_HIP)
        // Reserve a fixed 32 MiB cuBLAS workspace up front so runtime elastic KV growth never causes
        // on-demand cuBLAS workspace cudaMalloc failures for new prefill shapes (#10711).
        if (cudaMalloc(&g.d_cublas_ws, 32u << 20) == cudaSuccess) {
            cublasSetWorkspace(g.cublas, g.d_cublas_ws, 32u << 20);
        } else {
            cudaGetLastError();
            g.d_cublas_ws = nullptr;
        }
#endif
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        const size_t kv_est = (size_t)opts.max_ctx * (size_t)cfg_.num_dsa_layers *
                              (2u * kv_row_b + (size_t)cfg_.dsa_head_dim * 2u);
        const size_t need_b = model_bytes + kv_est;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        const bool allow_1024 = (opts.peer_device >= 0 || n_gpus > 1 || sum_free_b >= (20ULL << 30));
        if (headroom >= (8ULL << 30))                                        Tmax = 4096;
        else if (headroom >= (4ULL << 30))                                   Tmax = 2048;
        else if (headroom >= (1536ULL << 20) || (allow_1024 && sum_free_b >= (12ULL << 30))) Tmax = 1024;
        else                                                                 Tmax = 256;
    }
    opts_.max_chunk = Tmax;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_emb_stage, (size_t)Tmax * H * sizeof(uint16_t)));
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (!(g.d_streams       = g.dev_alloc<float>((size_t)Tmax * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        if (!(g.d_gdp_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * gdp_fused_dim, err))) return false;
        if (!(g.d_dsa_fused     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * dsa_fused_dim, err))) return false;
        if (!(g.d_gdp_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_q_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_q_dim(), err))) return false;
        if (!(g.d_gdp_k_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_k_dim(), err))) return false;
        if (!(g.d_gdp_v_c       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_v_dim(), err))) return false;
        if (!(g.d_gdp_gate      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_decay     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads, err))) return false;
        if (!(g.d_gdp_beta      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, err))) return false;
        if (!(g.d_gdp_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;
        if (!(g.d_gdp_onorm     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.gdp_o_dim(), err))) return false;

        if (!(g.d_dsa_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_v         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.head_dim, err))) return false;
        if (!(g.d_dsa_o         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_idx_qin       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_idx_q         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_k         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_kn        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_head_dim, err))) return false;
        if (!(g.d_idx_w         = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.dsa_n_heads, err))) return false;
        // 32 full-context rows halve the indexer group (64 -> 32 tokens, one Top-K block each) past max_ctx / 2.
        // STRATA_NC_DSA_TILE64=1 keeps it at 64 or more up to max_ctx for 128 B more VRAM per context token.
        const size_t idx_tile_rows = (size_t)std::min(Tmax, (impl_->dsa_tile64 ? 2 : 1) * GpuCtx::IDX_TILE);
        const size_t max_ctx_aligned4 = (size_t)((opts.max_ctx + 3) & ~3);
        g.idx_scores_elems = idx_tile_rows * max_ctx_aligned4;
        if (!(g.d_idx_scores       = g.dev_alloc<float>(g.idx_scores_elems, err))) return false;
        const size_t topk_batch_rows = (size_t)std::min(Tmax, 6);
        g.idx_topk_scratch_row_stride = (size_t)2180 + max_ctx_aligned4;
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>(topk_batch_rows * g.idx_topk_scratch_row_stride, err))) return false;
        if (!(g.d_idx_topk         = g.dev_alloc<int32_t>((size_t)Tmax * cfg_.dsa_topk, err))) return false;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 256u);
        if (!(g.d_attn_split_o  = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * cfg_.head_dim, err))) return false;
        if (!(g.d_attn_split_ml = g.dev_alloc<float>(max_split_slots * cfg_.n_heads * 2, err))) return false;

        if (!(g.d_dense_inter   = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * cfg_.hidden_dim, err))) return false;
        if (!(g.d_shared_inter  = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * I, err))) return false;
        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_topk_wts      = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(g.d_moe_inter     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8 = g.dev_alloc<uint8_t>((size_t)6 * nc_act_img_col_bytes(max_act_k), err))) return false;
            bool need_kq_exp_q8 = false;
            for (const auto& kv : impl_->gguf.tensors()) {
                if (kv.first.find("_exps.weight") != std::string::npos && nc_qtype_is_kquant(kv.second.qtype)) {
                    need_kq_exp_q8 = true; break;
                }
            }
            if (!need_kq_exp_q8 && impl_->has_mtp_gguf) {
                for (const auto& kv : impl_->mtp_gguf.tensors()) {
                    if (kv.first.find("_exps.weight") != std::string::npos && nc_qtype_is_kquant(kv.second.qtype)) {
                        need_kq_exp_q8 = true; break;
                    }
                }
            }
            if (need_kq_exp_q8) {
                if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
                if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
                if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
            }
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        const size_t sd2h_cap = Impl::single_d2h_ids_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + Impl::single_d2h_wts_bytes(GpuCtx::SINGLE_D2H_MAX_T, std::max(K, GpuTaskPacket::MAX_K))
                              + (size_t)GpuCtx::SINGLE_D2H_MAX_T * (size_t)L * sizeof(float);
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(sd2h_cap, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, sd2h_cap));
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        if (!(g.d_group_pkt = g.dev_alloc<GpuGroupPacket>(GpuCtx::GROUP_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_group_pkt, (size_t)GpuCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_emb_copy, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(64, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_pred_pinned, 8u * sizeof(int32_t)));
        if (impl_->gpu_spec_sample) {
            if (!(gl.d_spec_fast      = gl.dev_alloc<NcSpecRowFast>(GpuCtx::SPEC_MAX_ROWS, err))) return false;
            if (!(gl.d_spec_blk_val   = gl.dev_alloc<float>(GpuCtx::SPEC_MAX_ROWS * 32, err))) return false;
            if (!(gl.d_spec_blk_id    = gl.dev_alloc<int32_t>(GpuCtx::SPEC_MAX_ROWS * 32, err))) return false;
            if (!(gl.d_spec_extra_val = gl.dev_alloc<float>((size_t)GpuCtx::SPEC_MAX_ROWS * GpuCtx::SPEC_EXTRA_MAX, err))) return false;
            if (!(gl.d_spec_extra_id  = gl.dev_alloc<int32_t>((size_t)GpuCtx::SPEC_MAX_ROWS * GpuCtx::SPEC_EXTRA_MAX, err))) return false;
            NC_CUDA_CHECK(cudaMallocHost(&gl.h_spec_fast, (size_t)GpuCtx::SPEC_MAX_ROWS * sizeof(NcSpecRowFast)));
            NC_CUDA_CHECK(cudaMallocHost(&gl.h_spec_extra_val, (size_t)GpuCtx::SPEC_EXTRA_MAX * sizeof(float)));
            NC_CUDA_CHECK(cudaMallocHost(&gl.h_spec_extra_id, (size_t)GpuCtx::SPEC_EXTRA_MAX * sizeof(int32_t)));
        }

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts, err)) return false;
            if (!(gl.d_mtp_concat     = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * 2 * H, err))) return false;
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
            if (impl_->draft_lm_q4 && gl.output_w_draft.raw == nullptr &&
                gl.output_w.qtype == NcQuantType::BF16 && gl.output_w.bf16 != nullptr && (H & 31) == 0) {
                const size_t q4_bytes = (size_t)cfg_.vocab_size * (size_t)(H / 32) * 18u;
                uint8_t* d_q4 = gl.dev_alloc<uint8_t>(q4_bytes, err);
                if (!d_q4) return false;
                if (gl.d_act_q8 == nullptr) {
                    if (!(gl.d_act_q8 = gl.dev_alloc<uint8_t>(nc_act_img_col_bytes(H), err))) return false;
                }
                nc_quant_bf16_to_q4_0(gl.output_w.bf16, d_q4, cfg_.vocab_size, H, gl.stream);
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                gl.output_w_draft = NcLinearWeight{};
                gl.output_w_draft.qtype = NcQuantType::Q4_0;
                gl.output_w_draft.raw = d_q4;
                gl.output_w_draft.N = cfg_.vocab_size;
                gl.output_w_draft.K = H;
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+), Turing sm_75 FP16-TC scratch, or Pascal sm_61 FP32-SIMT scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, f32_io_need);
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            // Capped at 32 rows so STRATA_NC_DSA_TILE64 cannot change the WY sub-batch length (or rounding).
            const size_t idx_bytes = std::min(g.idx_scores_elems, (size_t)GpuCtx::IDX_TILE * (size_t)((opts.max_ctx + 3) & ~3)) * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && nc_tc_ok_cfg(g.sm_version, impl_->sm75_tc) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 32;
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Quick 2ms 16 MiB pinned H2D PCIe bandwidth probe: PCIe Gen4/5 x16 (>=22 GB/s) beats CPU AVX2;
                // PCIe Gen3 / x8 (<22 GB/s) or Peer multi-GPU stays on 3-way CPU AVX2 with 0 MiB staging VRAM.
                constexpr size_t PROBE_B = 16ULL << 20;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe0, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    cudaEventRecord(pe1, g.copy_stream);
                    cudaEventSynchronize(pe1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, pe0, pe1);
#if defined(STRATA_USE_HIP)
                    {
                        // HIP events around async copies give 0 or absurd times on some Windows drivers: time the copies on the host clock instead
                        // (warm copy first, then three timed 16 MiB copies, all synchronized).
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < 3; ++r) cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        ms = (float)(s * 1e3 * (2.0 / 3.0));   // the formula below counts 2 copies
                    }
#endif
                    const double gbps = (ms > 1e-3f) ? ((2.0 * (double)PROBE_B) / ((double)ms * 1e6)) : 0.0;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
                    if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        if (enable_cold_stage) {
            const int cslots = std::clamp((int)((32ULL << 20) / impl_->max_eb_total), 4, 32);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
            }
        }
    }

    int peer_slots_per_layer = 0;
    size_t peer_expert_bytes = 0;        // what the peer GPU can give to experts (STRATA_NC_EXPERT_PLAN splits it by use)
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.copy_stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf && impl_->gpus[0].d_moe_lat_q8 != nullptr) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        // Opt-in STRATA_NC_PEER_P2P=1: enable bidirectional NVLink/PCIe P2P so Peer-Direct uses GPU0 VRAM + NVLink directly.
        bool peer_p2p = false;
        if (impl_->peer_p2p_opt && impl_->peer_direct_signal) {
            int can_ab = 0, can_ba = 0;
            cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[0].dev_id, p.dev_id);
            cudaDeviceCanAccessPeer(&can_ba, p.dev_id, impl_->gpus[0].dev_id);
            if (can_ab && can_ba) {
                cudaSetDevice(impl_->gpus[0].dev_id);
                cudaError_t e0 = cudaDeviceEnablePeerAccess(p.dev_id, 0);
                cudaSetDevice(p.dev_id);
                cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[0].dev_id, 0);
                if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                    (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                    peer_p2p = true;
                }
                cudaGetLastError();
            }
        }
        p.p2p_ok = peer_p2p;
        if (peer_p2p) impl_->p2p_ok = true;

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        if (peer_p2p) {
            // Allocate Peer output ring & completion flag directly in GPU0 VRAM (written over NVLink by GPU1, read locally by GPU0)
            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
            for (int ri = 0; ri < PeerCtx::RING; ++ri) {
                if (!(p.d_latent_out_main[ri] = impl_->gpus[0].dev_alloc<float>((size_t)Tmax * L, err))) return false;
                p.d_latent_out_peer[ri] = p.d_latent_out_main[ri];
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
            }
            if (!(p.d_done_flag_main = impl_->gpus[0].dev_alloc<uint32_t>(1, err))) return false;
            NC_CUDA_CHECK(cudaMemset(p.d_done_flag_main, 0, sizeof(uint32_t)));
            p.d_done_flag_peer = p.d_done_flag_main;
            p.seq = 0;
        } else {
            for (int ri = 0; ri < PeerCtx::RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                            cudaHostAllocPortable | cudaHostAllocMapped));
                NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
            }
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            *p.h_done_flag = 0;
            p.seq = 0;
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

            NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
            for (int ri = 0; ri < PeerCtx::RING; ++ri) {
                NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
            }
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));
        }

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        if (impl_->peer_cold_max > 0 && Tmax >= 64 && nc_tc_ok_cfg(p.sm_version, impl_->sm75_tc) && impl_->max_eb_total > 0) {
            const int cslots = std::clamp((int)((52ULL << 20) / impl_->max_eb_total), 4, 16);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_pcold = true;
            for (int bi = 0; bi < PeerCtx::COLD_STAGE_BUFS && ok_pcold; ++bi) {
                if (cudaMallocHost(&p.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    cudaMallocHost(&p.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&p.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&p.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(p.d_cold_stage[bi]  = p.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(p.d_cold_groups[bi] = p.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(p.d_cold_tok[bi]    = p.dev_alloc<int32_t>(max_tk, err)) ||
                    !(p.d_cold_wt[bi]     = p.dev_alloc<float>(max_tk, err))) {
                    ok_pcold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(p.ev_cold_compute[bi], p.stream));
            }
            if (ok_pcold) p.cold_stage_slots = cslots;
        }
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        peer_expert_bytes = p_avail;
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);
    impl_->mtp_eprof_loaded = (impl_->mtp_eprof_opt && !impl_->eprof_path.empty() && impl_->mtp.loaded)
        ? Impl::read_eprof_file(impl_->eprof_path + ".mtp", 1, cfg_.num_experts, impl_->mtp_eprof_counts)
        : false;

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        auto learned_use = [&](int mi) -> const uint64_t* {
            return (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts)
                : ((mi < 0 && impl_->mtp_eprof_loaded && (int)impl_->mtp_eprof_counts.size() == cfg_.num_experts)
                    ? impl_->mtp_eprof_counts.data() : nullptr);
        };
        const bool peer_here = (gi == 0 && impl_->peer.active());
        std::vector<int> gpu_sl(gpu_moes.size(), slots_per_layer);
        std::vector<int> peer_sl(gpu_moes.size(), peer_here ? peer_slots_per_layer : 0);
        std::vector<std::vector<size_t>> slot_off;
        if (impl_->expert_plan && !gpu_moes.empty() && slots_per_layer > 0) {
            std::vector<const uint64_t*> use;
            std::vector<size_t> eb;
            for (auto& pr : gpu_moes) {
                use.push_back(learned_use(pr.second));
                eb.push_back(pr.first->eb.total());
                pr.first->learned_use = use.back();
            }
            // Each layer's pool is its own allocation outside the elastic pool: leave room for the rounding.
            const size_t round_b = gpu_moes.size() * (2ULL << 20);
            const size_t gpu_b = opts.elastic ? avail_b : (avail_b > round_b ? avail_b - round_b : 0);
            const size_t peer_b = (peer_here && peer_expert_bytes > round_b) ? peer_expert_bytes - round_b : 0;
            NcExpertPlan plan = nc_plan_expert_slots(use, eb, cfg_.num_experts, gpu_b, peer_b);
            gpu_sl = plan.gpu_slots;
            peer_sl = plan.peer_slots;
            if (opts.elastic) {
                // The part of the pool a full-length chat can borrow holds the coldest of the layer's GPU experts.
                size_t pool_b = 0, lend_b = 0;
                for (size_t i = 0; i < eb.size(); ++i) pool_b += (size_t)gpu_sl[i] * eb[i];
                for (const DsaCache* dc : g.elastic_dsas) {
                    lend_b += (size_t)std::max(0, opts.max_ctx - g.kv_mapped_tokens) *
                              (2 * nc_kv_row_bytes(cfg_.head_dim, dc->kv_type) + (size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16));
                }
                const double lend = pool_b > 0 ? std::min(1.0, (double)lend_b / (double)pool_b) : 0.0;
                std::vector<std::vector<double>> slot_use;
                for (size_t i = 0; i < eb.size(); ++i) {
                    MoeLayerWeights* mp = gpu_moes[i].first;
                    mp->gpu_tail = std::min(gpu_sl[i], (int)std::ceil(gpu_sl[i] * lend));
                    slot_use.push_back(nc_gpu_slot_use(use[i], cfg_.num_experts, gpu_sl[i], peer_sl[i], mp->gpu_tail));
                }
                slot_off = nc_layout_elastic_slots(slot_use, eb);
            }
            if (!opts.quiet) {
                const auto gm = std::minmax_element(gpu_sl.begin(), gpu_sl.end());
                const auto pm = std::minmax_element(peer_sl.begin(), peer_sl.end());
                std::fprintf(stderr, "[nc] expert plan: GPU %d %d..%d slots per layer (uniform %d), peer %d..%d (uniform %d)\n",
                             g.dev_id, *gm.first, *gm.second, slots_per_layer, *pm.first, *pm.second,
                             peer_here ? peer_slots_per_layer : 0);
            }
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (size_t i = 0; i < gpu_moes.size(); ++i) {
                MoeLayerWeights* mp = gpu_moes[i].first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(slot_off.empty() ? total_exp_bytes : 0);
                g.elastic_moe_max_slots.push_back(gpu_sl[i]);
                total_exp_bytes += (size_t)gpu_sl[i] * mp->eb.total();
                if (!slot_off.empty()) mp->slot_off = std::move(slot_off[i]);
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (size_t i = 0; i < gpu_moes.size(); ++i) {
            MoeLayerWeights* mp = gpu_moes[i].first;
            const uint64_t* hot_ptr = learned_use(gpu_moes[i].second);
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = peer_here ? &impl_->peer : nullptr;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, gpu_sl[i], opts.promote_thresh, err, peer_arg, peer_sl[i], hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, gpu_sl[i], opts.promote_thresh, err, peer_arg, peer_sl[i], hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads, impl_->prefill_cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
        auto& g0 = impl_->gpus[0];
        std::function<bool(size_t)> reclaim_fn;
        if (opts.elastic && g0.elastic_exp_vmm.chunks() > 0) {
            reclaim_fn = [this](size_t want_free_b) -> bool {
                return impl_->reclaim_elastic_vram_for_scratch(impl_->gpus[0], want_free_b, stats_);
            };
        }
        impl_->mmproj.attach_cuda_handles(g0.dev_id, g0.cublas, g0.stream, g0.copy_stream, std::move(reclaim_fn));
    }
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d F16_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->f16_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
        if (impl_->conv_cache_bytes > 0) {
            std::fprintf(stderr, "[nc]   Prefix cache: max_ckpts=%zu | host-RAM conv-cache=%.0f MiB (%d slots, min %d tok)\n",
                         impl_->max_checkpoints, impl_->conv_cache_bytes / 1048576.0,
                         impl_->conv_cache_slots, impl_->conv_cache_min_tokens);
        }
    }
    // Compute deterministic 64-bit model + KV config fingerprint for safe /dev/shm spill validation.
    {
        uint64_t h = 14695981039346656037ull;
        auto mix_bytes = [&](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
        };
        auto mix_u64 = [&](uint64_t v) { mix_bytes(&v, sizeof(v)); };
        mix_bytes(opts.model_dir.data(), opts.model_dir.size());
        mix_bytes(opts.mtp_dir.data(), opts.mtp_dir.size());
        mix_u64((uint64_t)cfg_.vocab_size);
        mix_u64((uint64_t)cfg_.dim);
        mix_u64((uint64_t)cfg_.num_blocks());
        mix_u64((uint64_t)cfg_.num_dsa_layers);
        mix_u64((uint64_t)cfg_.num_gdp_layers);
        mix_u64((uint64_t)cfg_.head_dim);
        mix_u64((uint64_t)cfg_.dsa_head_dim);
        mix_u64((uint64_t)cfg_.gdp_q_dim());
        mix_u64((uint64_t)cfg_.gdp_k_dim());
        mix_u64((uint64_t)cfg_.gdp_v_dim());
        mix_u64((uint64_t)cfg_.gdp_n_v_heads);
        mix_u64((uint64_t)cfg_.gdp_v_head_dim);
        mix_u64((uint64_t)cfg_.gdp_qk_head_dim);
        mix_u64((uint64_t)opts.kv_type);
        mix_u64((uint64_t)impl_->mtp.loaded);
        const auto& shards = impl_->is_gguf ? impl_->gguf.shard_paths() : impl_->st.shard_paths;
        mix_u64((uint64_t)shards.size());
        for (const auto& sp : shards) {
            std::error_code ec;
            auto sz = std::filesystem::file_size(sp, ec);
            mix_u64(ec ? 0ull : (uint64_t)sz);
            auto mt = std::filesystem::last_write_time(sp, ec);
            mix_u64(ec ? 0ull : (uint64_t)mt.time_since_epoch().count());
            std::ifstream sf(sp, std::ios::binary);
            if (sf) {
                uint8_t hdr_buf[4096];
                sf.read(reinterpret_cast<char*>(hdr_buf), sizeof(hdr_buf));
                const std::streamsize got = sf.gcount();
                for (std::streamsize i = 0; i < got; ++i) {
                    h ^= (uint64_t)hdr_buf[i];
                    h *= 1099511628211ull;
                }
            }
        }
        impl_->model_fingerprint = h;
    }
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    active_tokens_.clear();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::save_prefix_checkpoint(NcCheckpointKind kind) {
    std::string err;
    Impl::PrefixCheckpoint cp;
    if (!impl_->capture_gdp_checkpoint(cfg_, cur_pos_, active_tokens_, kind, cp, err)) {
        return false;
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            if ((uint8_t)existing.kind > (uint8_t)cp.kind) cp.kind = existing.kind;
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= impl_->max_checkpoints) {
        const size_t victim = nc_select_checkpoint_victim(impl_->checkpoints);
        impl_->checkpoints.erase(impl_->checkpoints.begin() + (ptrdiff_t)victim);
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

size_t NcEngine::checkpoint_count() const {
    return impl_ ? impl_->checkpoints.size() : 0;
}

size_t NcEngine::parked_conversation_count() const {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->parked_mu);
    return impl_->parked.size();
}

void NcEngine::wait_spill_restore() {
    if (impl_) impl_->wait_spill_restore();
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    if (!token_ids || prompt_len <= 1) {
        if (impl_->conv_cache_bytes > 0 && cur_pos_ >= impl_->conv_cache_min_tokens) {
            impl_->park_live_conversation(cfg_, opts_, cur_pos_, active_tokens_);
        }
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits
    // STRATA_NC_EXPERT_PLAN: map this prompt's KV first (it may borrow slots), then fill the slots left empty.
    auto fill_experts = [&]() {
        if (!impl_->expert_plan || !opts_.elastic) return;
        std::string kerr;                 // a KV that does not fit is reported by the forward that needs it
        if (impl_->ensure_kv_mapped(prompt_len, cfg_, opts_, stats_, kerr)) impl_->refill_elastic_experts(opts_.quiet);
    };

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback, no wait for bg spill restore)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != token_ids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != token_ids[i]) {
                match = false;
                break;
            }
        }
        if (match) return cur_pos_;
    }

    // Ensure any background parked-chat spill restore has finished before searching parked chats.
    impl_->wait_spill_restore();

    // Search saved live checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        token_ids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const int best_live_pos = (best_idx >= 0) ? impl_->checkpoints[(size_t)best_idx].pos : 0;

    // Also search host-RAM parked conversations when enabled
    Impl::ParkedConversation* best_parked = nullptr;
    const Impl::PrefixCheckpoint* best_parked_cp = nullptr;
    int best_parked_pos = 0;
    if (impl_->conv_cache_bytes > 0) {
        for (auto& pp : impl_->parked) {
            for (const auto& cp : pp->checkpoints) {
                if (cp.pos <= best_parked_pos || cp.pos > max_match || cp.pos > pp->saved_len) continue;
                if ((int)cp.tokens.size() != cp.pos) continue;
                if (impl_->mtp.loaded && (cp.mtp_pos < 0 || cp.mtp_pos > pp->mtp_saved_len)) continue;
                bool match = true;
                for (int i = 0; i < cp.pos; ++i) {
                    if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
                }
                if (match) {
                    best_parked = pp.get();
                    best_parked_cp = &cp;
                    best_parked_pos = cp.pos;
                }
            }
        }
    }

    // Log first differing token position when a non-trivial prompt reuses little or nothing
    // (positions only, never text). Pinpoints client-side prefix mutations immediately.
    const int best_reused = std::max(best_live_pos, best_parked_pos);
    if (!opts_.quiet && prompt_len >= 1024 && cur_pos_ == 0 && impl_->parked.empty()) {
        std::fprintf(stderr, "[nc] prefix-miss: prompt=%d reused=0 | no saved chat to compare with\n", prompt_len);
    }
    if (!opts_.quiet && prompt_len >= 64 && (cur_pos_ > 0 || !impl_->parked.empty()) &&
        (best_reused == 0 || (best_reused * 4 < prompt_len && prompt_len >= 1024))) {
        auto lcp_of = [&](const std::vector<int>& ref) -> int {
            const int lim = std::min<int>((int)ref.size(), max_match);
            int i = 0;
            while (i < lim && ref[(size_t)i] == token_ids[i]) ++i;
            return i;
        };
        const char* closest_src = "none";
        int closest_len = 0;
        int closest_lcp = -1;
        if (cur_pos_ > 0 && (int)active_tokens_.size() == cur_pos_) {
            const int l = lcp_of(active_tokens_);
            closest_src = "live";
            closest_len = cur_pos_;
            closest_lcp = l;
        }
        for (const auto& pp : impl_->parked) {
            const int l = lcp_of(pp->tokens);
            if (l > closest_lcp || (l == closest_lcp && pp->saved_len > closest_len)) {
                closest_src = "parked";
                closest_len = pp->saved_len;
                closest_lcp = l;
            }
        }
        if (closest_lcp >= 0 && (best_reused == 0 || (closest_len >= 1024 && best_reused + 512 < closest_len))) {
            std::fprintf(stderr, "[nc] prefix-miss: prompt=%d reused=%d | closest=%s len=%d first_diff=%d\n",
                         prompt_len, best_reused, closest_src, closest_len, closest_lcp);
        }
    }

    if (best_parked && best_parked_cp && best_parked_pos > best_live_pos) {
        auto tr0 = std::chrono::steady_clock::now();
        best_parked->last_used = ++impl_->park_clock;
        // Park current live conversation first (never evicting `best_parked`)
        impl_->park_live_conversation(cfg_, opts_, cur_pos_, active_tokens_, best_parked);

        const int pc = best_parked_cp->pos;
        const int mtp_pc = impl_->mtp.loaded ? best_parked_cp->mtp_pos : 0;
        const Impl::PrefixCheckpoint chosen_cp = *best_parked_cp;

        if (opts_.elastic && cur_pos_ > pc + 65536) {
            // Reclaim excess elastic KV chunks back to GPU experts when dropping to a much shorter chat
            reset_state();
        }
        if (!impl_->ensure_kv_mapped(std::max(pc, mtp_pc), cfg_, opts_, stats_, err)) {
            reset_state();
            return -1;
        }
        size_t h2d_bytes = 0;
        if (!impl_->copy_host_kv_to_device(cfg_, best_parked->dsa_kv, best_parked->saved_len, pc,
                                           best_parked->mtp_kv, best_parked->mtp_saved_len, mtp_pc,
                                           &h2d_bytes, err)) {
            reset_state();
            return -1;
        }
        if (!impl_->restore_gdp_checkpoint(cfg_, chosen_cp, err)) {
            reset_state();
            return -1;
        }
        h2d_bytes += chosen_cp.total_bytes();

        cur_pos_ = pc;
        active_tokens_ = chosen_cp.tokens;
        impl_->prefix_kv.kv_tokens = chosen_cp.tokens;
        if (impl_->mtp.loaded) {
            impl_->mtp.pos = mtp_pc;
            impl_->prefix_kv.mtp_kv_tokens = chosen_cp.mtp_tokens;
        } else {
            impl_->prefix_kv.mtp_kv_tokens.clear();
        }
        impl_->checkpoints.clear();
        for (const auto& c : best_parked->checkpoints) {
            if (c.pos <= pc && impl_->prefix_kv.checkpoint_valid(c, impl_->mtp.loaded)) {
                Impl::PrefixCheckpoint copy = c;
                copy.last_used = ++impl_->ckpt_clock;
                impl_->checkpoints.push_back(std::move(copy));
            }
        }
        while (impl_->checkpoints.size() > impl_->max_checkpoints) {
            const size_t victim = nc_select_checkpoint_victim(impl_->checkpoints);
            impl_->checkpoints.erase(impl_->checkpoints.begin() + (ptrdiff_t)victim);
        }
        if (impl_->suffix_drafter) {
            impl_->suffix_drafter->reset();
            impl_->suffix_synced_len = 0;
        }
        impl_->mtp_accept_ema = 0.70;
        impl_->mtp_eff_depth = opts_.mtp_depth;
        impl_->mtp_cooldown = 0;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        if (!opts_.quiet) {
            std::fprintf(stderr, "[nc] conv-cache: restored %d tokens (%zu ckpts, %.1f MiB H2D) in %.1f ms\n",
                         pc, impl_->checkpoints.size(), h2d_bytes / 1048576.0, ms);
        }
        fill_experts();
        return pc;
    }

    if (best_idx < 0) {
        if (impl_->conv_cache_bytes > 0 && cur_pos_ >= impl_->conv_cache_min_tokens) {
            impl_->park_live_conversation(cfg_, opts_, cur_pos_, active_tokens_);
        }
        reset_state();
        fill_experts();
        return 0;
    }

    bool give_back = false;
    // Before rolling back a long live chat onto a much shorter shared prefix (e.g. SystemPrefix),
    // park the full live conversation so returning to it restores in milliseconds!
    if (impl_->conv_cache_bytes > 0 && cur_pos_ >= impl_->conv_cache_min_tokens &&
        (cur_pos_ - best_live_pos) >= impl_->conv_cache_min_tokens) {
        impl_->park_live_conversation(cfg_, opts_, cur_pos_, active_tokens_);
        // STRATA_NC_EXPERT_PLAN: a long chat that is parked now gives its KV memory back to the experts, as the
        // parked-restore path above does. Only then: without the parked copy the KV here is the chat's only one.
        give_back = impl_->expert_plan && opts_.elastic && cur_pos_ > prompt_len + 65536 &&
                    std::any_of(impl_->parked.begin(), impl_->parked.end(), [&](const auto& p) {
                        return p->saved_len == cur_pos_ && p->tokens == active_tokens_;
                    });
    }

    auto& best_ref = impl_->checkpoints[(size_t)best_idx];
    best_ref.last_used = ++impl_->ckpt_clock;
    if (!impl_->restore_gdp_checkpoint(cfg_, best_ref, err)) {
        reset_state();
        return -1;
    }

    cur_pos_ = best_ref.pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best_ref.mtp_pos;
    active_tokens_ = best_ref.tokens;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    if (give_back) {
        // (drops the checkpoints past the kept length, best_ref's vector included: cur_pos_ is its position)
        impl_->shrink_kv_to_init(cfg_, opts_, stats_, std::max(prompt_len, impl_->mtp.loaded ? impl_->mtp.pos : 0));
        fill_experts();
    }
    return cur_pos_;
}

namespace {

struct NcSpillHeader {
    char magic[8];
    uint32_t version;
    uint32_t kv_type;
    uint64_t fingerprint;
    uint32_t num_dsa;
    uint32_t num_gdp;
    uint32_t head_dim;
    uint32_t dsa_head_dim;
    uint32_t dim;
    uint32_t mtp_loaded;
    int32_t live_pos;
    int32_t live_mtp_pos;
    uint32_t n_live_ckpts;
    uint32_t n_parked;
    uint64_t payload_bytes;
    uint64_t payload_hash;
};

struct NcSpillHeaderV4 {
    char magic[8];           // "NCSPIL04"
    uint32_t version;        // 4
    uint32_t kv_type;
    uint64_t fingerprint;
    uint32_t num_dsa;
    uint32_t num_gdp;
    uint32_t head_dim;
    uint32_t dsa_head_dim;
    uint32_t dim;
    uint32_t mtp_loaded;
    int32_t live_pos;
    int32_t live_mtp_pos;
    uint32_t n_live_ckpts;
    uint32_t n_parked;
    uint64_t live_bytes;
    uint64_t live_hash;
    uint64_t parked_bytes;
    uint64_t parked_hash;
};

static inline uint64_t nc_spill_hash_mix(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    while (n >= 8) {
        uint64_t w = 0;
        std::memcpy(&w, p, 8);
        h ^= w;
        h *= 0x9e3779b97f4a7c15ull;
        h ^= (h >> 33);
        p += 8;
        n -= 8;
    }
    while (n > 0) {
        h ^= (uint64_t)(*p++);
        h *= 1099511628211ull;
        --n;
    }
    return h;
}

struct NcSpillHashWriter {
    FILE* fp = nullptr;
    uint64_t bytes = 0;
    uint64_t hash = 14695981039346656037ull;

    bool write_raw(const void* data, size_t n, bool do_hash = true) {
        if (!fp) return false;
        if (n == 0) return true;
        if (std::fwrite(data, 1, n, fp) != n) return false;
        if (do_hash) {
            hash = nc_spill_hash_mix(hash, data, n);
            bytes += (uint64_t)n;
        }
        return true;
    }

    template <typename T>
    bool write_pod(const T& v, bool do_hash = true) {
        return write_raw(&v, sizeof(T), do_hash);
    }

    template <typename T>
    bool write_vec(const std::vector<T>& v) {
        const uint64_t sz = (uint64_t)v.size();
        if (!write_pod(sz)) return false;
        if (sz > 0 && !write_raw(v.data(), (size_t)(sz * sizeof(T)))) return false;
        return true;
    }
};

struct NcSpillHashReader {
    FILE* fp = nullptr;
    uint64_t bytes = 0;
    uint64_t hash = 14695981039346656037ull;

    bool read_raw(void* data, size_t n, bool do_hash = true) {
        if (!fp) return false;
        if (n == 0) return true;
        if (std::fread(data, 1, n, fp) != n) return false;
        if (do_hash) {
            hash = nc_spill_hash_mix(hash, data, n);
            bytes += (uint64_t)n;
        }
        return true;
    }

    template <typename T>
    bool read_pod(T& v, bool do_hash = true) {
        return read_raw(&v, sizeof(T), do_hash);
    }

    template <typename T>
    bool read_vec(std::vector<T>& v, uint64_t max_elems) {
        uint64_t sz = 0;
        if (!read_pod(sz) || sz > max_elems) return false;
        v.resize((size_t)sz);
        if (sz > 0 && !read_raw(v.data(), (size_t)(sz * sizeof(T)))) return false;
        return true;
    }
};

size_t nc_effective_spill_max_bytes(const NcEngineOpts& opts) {
    size_t max_b = (size_t)std::max(64, opts.spill_max_mib) * 1048576ull;
    if (const char* esm = std::getenv("STRATA_NC_SPILL_MAX_MIB"); esm && *esm) {
        int v = std::atoi(esm);
        if (v > 0) max_b = (size_t)v * 1048576ull;
    }
    return max_b;
}

}  // namespace

bool NcEngine::save_spill_state(const std::string& path, std::string& err) {
    if (path.empty()) return false;
    impl_->wait_spill_restore();
    auto t0 = std::chrono::steady_clock::now();

    const bool has_live = (cur_pos_ >= 16 && (int)active_tokens_.size() == cur_pos_ &&
                           (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_);
    if (!has_live && impl_->parked.empty()) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        return true;
    }

    std::filesystem::path spath(path);
    std::error_code ec;
    if (spath.has_parent_path()) {
        const bool created_dir = std::filesystem::create_directories(spath.parent_path(), ec);
#ifdef __linux__
        if (created_dir) (void)::chmod(spath.parent_path().c_str(), 0700);
#else
        (void)created_dir;
#endif
    }

    size_t max_spill_bytes = nc_effective_spill_max_bytes(opts_);
    const auto sp_info = std::filesystem::space(spath.has_parent_path() ? spath.parent_path() : std::filesystem::path("."), ec);
    if (!ec && sp_info.available > 256ull * 1048576ull) {
        max_spill_bytes = std::min(max_spill_bytes, (size_t)(sp_info.available - 256ull * 1048576ull));
    } else if (!ec) {
        err = "spill skipped: insufficient free space in " + spath.parent_path().string();
        return false;
    }

    Impl::PrefixCheckpoint live_cur_cp;
    std::vector<uint8_t> live_dsa_kv, live_mtp_kv;
    std::vector<const Impl::PrefixCheckpoint*> valid_live_ckpts;
    int live_pos = 0, live_mtp_pos = 0;
    size_t est_bytes = sizeof(NcSpillHeaderV4);

    if (has_live) {
        if (impl_->capture_gdp_checkpoint(cfg_, cur_pos_, active_tokens_, NcCheckpointKind::GenEnd, live_cur_cp, err)) {
            live_pos = cur_pos_;
            live_mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
            const NcKvType kvt = impl_->dsa_caches.empty() ? opts_.kv_type : impl_->dsa_caches[0].kv_type;
            size_t live_need = (size_t)cfg_.num_dsa_layers * impl_->dsa_layer_bytes(cfg_, kvt, live_pos)
                             + (impl_->mtp.loaded && live_mtp_pos > 0 ? impl_->dsa_layer_bytes(cfg_, impl_->mtp.cache.kv_type, live_mtp_pos) : 0)
                             + live_cur_cp.total_bytes() + (size_t)(live_pos + live_mtp_pos) * sizeof(int);
            if (est_bytes + live_need <= max_spill_bytes &&
                impl_->copy_live_kv_to_host(cfg_, live_pos, live_mtp_pos, live_dsa_kv, live_mtp_kv, err)) {
                est_bytes += live_need;
                for (const auto& c : impl_->checkpoints) {
                    if (c.pos >= 16 && c.pos <= live_pos && impl_->prefix_kv.checkpoint_valid(c, impl_->mtp.loaded)) {
                        if (est_bytes + c.total_bytes() <= max_spill_bytes) {
                            valid_live_ckpts.push_back(&c);
                            est_bytes += c.total_bytes();
                        }
                    }
                }
            } else {
                live_pos = 0;
                live_mtp_pos = 0;
            }
        }
    }

    // Select most recently used parked conversations that fit in remaining spill budget
    std::vector<const Impl::ParkedConversation*> park_order;
    for (const auto& p : impl_->parked) park_order.push_back(p.get());
    std::sort(park_order.begin(), park_order.end(), [](const Impl::ParkedConversation* a, const Impl::ParkedConversation* b) {
        return a->last_used > b->last_used;
    });
    std::vector<const Impl::ParkedConversation*> spill_parked;
    for (const auto* p : park_order) {
        const size_t pb = p->total_bytes();
        if (est_bytes + pb <= max_spill_bytes) {
            spill_parked.push_back(p);
            est_bytes += pb;
        }
    }
    if (live_pos == 0 && spill_parked.empty()) {
        err = "spill skipped: state exceeds budget";
        return false;
    }

    auto write_cp = [&](NcSpillHashWriter& w, const Impl::PrefixCheckpoint& cp) -> bool {
        const uint8_t kd = (uint8_t)cp.kind;
        if (!w.write_pod(cp.pos) || !w.write_pod(cp.mtp_pos) ||
            !w.write_pod(kd) || !w.write_pod(cp.last_used)) return false;
        if (!w.write_vec(cp.tokens) || !w.write_vec(cp.mtp_tokens) || !w.write_vec(cp.saved_last_h)) return false;
        const uint32_t ng = (uint32_t)cp.gdp.size();
        if (!w.write_pod(ng)) return false;
        for (const auto& g : cp.gdp) {
            if (!w.write_vec(g.q_conv) || !w.write_vec(g.k_conv) ||
                !w.write_vec(g.v_conv) || !w.write_vec(g.ssm)) return false;
        }
        return true;
    };

#ifdef __linux__
    const std::string tmp = path + ".tmp." + std::to_string((unsigned long long)::getpid());
    (void)::unlink(tmp.c_str());
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) { err = "cannot open spill temp file securely: " + tmp; return false; }
    FILE* fp = ::fdopen(fd, "wb");
    if (!fp) { ::close(fd); ::unlink(tmp.c_str()); err = "fdopen failed for spill temp file: " + tmp; return false; }
#else
    const std::string tmp = path + ".tmp";
    FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) { err = "cannot open spill temp file: " + tmp; return false; }
#endif

    NcSpillHeaderV4 hdr{};
    std::memcpy(hdr.magic, "NCSPIL04", 8);
    hdr.version = 4;
    hdr.kv_type = (uint32_t)opts_.kv_type;
    hdr.fingerprint = impl_->model_fingerprint;
    hdr.num_dsa = (uint32_t)cfg_.num_dsa_layers;
    hdr.num_gdp = (uint32_t)cfg_.num_gdp_layers;
    hdr.head_dim = (uint32_t)cfg_.head_dim;
    hdr.dsa_head_dim = (uint32_t)cfg_.dsa_head_dim;
    hdr.dim = (uint32_t)cfg_.dim;
    hdr.mtp_loaded = impl_->mtp.loaded ? 1u : 0u;
    hdr.live_pos = live_pos;
    hdr.live_mtp_pos = live_mtp_pos;
    hdr.n_live_ckpts = (uint32_t)valid_live_ckpts.size();
    hdr.n_parked = (uint32_t)spill_parked.size();

    NcSpillHashWriter w_live{fp};
    bool ok = w_live.write_pod(hdr, false);
    if (ok && live_pos > 0) {
        ok = write_cp(w_live, live_cur_cp) && w_live.write_vec(live_dsa_kv) && w_live.write_vec(live_mtp_kv);
        for (size_t i = 0; ok && i < valid_live_ckpts.size(); ++i) ok = write_cp(w_live, *valid_live_ckpts[i]);
    }
    NcSpillHashWriter w_park{fp};
    for (size_t i = 0; ok && i < spill_parked.size(); ++i) {
        const auto* p = spill_parked[i];
        const uint32_t nck = (uint32_t)p->checkpoints.size();
        ok = w_park.write_pod(p->saved_len) && w_park.write_pod(p->mtp_saved_len) &&
             w_park.write_pod(p->last_used) && w_park.write_vec(p->tokens) &&
             w_park.write_vec(p->mtp_tokens) && w_park.write_vec(p->dsa_kv) &&
             w_park.write_vec(p->mtp_kv) && w_park.write_pod(nck);
        for (size_t ci = 0; ok && ci < p->checkpoints.size(); ++ci) ok = write_cp(w_park, p->checkpoints[ci]);
    }
    if (ok) {
        hdr.live_bytes = w_live.bytes;
        hdr.live_hash = w_live.hash;
        hdr.parked_bytes = w_park.bytes;
        hdr.parked_hash = w_park.hash;
        ok = (std::fseek(fp, 0, SEEK_SET) == 0) && w_live.write_pod(hdr, false) && (std::fflush(fp) == 0);
    }
    if (std::fclose(fp) != 0) ok = false;
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        err = "spill write failed: " + tmp;
        return false;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        err = "spill rename failed: " + ec.message();
        return false;
    }
    const auto fsz = std::filesystem::file_size(path, ec);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!opts_.quiet) {
        std::fprintf(stderr, "[nc] spill-save: saved %d live tok (%zu ckpts) + %zu parked (%.1f MiB) in %.1f ms -> %s\n",
                     live_pos, valid_live_ckpts.size(), spill_parked.size(),
                     (ec ? (double)est_bytes : (double)fsz) / 1048576.0, ms, path.c_str());
    }
    return true;
}

int nc_remove_stale_spill_tmp(const std::string& path) {
    int removed = 0;
#ifdef __linux__
    const std::filesystem::path target(path);
    const std::string prefix = target.filename().string() + ".tmp.";
    std::error_code ec;
    for (std::filesystem::directory_iterator it(target.parent_path(), ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.compare(0, prefix.size(), prefix) != 0) continue;
        const std::string pid = name.substr(prefix.size());
        if (pid.empty() || pid.size() > 9 || pid.find_first_not_of("0123456789") != std::string::npos) continue;
        if (::kill((pid_t)std::stol(pid), 0) == 0 || errno != ESRCH) continue;   // that engine may still be saving
        if (::unlink(it->path().c_str()) == 0) ++removed;
    }
#else
    (void)path;
#endif
    return removed;
}

bool NcEngine::load_spill_state(const std::string& path, std::string& err) {
    if (path.empty()) return false;
    impl_->wait_spill_restore();
    if (const int n = nc_remove_stale_spill_tmp(path); n > 0 && !opts_.quiet) {
        std::fprintf(stderr, "[nc] spill-load: removed %d half-written save(s) of an ended process\n", n);
    }
    std::error_code ec;

    auto t0 = std::chrono::steady_clock::now();
    uint64_t fsz = 0;
#ifdef __linux__
    int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::getuid()) {
        ::close(fd);
        err = "spill state refused: not a regular file owned by current user";
        return false;
    }
    fsz = (uint64_t)st.st_size;
    FILE* fp = ::fdopen(fd, "rb");
    if (!fp) { ::close(fd); return false; }
#else
    if (!std::filesystem::exists(path, ec)) return false;
    fsz = (uint64_t)std::filesystem::file_size(path, ec);
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
#endif

    char magic[8] = {};
    if (std::fread(magic, 1, 8, fp) != 8 || std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        err = "spill state ignored: truncated header";
        std::filesystem::remove(path, ec);
        return false;
    }
    const bool is_v4 = (std::memcmp(magic, "NCSPIL04", 8) == 0);
    const bool is_v3 = (std::memcmp(magic, "NCSPIL03", 8) == 0);
    if (!is_v4 && !is_v3) {
        std::fclose(fp);
        err = "spill state ignored: unrecognized format or old spill version";
        std::filesystem::remove(path, ec);
        return false;
    }

    NcSpillHeaderV4 hdr{};
    uint64_t v3_payload_bytes = 0, v3_payload_hash = 0;
    if (is_v4) {
        NcSpillHashReader rh{fp};
        if (!rh.read_pod(hdr, false) || hdr.version != 4) {
            std::fclose(fp);
            err = "spill state ignored: corrupt NCSPIL04 header";
            std::filesystem::remove(path, ec);
            return false;
        }
    } else {
        NcSpillHeader h3{};
        NcSpillHashReader rh{fp};
        if (!rh.read_pod(h3, false) || h3.version != 3) {
            std::fclose(fp);
            err = "spill state ignored: corrupt NCSPIL03 header";
            std::filesystem::remove(path, ec);
            return false;
        }
        hdr.version = 3;
        hdr.kv_type = h3.kv_type;
        hdr.fingerprint = h3.fingerprint;
        hdr.num_dsa = h3.num_dsa;
        hdr.num_gdp = h3.num_gdp;
        hdr.head_dim = h3.head_dim;
        hdr.dsa_head_dim = h3.dsa_head_dim;
        hdr.dim = h3.dim;
        hdr.mtp_loaded = h3.mtp_loaded;
        hdr.live_pos = h3.live_pos;
        hdr.live_mtp_pos = h3.live_mtp_pos;
        hdr.n_live_ckpts = h3.n_live_ckpts;
        hdr.n_parked = h3.n_parked;
        v3_payload_bytes = h3.payload_bytes;
        v3_payload_hash = h3.payload_hash;
    }

    if (hdr.fingerprint != impl_->model_fingerprint) {
        std::fclose(fp);
        err = "spill state skipped: belongs to a different model (left untouched)";
        return false;
    }
    const bool size_ok = is_v4
        ? (sizeof(NcSpillHeaderV4) + hdr.live_bytes + hdr.parked_bytes == fsz)
        : (sizeof(NcSpillHeader) + v3_payload_bytes == fsz);
    if (hdr.kv_type != (uint32_t)opts_.kv_type ||
        hdr.num_dsa != (uint32_t)cfg_.num_dsa_layers ||
        hdr.num_gdp != (uint32_t)cfg_.num_gdp_layers ||
        hdr.head_dim != (uint32_t)cfg_.head_dim ||
        hdr.dsa_head_dim != (uint32_t)cfg_.dsa_head_dim ||
        hdr.dim != (uint32_t)cfg_.dim ||
        hdr.mtp_loaded != (impl_->mtp.loaded ? 1u : 0u) ||
        hdr.live_pos < 0 || hdr.live_pos > opts_.max_ctx ||
        hdr.live_mtp_pos < 0 || hdr.live_mtp_pos > opts_.max_ctx ||
        hdr.n_live_ckpts > 512 || hdr.n_parked > 64 ||
        !size_ok) {
        std::fclose(fp);
        err = "spill state discarded: incompatible runtime config or truncated file";
        std::filesystem::remove(path, ec);
        return false;
    }

    const size_t max_blob = std::max<size_t>(1024ull * 1048576ull, nc_effective_spill_max_bytes(opts_) * 2ull);
    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    const NcKvType kvt = impl_->dsa_caches.empty() ? opts_.kv_type : impl_->dsa_caches[0].kv_type;

    auto read_cp_with = [&](NcSpillHashReader& rd, Impl::PrefixCheckpoint& cp, const NcConfig& c, int max_ctx) -> bool {
        uint8_t kd = 0;
        if (!rd.read_pod(cp.pos) || !rd.read_pod(cp.mtp_pos) ||
            !rd.read_pod(kd) || !rd.read_pod(cp.last_used)) return false;
        cp.kind = (kd <= (uint8_t)NcCheckpointKind::SystemPrefix) ? (NcCheckpointKind)kd : NcCheckpointKind::TurnEnd;
        if (cp.pos < 0 || cp.pos > max_ctx || cp.mtp_pos < 0 || cp.mtp_pos > max_ctx) return false;
        if (!rd.read_vec(cp.tokens, (uint64_t)max_ctx) ||
            !rd.read_vec(cp.mtp_tokens, (uint64_t)max_ctx) ||
            !rd.read_vec(cp.saved_last_h, (uint64_t)c.dim)) return false;
        if ((int)cp.tokens.size() != cp.pos || (int)cp.mtp_tokens.size() != cp.mtp_pos ||
            (int)cp.saved_last_h.size() != c.dim) return false;
        uint32_t ng = 0;
        if (!rd.read_pod(ng) || (int)ng != c.num_gdp_layers) return false;
        cp.gdp.resize(ng);
        for (uint32_t i = 0; i < ng; ++i) {
            if (!rd.read_vec(cp.gdp[i].q_conv, q_bytes) ||
                !rd.read_vec(cp.gdp[i].k_conv, k_bytes) ||
                !rd.read_vec(cp.gdp[i].v_conv, v_bytes) ||
                !rd.read_vec(cp.gdp[i].ssm, s_bytes)) return false;
            if (cp.gdp[i].q_conv.size() != q_bytes || cp.gdp[i].k_conv.size() != k_bytes ||
                cp.gdp[i].v_conv.size() != v_bytes || cp.gdp[i].ssm.size() != s_bytes) return false;
        }
        return true;
    };

    NcSpillHashReader r_live{fp};
    Impl::PrefixCheckpoint live_cur_cp;
    std::vector<uint8_t> live_dsa_kv, live_mtp_kv;
    std::vector<Impl::PrefixCheckpoint> live_ckpts;
    bool ok = true;
    if (hdr.live_pos > 0) {
        ok = read_cp_with(r_live, live_cur_cp, cfg_, opts_.max_ctx) &&
             r_live.read_vec(live_dsa_kv, max_blob) && r_live.read_vec(live_mtp_kv, max_blob);
        const size_t expect_dsa = (size_t)cfg_.num_dsa_layers * impl_->dsa_layer_bytes(cfg_, kvt, hdr.live_pos);
        const size_t expect_mtp = (impl_->mtp.loaded && hdr.live_mtp_pos > 0)
                                ? impl_->dsa_layer_bytes(cfg_, impl_->mtp.cache.kv_type, hdr.live_mtp_pos) : 0;
        if (ok && (live_cur_cp.pos != hdr.live_pos || live_cur_cp.mtp_pos != hdr.live_mtp_pos ||
                   live_dsa_kv.size() != expect_dsa || live_mtp_kv.size() != expect_mtp)) {
            ok = false;
        }
        if (ok) {
            live_ckpts.resize(hdr.n_live_ckpts);
            for (uint32_t i = 0; ok && i < hdr.n_live_ckpts; ++i) ok = read_cp_with(r_live, live_ckpts[i], cfg_, opts_.max_ctx);
        }
    }

    if (is_v4) {
        if (!ok || r_live.bytes != hdr.live_bytes || r_live.hash != hdr.live_hash) {
            std::fclose(fp);
            std::filesystem::remove(path, ec);
            err = "corrupt spill live state discarded";
            return false;
        }
    }

    auto read_parked_list = [&](NcSpillHashReader& rd,
                                uint32_t n_parked,
                                const NcConfig& c,
                                int max_ctx,
                                bool mtp_loaded,
                                NcKvType mtp_kvt,
                                std::vector<std::unique_ptr<Impl::ParkedConversation>>& out) -> bool {
        for (uint32_t i = 0; i < n_parked; ++i) {
            std::unique_ptr<Impl::ParkedConversation> p(new Impl::ParkedConversation());
            uint32_t nck = 0;
            bool pok = rd.read_pod(p->saved_len) && rd.read_pod(p->mtp_saved_len) &&
                       rd.read_pod(p->last_used) && rd.read_vec(p->tokens, (uint64_t)max_ctx) &&
                       rd.read_vec(p->mtp_tokens, (uint64_t)max_ctx) &&
                       rd.read_vec(p->dsa_kv, max_blob) && rd.read_vec(p->mtp_kv, max_blob) &&
                       rd.read_pod(nck);
            if (!pok || p->saved_len < 0 || p->saved_len > max_ctx ||
                p->mtp_saved_len < 0 || p->mtp_saved_len > max_ctx ||
                (int)p->tokens.size() != p->saved_len ||
                (int)p->mtp_tokens.size() != p->mtp_saved_len || nck > 512) {
                return false;
            }
            const size_t expect_pdsa = (size_t)c.num_dsa_layers * impl_->dsa_layer_bytes(c, kvt, p->saved_len);
            const size_t expect_pmtp = (mtp_loaded && p->mtp_saved_len > 0)
                                     ? impl_->dsa_layer_bytes(c, mtp_kvt, p->mtp_saved_len) : 0;
            if (p->dsa_kv.size() != expect_pdsa || p->mtp_kv.size() != expect_pmtp) return false;
            p->checkpoints.resize(nck);
            for (uint32_t ci = 0; ci < nck; ++ci) {
                if (!read_cp_with(rd, p->checkpoints[ci], c, max_ctx)) return false;
            }
            out.push_back(std::move(p));
        }
        return true;
    };

    std::vector<std::unique_ptr<Impl::ParkedConversation>> loaded_parked;
    if (!is_v4) {
        if (ok) {
            ok = read_parked_list(r_live, hdr.n_parked, cfg_, opts_.max_ctx,
                                  impl_->mtp.loaded, impl_->mtp.cache.kv_type, loaded_parked);
        }
        std::fclose(fp);
        std::filesystem::remove(path, ec);
        if (!ok || r_live.bytes != v3_payload_bytes || r_live.hash != v3_payload_hash) {
            err = "corrupt spill state discarded";
            return false;
        }
    }

    if (hdr.live_pos > 0) {
        if (!impl_->ensure_kv_mapped(std::max(hdr.live_pos, hdr.live_mtp_pos), cfg_, opts_, stats_, err)) {
            if (is_v4) { std::fclose(fp); std::filesystem::remove(path, ec); }
            reset_state();
            return false;
        }
        size_t h2d = 0;
        if (!impl_->copy_host_kv_to_device(cfg_, live_dsa_kv, hdr.live_pos, hdr.live_pos,
                                           live_mtp_kv, hdr.live_mtp_pos, hdr.live_mtp_pos, &h2d, err) ||
            !impl_->restore_gdp_checkpoint(cfg_, live_cur_cp, err)) {
            if (is_v4) { std::fclose(fp); std::filesystem::remove(path, ec); }
            reset_state();
            return false;
        }
        cur_pos_ = hdr.live_pos;
        active_tokens_ = live_cur_cp.tokens;
        impl_->prefix_kv.kv_tokens = live_cur_cp.tokens;
        if (impl_->mtp.loaded) {
            impl_->mtp.pos = hdr.live_mtp_pos;
            impl_->prefix_kv.mtp_kv_tokens = live_cur_cp.mtp_tokens;
        } else {
            impl_->prefix_kv.mtp_kv_tokens.clear();
        }
        impl_->checkpoints.clear();
        for (auto& c : live_ckpts) {
            if (impl_->prefix_kv.checkpoint_valid(c, impl_->mtp.loaded)) {
                c.last_used = ++impl_->ckpt_clock;
                impl_->checkpoints.push_back(std::move(c));
            }
        }
        while (impl_->checkpoints.size() > impl_->max_checkpoints) {
            const size_t victim = nc_select_checkpoint_victim(impl_->checkpoints);
            impl_->checkpoints.erase(impl_->checkpoints.begin() + (ptrdiff_t)victim);
        }
    }

    bool bg_launched = false;
    if (is_v4) {
        if (hdr.n_parked > 0 && hdr.parked_bytes > 0 && impl_->conv_cache_bytes > 0) {
            // §3.2: Restore parked conversations asynchronously in the background so READY is not blocked.
            bg_launched = true;
            Impl* impl_ptr = impl_.get();
            const NcConfig bg_cfg = cfg_;
            const int bg_max_ctx = opts_.max_ctx;
            const bool bg_quiet = opts_.quiet;
            const bool bg_mtp_loaded = impl_->mtp.loaded;
            const NcKvType bg_mtp_kvt = impl_->mtp.cache.kv_type;
            const uint32_t bg_n_parked = hdr.n_parked;
            const uint64_t bg_pbytes = hdr.parked_bytes;
            const uint64_t bg_phash = hdr.parked_hash;
            impl_->spill_bg_thr = std::thread([impl_ptr, fp, path, bg_cfg, bg_max_ctx, bg_quiet,
                                               bg_mtp_loaded, bg_mtp_kvt, bg_n_parked, bg_pbytes, bg_phash,
                                               kvt, max_blob, q_bytes, k_bytes, v_bytes, s_bytes]() {
                const auto bt0 = std::chrono::steady_clock::now();
                NcSpillHashReader rp{fp};
                auto read_cp_bg = [&](Impl::PrefixCheckpoint& cp) -> bool {
                    uint8_t kd = 0;
                    if (!rp.read_pod(cp.pos) || !rp.read_pod(cp.mtp_pos) ||
                        !rp.read_pod(kd) || !rp.read_pod(cp.last_used)) return false;
                    cp.kind = (kd <= (uint8_t)NcCheckpointKind::SystemPrefix) ? (NcCheckpointKind)kd : NcCheckpointKind::TurnEnd;
                    if (cp.pos < 0 || cp.pos > bg_max_ctx || cp.mtp_pos < 0 || cp.mtp_pos > bg_max_ctx) return false;
                    if (!rp.read_vec(cp.tokens, (uint64_t)bg_max_ctx) ||
                        !rp.read_vec(cp.mtp_tokens, (uint64_t)bg_max_ctx) ||
                        !rp.read_vec(cp.saved_last_h, (uint64_t)bg_cfg.dim)) return false;
                    if ((int)cp.tokens.size() != cp.pos || (int)cp.mtp_tokens.size() != cp.mtp_pos ||
                        (int)cp.saved_last_h.size() != bg_cfg.dim) return false;
                    uint32_t ng = 0;
                    if (!rp.read_pod(ng) || (int)ng != bg_cfg.num_gdp_layers) return false;
                    cp.gdp.resize(ng);
                    for (uint32_t i = 0; i < ng; ++i) {
                        if (!rp.read_vec(cp.gdp[i].q_conv, q_bytes) ||
                            !rp.read_vec(cp.gdp[i].k_conv, k_bytes) ||
                            !rp.read_vec(cp.gdp[i].v_conv, v_bytes) ||
                            !rp.read_vec(cp.gdp[i].ssm, s_bytes)) return false;
                        if (cp.gdp[i].q_conv.size() != q_bytes || cp.gdp[i].k_conv.size() != k_bytes ||
                            cp.gdp[i].v_conv.size() != v_bytes || cp.gdp[i].ssm.size() != s_bytes) return false;
                    }
                    return true;
                };
                std::vector<std::unique_ptr<Impl::ParkedConversation>> bg_parked;
                bool pok = true;
                for (uint32_t i = 0; pok && i < bg_n_parked; ++i) {
                    std::unique_ptr<Impl::ParkedConversation> p(new Impl::ParkedConversation());
                    uint32_t nck = 0;
                    pok = rp.read_pod(p->saved_len) && rp.read_pod(p->mtp_saved_len) &&
                          rp.read_pod(p->last_used) && rp.read_vec(p->tokens, (uint64_t)bg_max_ctx) &&
                          rp.read_vec(p->mtp_tokens, (uint64_t)bg_max_ctx) &&
                          rp.read_vec(p->dsa_kv, max_blob) && rp.read_vec(p->mtp_kv, max_blob) &&
                          rp.read_pod(nck);
                    if (!pok || p->saved_len < 0 || p->saved_len > bg_max_ctx ||
                        p->mtp_saved_len < 0 || p->mtp_saved_len > bg_max_ctx ||
                        (int)p->tokens.size() != p->saved_len ||
                        (int)p->mtp_tokens.size() != p->mtp_saved_len || nck > 512) {
                        pok = false;
                        break;
                    }
                    const size_t expect_pdsa = (size_t)bg_cfg.num_dsa_layers * impl_ptr->dsa_layer_bytes(bg_cfg, kvt, p->saved_len);
                    const size_t expect_pmtp = (bg_mtp_loaded && p->mtp_saved_len > 0)
                                             ? impl_ptr->dsa_layer_bytes(bg_cfg, bg_mtp_kvt, p->mtp_saved_len) : 0;
                    if (p->dsa_kv.size() != expect_pdsa || p->mtp_kv.size() != expect_pmtp) {
                        pok = false;
                        break;
                    }
                    p->checkpoints.resize(nck);
                    for (uint32_t ci = 0; pok && ci < nck; ++ci) pok = read_cp_bg(p->checkpoints[ci]);
                    if (pok) bg_parked.push_back(std::move(p));
                }
                std::fclose(fp);
                std::error_code bec;
                std::filesystem::remove(path, bec);

                if (!pok || rp.bytes != bg_pbytes || rp.hash != bg_phash) {
                    if (!bg_quiet) {
                        std::fprintf(stderr, "[nc] spill-restore(bg): corrupt parked section discarded (live state intact)\n");
                    }
                    return;
                }
                size_t restored = 0;
                {
                    std::lock_guard<std::mutex> lk(impl_ptr->parked_mu);
                    for (auto& p : bg_parked) {
                        const size_t pb = p->total_bytes();
                        if ((int)impl_ptr->parked.size() < impl_ptr->conv_cache_slots &&
                            impl_ptr->parked_bytes + pb <= impl_ptr->conv_cache_bytes) {
                            p->last_used = ++impl_ptr->park_clock;
                            impl_ptr->parked_bytes += pb;
                            impl_ptr->parked.push_back(std::move(p));
                            restored++;
                        }
                    }
                }
                const double bms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - bt0).count();
                if (!bg_quiet) {
                    std::fprintf(stderr, "[nc] spill-restore(bg): restored %zu parked (%.1f MiB) in %.1f ms\n",
                                 restored, (double)bg_pbytes / 1048576.0, bms);
                }
            });
        } else {
            std::fclose(fp);
            std::filesystem::remove(path, ec);
        }
    }

    size_t restored_parked = 0;
    if (!is_v4 && impl_->conv_cache_bytes > 0) {
        std::lock_guard<std::mutex> lk(impl_->parked_mu);
        for (auto& p : loaded_parked) {
            const size_t pb = p->total_bytes();
            if ((int)impl_->parked.size() < impl_->conv_cache_slots &&
                impl_->parked_bytes + pb <= impl_->conv_cache_bytes) {
                p->last_used = ++impl_->park_clock;
                impl_->parked_bytes += pb;
                impl_->parked.push_back(std::move(p));
                restored_parked++;
            }
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!opts_.quiet) {
        if (bg_launched) {
            std::fprintf(stderr, "[nc] spill-restore: restored %d live tok (%zu ckpts, %.1f MiB) in %.1f ms (+ %u parked loading in bg, %.1f MiB)\n",
                         cur_pos_, impl_->checkpoints.size(), (double)hdr.live_bytes / 1048576.0, ms,
                         hdr.n_parked, (double)hdr.parked_bytes / 1048576.0);
        } else {
            std::fprintf(stderr, "[nc] spill-restore: restored %d live tok (%zu ckpts) + %zu parked (%.1f MiB) in %.1f ms\n",
                         cur_pos_, impl_->checkpoints.size(), restored_parked,
                         (double)fsz / 1048576.0, ms);
        }
    }
    return true;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(token_ids, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                       bool need_full_logits,
                                       std::vector<float>* out_last_logits,
                                       int* out_greedy_id,
                                       std::string& err,
                                       const int* cache_ids) {
    return forward_input_impl(nullptr, emb_bf16, T, need_full_logits, out_last_logits, out_greedy_id, err, cache_ids);
}

bool NcEngine::forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err,
                                  const int* cache_ids) {
    if (T <= 0) return true;
    if (!token_ids && !emb_bf16) {
        err = "forward_input_impl: both token_ids and emb_bf16 are null";
        return false;
    }
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const int* track_ids = token_ids ? token_ids : cache_ids;
    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    int done = 0;
    while (done < T) {
        int chunk = std::min(T - done, opts_.max_chunk);
        if (!impl_->ensure_kv_mapped(cur_pos_ + chunk, cfg_, opts_, stats_, err)) return false;
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, track_ids ? (track_ids + done) : nullptr,
                                        chunk, impl_->checkpoints);

        impl_->wait_emb_stage();
        if (token_ids) {
            impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->h_emb_stage);
        } else {
            std::memcpy(impl_->h_emb_stage, emb_bf16 + (size_t)done * H, (size_t)chunk * H * sizeof(uint16_t));
        }
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        NC_CUDA_CHECK(cudaMemcpyAsync(g0.d_emb_in, impl_->h_emb_stage,
                                      (size_t)chunk * H * 2, cudaMemcpyHostToDevice, g0.stream));
        impl_->mark_emb_stage(g0);
        {
            // An earlier unchecked runtime call (HIP: e.g. a probe the platform does not support) can leave a sticky last error; report and clear it
            // here so the launch check below only sees this launch.
            const cudaError_t stale = cudaGetLastError();
            if (stale != cudaSuccess && std::getenv("NC_STALE_ERR_TRACE") != nullptr)
                std::fprintf(stderr, "[nc] stale runtime error before first launch: %s\n", cudaGetErrorString(stale));
        }
        nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams, chunk, H, R, g0.stream);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        auto t_chunk0 = (impl_->prefill_prof && chunk >= 64) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (impl_->prefill_prof && chunk >= 64) {
            impl_->prof_ev_router_ms = impl_->prof_peer_cold_ms = impl_->prof_cpu_wait_ms = 0.0;
            impl_->prof_gpu_tasks = impl_->prof_peer_tasks = impl_->prof_pcold_exps = impl_->prof_pcold_tasks = 0;
            impl_->prof_cpu_exps = impl_->prof_cpu_tasks = 0;
        }
        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)chunk * H, opts_.dump_taps_dir + "/embed.bin");
        }

        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk <= 6 && impl_->is_gguf);
                // Everything up to the host wait on ev_router: router, mixer, wide write and the dense / shared FFN.
                auto pre_dispatch = [&]() {
                    if (spec.ffn == FfnKind::MOE) {
                        uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                         ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                             bw.moe.shortcut_pre_norm, g.d_shortcut,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                        impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                    }

                    uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                         bw.attn_norm, g.d_normed,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                    if (spec.mixer == MixerKind::GDP) {
                        impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                    } else {
                        impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                             cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk, attn_q8);
                    }

                    nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                                  bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);

                    if (spec.ffn == FfnKind::DENSE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        nc_linear(g.cublas, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, g.d_fp8_deq, g.stream, ffn_q8, g.d_act_q8, g.fp8_deq_elems);
                        uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                        nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                        nc_linear(g.cublas, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, g.d_fp8_deq, g.stream, dinter_q8, g.d_act_q8, g.fp8_deq_elems);
                        nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    } else if (spec.ffn == FfnKind::MOE) {
                        uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                        nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                             bw.ffn_norm, g.d_ffn_in,
                                             chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                        impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    }
                };
                // GDP blocks do not depend on the position, so their decode / verify segment is the same work every
                // step: with --cuda-graph it is one graph launch instead of ~20 kernel launches.
                if (impl_->seg_graphs_on && spec.mixer == MixerKind::GDP && chunk <= 6 && !do_dump) {
                    const uint64_t key = (uint64_t)b | ((uint64_t)chunk << 16) |
                                         ((uint64_t)(impl_->record_gdp_hist ? 1 : 0) << 24) | ((uint64_t)(dec_q8 ? 1 : 0) << 25);
                    if (spec.ffn == FfnKind::MOE) impl_->commit_moe_promotions(bw.moe);
                    if (!impl_->run_segment(g, key, pre_dispatch, err)) return false;
                } else {
                    pre_dispatch();
                }

                if (spec.ffn == FfnKind::MOE) {
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    if (impl_->seg_graphs_on && impl_->graph_ext && chunk <= 6 && !do_dump) {
                        impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan, false);
                        const uint64_t tail_key = (uint64_t)b | ((uint64_t)chunk << 16) | (1ULL << 26);
                        auto post_moe = [&]() {
                            uint8_t* lat_q8 = nc_qtype_is_kquant(bw.moe.up_proj.qtype) ? g.d_act_q8 : nullptr;
                            nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed,
                                                   chunk, cfg_.expert_latent_dim, cfg_.norm_eps, g.stream, lat_q8);
                            nc_linear(g.cublas, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out,
                                      chunk, g.d_fp8_deq, g.stream, lat_q8, g.d_act_q8, g.fp8_deq_elems);
                            nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                          bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                          cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                        };
                        if (!impl_->run_segment(g, tail_key, post_moe, err)) return false;
                    } else {
                        impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                        nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                      bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                      cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    }
                }

                if (do_dump && done == 0 && (b <= 5 || b == cfg_.num_blocks() - 1)) {
                    char fn[256];
                    std::snprintf(fn, sizeof(fn), "%s/block_%02d_streams.bin", opts_.dump_taps_dir.c_str(), b);
                    impl_->dump_f32_device(gi, g.d_streams, (size_t)chunk * R * H, fn);
                }
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        cur_pos_ += chunk;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        uint8_t* head_q8 = (chunk <= 6 && is_last_chunk && (!token_ids || !impl_->mtp.loaded) &&
                            nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        nc_wide_read_rmsnorm(gl.d_streams, gl.d_readout_logit,
                             gl.d_final_norm_w, gl.d_final_h,
                             chunk, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);

        // If MTP is loaded, populate MTP KV cache for (token[done], prev_last_h) whenever continuing
        // an existing sequence (had_prev || done > 0), then batch-populate the remaining chunk - 1 pairs.
        auto t_mtp0 = (impl_->prefill_prof && chunk >= 64) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (token_ids && impl_->mtp.loaded) {
            if ((done > 0 || had_prev) && impl_->mtp.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, token_ids[done], gl.d_saved_last_h,
                                    nullptr, opts_.shortcut_overlap, 0, stats_);
            }
            if (chunk > 1) {
                int mtp_batch = std::min(chunk - 1, opts_.max_ctx - impl_->mtp.pos);
                if (mtp_batch > 0) {
                    impl_->run_mtp_batch(gl, cfg_, token_ids + done + 1, gl.d_final_h,
                                         mtp_batch, nullptr, opts_.shortcut_overlap, 0, stats_);
                }
            }
        }
        if (impl_->prefill_prof && chunk >= 64) {
            cudaStreamSynchronize(gl.stream);
            const auto t_now = std::chrono::steady_clock::now();
            const double tot_ms = std::chrono::duration<double, std::milli>(t_now - t_chunk0).count();
            const double mtp_ms = std::chrono::duration<double, std::milli>(t_now - t_mtp0).count();
            std::fprintf(stderr, "[nc-prof] chunk=%d pos=%d | tot=%.1fms (%.1f tok/s) | ev_router=%.1fms peer_cold_enq=%.1fms cpu_wait=%.1fms mtp=%.1fms | tasks: gpu0=%lld peer=%lld pcold=%lld(%lld exp) cpu=%lld(%lld exp)\n",
                         chunk, cur_pos_, tot_ms, (double)chunk * 1000.0 / std::max(tot_ms, 1e-3),
                         impl_->prof_ev_router_ms, impl_->prof_peer_cold_ms, impl_->prof_cpu_wait_ms, mtp_ms,
                         (long long)impl_->prof_gpu_tasks, (long long)impl_->prof_peer_tasks,
                         (long long)impl_->prof_pcold_tasks, (long long)impl_->prof_pcold_exps,
                         (long long)impl_->prof_cpu_tasks, (long long)impl_->prof_cpu_exps);
        }

        // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
        const __nv_bfloat16* last_h = gl.d_final_h + (size_t)(chunk - 1) * H;
        cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            active_tokens_.push_back(track_ids ? track_ids[done - chunk + ci] : -1);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)chunk * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                nc_linear_f32(gl.cublas, last_h, gl.output_w, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, (chunk == 1) ? head_q8 : nullptr, gl.d_act_q8, gl.fp8_deq_elems);
            }

            if (need_full_logits && out_last_logits) {
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_greedy_id, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            } else if (!impl_->defer_final_sync) {
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                               int stop_token_id, int max_emit, int max_drafts) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err, stop_token_id, max_emit, max_drafts);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err,
                               int stop_token_id, int max_emit, int max_drafts) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err, stop_token_id, max_emit, max_drafts);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err,
                             int stop_token_id, int max_emit, int max_drafts) {
    out_tokens.clear();
    const int draft_cap = (max_drafts >= 0) ? std::min(5, max_drafts) : 5;
    const int hard_cap = std::min(draft_cap, std::max(0, opts_.max_ctx - cur_pos_ - 1)); // history holds up to 1 + 5 = 6 positions
    depth = std::min(depth, hard_cap);
    const int lookup_cap = std::min(hard_cap, nc_max_verify_drafts(opts_.lookup_max_t, opts_.max_chunk));
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0 && lookup_cap >= 1);
    depth = nc_max_verify_drafts(depth, opts_.max_chunk);   // --chunk 1: 0, plain decode
    int req_depth = depth;
    if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) {
                impl_->mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(lookup_cap, 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        if (!impl_->mtp.loaded || req_depth <= 0) {
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            return true;
        }
        // 1. Draft `req_depth` tokens sequentially using 1-layer MTP head
        const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
        if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
        draft_ids.reserve((size_t)req_depth);
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;

        for (int d = 0; d < req_depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            cur_h = gl.d_final_h;
            const NcLinearWeight& draft_head = (gl.output_w_draft.raw != nullptr) ? gl.output_w_draft : gl.output_w;
            auto draft_lm_step = [&]() {
                nc_linear_f32(gl.cublas, gl.d_final_h, draft_head, gl.d_logits, 1, gl.d_fp8_deq, gl.stream, nullptr, gl.d_act_q8, gl.fp8_deq_elems);
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            };
            if (impl_->seg_graphs_on && impl_->graph_ext) {
                if (!impl_->run_segment(gl, 0x20000030ULL, draft_lm_step, err)) return false;
            } else {
                draft_lm_step();
            }
            int pred = 0;
            if (gl.h_pred_pinned) {
                cudaMemcpyAsync(gl.h_pred_pinned, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
                cudaStreamSynchronize(gl.stream);
                pred = gl.h_pred_pinned[0];
            } else {
                cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream);
                cudaStreamSynchronize(gl.stream);
            }
            draft_ids.push_back(pred);
            cur_tok = pred;
        }
    }

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->defer_final_sync = true;   // the lm_head + argmax below go on the same stream and end in one sync
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->defer_final_sync = false;
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const uint8_t* v_head_q8 = (Vlen <= 6 && impl_->is_gguf && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
    nc_linear_f32(gl.cublas, gl.d_final_h, gl.output_w, gl.d_logits, Vlen, gl.d_fp8_deq, gl.stream, v_head_q8, gl.d_act_q8, gl.fp8_deq_elems);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        // Also the trunk's error check: forward_tokens left its final sync to this one (defer_final_sync).
        int32_t* h_tids = (gl.h_pred_pinned && Vlen <= 8) ? gl.h_pred_pinned : target_ids.data();
        NC_CUDA_CHECK(cudaMemcpyAsync(h_tids, gl.d_argmax_id, (size_t)Vlen * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        if (h_tids != target_ids.data()) std::memcpy(target_ids.data(), h_tids, (size_t)Vlen * sizeof(int32_t));

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else if (impl_->gpu_spec_sample && gl.d_spec_fast != nullptr &&
               sp->temp > 0.0f && sp->min_p > 0.0f && sp->min_p < 1.0f &&
               Vlen <= GpuCtx::SPEC_MAX_ROWS) {
        // Batched GPU min_p compaction: 1 tiny pinned D2H (Vlen * ~2 KiB) + 1 sync instead of Vlen * 1 MiB pageable D2H + CPU full-vocab scan.
        const int V = cfg_.vocab_size;
        const float min_off = sp->temp * std::log(sp->min_p);
        nc_filter_logits_batched_f32(gl.d_logits, V, Vlen, min_off,
                                     gl.d_spec_blk_val, gl.d_spec_blk_id,
                                     gl.d_spec_fast,
                                     gl.d_spec_extra_val, gl.d_spec_extra_id, GpuCtx::SPEC_EXTRA_MAX,
                                     gl.stream);
        NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_spec_fast, gl.d_spec_fast,
                                      (size_t)Vlen * sizeof(NcSpecRowFast), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

        NcSamplingDist dist_row;
        std::vector<std::pair<float, int>> cands;
        auto build_row_dist = [&](int i) -> bool {
            const NcSpecRowFast& rf = gl.h_spec_fast[i];
            const int cnt = rf.cnt;
            if (cnt <= 0) {
                cands.clear();
                nc_sampling_dist_from_cands(cands, rf.max_val, rf.argmax_id, *sp, dist_row);
                return true;
            }
            if (cnt <= NcSpecRowFast::INLINE_MAX + GpuCtx::SPEC_EXTRA_MAX) {
                cands.resize((size_t)cnt);
                const int n_inl = std::min(cnt, NcSpecRowFast::INLINE_MAX);
                for (int k = 0; k < n_inl; ++k) cands[(size_t)k] = {rf.val[k], rf.id[k]};
                if (cnt > NcSpecRowFast::INLINE_MAX) {
                    const int n_ext = cnt - NcSpecRowFast::INLINE_MAX;
                    const size_t off = (size_t)i * (size_t)GpuCtx::SPEC_EXTRA_MAX;
                    NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_spec_extra_val, gl.d_spec_extra_val + off,
                                                  (size_t)n_ext * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_spec_extra_id, gl.d_spec_extra_id + off,
                                                  (size_t)n_ext * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
                    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                    for (int k = 0; k < n_ext; ++k) {
                        cands[(size_t)(NcSpecRowFast::INLINE_MAX + k)] = {gl.h_spec_extra_val[k], gl.h_spec_extra_id[k]};
                    }
                }
                nc_sampling_dist_from_cands(cands, rf.max_val, rf.argmax_id, *sp, dist_row);
                return true;
            }
            // Rare extreme flat-logit overflow (>4352 surviving candidates): exact full-row fallback
            std::vector<float>& row = impl_->h_spec_logits;
            row.resize((size_t)V);
            NC_CUDA_CHECK(cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                          cudaMemcpyDeviceToHost, gl.stream));
            NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            nc_sampling_dist(row.data(), V, *sp, dist_row);
            return true;
        };

        bool all_ok = true;
        for (size_t i = 0; i < draft_ids.size(); ++i) {
            if (!build_row_dist((int)i)) return false;
            bool ok_step = false;
            out_tokens.push_back(nc_spec_accept_or_resample(dist_row, draft_ids[i], *rng, ok_step));
            if (!ok_step) { all_ok = false; break; }
            ++accepted;
        }
        if (all_ok) {
            if (!build_row_dist((int)draft_ids.size())) return false;
            out_tokens.push_back(nc_sample_dist(dist_row, *rng));
        }
    } else {
        // so a rejected draft skips the rows behind it.
        const int V = cfg_.vocab_size;
        std::vector<float>& row = impl_->h_spec_logits;
        row.resize((size_t)V);
        std::string copy_err;
        auto target_logits = [&](int i) -> const float* {
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return nullptr; }
            return row.data();
        };
        accepted = nc_spec_verify_drafts(draft_ids, V, *sp, target_logits, *rng, out_tokens);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
    }

    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // Clamp accepted drafts at stop_token_id (EOS) or remaining output budget (max_emit) BEFORE
    // rollback so GPU GDP/KV state and active_tokens_ never overshoot past the end of a reply.
    accepted = nc_clamp_mtp_accepted(out_tokens, accepted, stop_token_id, max_emit);

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted` (one copy kernel per GPU)
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        // One rollback launch per GPU over all of its GDP blocks (was 4 cudaMemcpyAsync + cudaSetDevice per block).
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if (g.d_rb_desc == nullptr) {
                std::vector<NcRollbackDesc> descs;
                for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
                    const auto& bw = impl_->blocks[(size_t)b];
                    if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                    auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                    descs.push_back({gs.q_conv, gs.q_conv_hist, (unsigned long long)(q_sz * 2)});
                    descs.push_back({gs.k_conv, gs.k_conv_hist, (unsigned long long)(k_sz * 2)});
                    descs.push_back({gs.v_conv, gs.v_conv_hist, (unsigned long long)(v_sz * 2)});
                    descs.push_back({gs.ssm,    gs.ssm_hist,    (unsigned long long)(s_sz * 4)});
                }
                if (descs.empty()) continue;
                NcRollbackDesc* d_tmp = nullptr;
                cudaError_t de = cudaMalloc(&d_tmp, descs.size() * sizeof(NcRollbackDesc));
                if (de == cudaSuccess)
                    de = cudaMemcpy(d_tmp, descs.data(), descs.size() * sizeof(NcRollbackDesc), cudaMemcpyHostToDevice);
                if (de != cudaSuccess) {
                    if (d_tmp) cudaFree(d_tmp);
                    err = std::string("MTP rollback descriptors: ") + cudaGetErrorString(de);
                    return false;
                }
                g.d_rb_desc = d_tmp;                    // published only once complete
                g.n_rb_desc = (int)descs.size();
                g.rb_max_bytes = std::max({q_sz * 2, k_sz * 2, v_sz * 2, s_sz * 4});
            }
            nc_rollback_copy(g.d_rb_desc, g.n_rb_desc, accepted, g.rb_max_bytes, g.stream);
            NC_CUDA_CHECK(cudaGetLastError());
        }
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    nullptr, false, 0, stats_);
            }
        }
    }
    return true;
}

bool NcEngine::has_mmproj() const {
    return impl_ && impl_->mmproj.is_loaded();
}

bool NcEngine::probe_image_file(const std::string& path, int& out_tokens,
                                std::array<uint8_t, 32>& out_sha256, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.probe_image_file(path, out_tokens, out_sha256, err);
}

bool NcEngine::probe_image_url(const std::string& url, int& out_tokens,
                               std::array<uint8_t, 32>& out_sha256, std::string& err) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.probe_image_url(url, out_tokens, out_sha256, err);
}

void NcEngine::start_mmproj_preload() {
    if (!has_mmproj() || !nc_env_flag("STRATA_NC_MMPROJ_PRELOAD")) return;
    if (impl_->mmproj_bg_thr.joinable()) return;
    Impl* impl_ptr = impl_.get();
    const bool quiet = opts_.quiet;
    impl_->mmproj_bg_thr = std::thread([impl_ptr, quiet]() {
        std::string perr;
        if (!impl_ptr->mmproj.preload_weights(perr) && !quiet) {
            std::fprintf(stderr, "[mmproj] background weight preload failed: %s\n", perr.c_str());
        }
    });
}

bool NcEngine::encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                                 int& out_tokens, std::string& err,
                                 std::array<uint8_t, 32>* out_sha256) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_file(path, out_bf16, out_tokens, err, out_sha256);
}

bool NcEngine::encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                                int& out_tokens, std::string& err,
                                std::array<uint8_t, 32>* out_sha256) const {
    if (!has_mmproj()) { err = "mmproj not loaded (pass --mmproj PATH)"; return false; }
    return impl_->mmproj.encode_image_url(url, out_bf16, out_tokens, err, out_sha256);
}

bool nc_test_spill_v4_codec(std::string& err) {
    const std::string tmp = "/tmp/nc_unit_test_spill_v4.bin";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    const std::vector<uint8_t> live_blob = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<uint8_t> park_blob = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109};

    auto write_v4 = [&]() -> bool {
        FILE* fp = std::fopen(tmp.c_str(), "wb");
        if (!fp) return false;
        NcSpillHeaderV4 hdr{};
        std::memcpy(hdr.magic, "NCSPIL04", 8);
        hdr.version = 4;
        hdr.live_pos = 16;
        hdr.n_parked = 1;
        NcSpillHashWriter wl{fp};
        bool ok = wl.write_pod(hdr, false) && wl.write_vec(live_blob);
        NcSpillHashWriter wp{fp};
        ok = ok && wp.write_vec(park_blob);
        if (ok) {
            hdr.live_bytes = wl.bytes;
            hdr.live_hash = wl.hash;
            hdr.parked_bytes = wp.bytes;
            hdr.parked_hash = wp.hash;
            ok = (std::fseek(fp, 0, SEEK_SET) == 0) && wl.write_pod(hdr, false) && (std::fflush(fp) == 0);
        }
        return (std::fclose(fp) == 0) && ok;
    };

    auto verify_v4 = [&](bool& live_ok, bool& park_ok) -> bool {
        live_ok = false;
        park_ok = false;
        FILE* fp = std::fopen(tmp.c_str(), "rb");
        if (!fp) return false;
        NcSpillHashReader rh{fp};
        NcSpillHeaderV4 hdr{};
        if (!rh.read_pod(hdr, false) || std::memcmp(hdr.magic, "NCSPIL04", 8) != 0 || hdr.version != 4) {
            std::fclose(fp);
            return false;
        }
        NcSpillHashReader rl{fp};
        std::vector<uint8_t> lb;
        live_ok = rl.read_vec(lb, 1024) && rl.bytes == hdr.live_bytes && rl.hash == hdr.live_hash && lb == live_blob;
        if (!live_ok) { std::fclose(fp); return true; }
        // Async parked read from same FILE* cursor
        std::thread bg([fp, &hdr, &park_blob, &park_ok]() {
            NcSpillHashReader rp{fp};
            std::vector<uint8_t> pb;
            park_ok = rp.read_vec(pb, 1024) && rp.bytes == hdr.parked_bytes && rp.hash == hdr.parked_hash && pb == park_blob;
            std::fclose(fp);
        });
        bg.join();
        return true;
    };

    if (!write_v4()) { err = "write_v4 failed"; return false; }
    bool lo = false, po = false;
    if (!verify_v4(lo, po) || !lo || !po) {
        std::filesystem::remove(tmp, ec);
        err = "clean NCSPIL04 roundtrip failed";
        return false;
    }

    // Corrupt 1 byte inside parked payload -> live section MUST still verify, parked MUST reject.
    {
        std::fstream fs(tmp, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekg(0, std::ios::end);
        const std::streamoff endp = fs.tellg();
        fs.seekg(endp - 2);
        char b = 0;
        fs.read(&b, 1);
        b ^= 0x5A;
        fs.seekp(endp - 2);
        fs.write(&b, 1);
    }
    if (!verify_v4(lo, po) || !lo || po) {
        std::filesystem::remove(tmp, ec);
        err = "parked corruption isolation failed (expected live=true, parked=false)";
        return false;
    }

    // Corrupt 1 byte inside live payload -> live section MUST reject.
    {
        std::fstream fs(tmp, std::ios::in | std::ios::out | std::ios::binary);
        fs.seekg((std::streamoff)sizeof(NcSpillHeaderV4) + 10);
        char b = 0;
        fs.read(&b, 1);
        b ^= 0x33;
        fs.seekp((std::streamoff)sizeof(NcSpillHeaderV4) + 10);
        fs.write(&b, 1);
    }
    if (!verify_v4(lo, po) || lo) {
        std::filesystem::remove(tmp, ec);
        err = "live corruption detection failed";
        return false;
    }

    std::filesystem::remove(tmp, ec);
    return true;
}

}  // namespace strata::nemochonk
