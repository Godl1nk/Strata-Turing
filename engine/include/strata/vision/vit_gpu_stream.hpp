#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace strata::vision {

/// Opt-in (STRATA_VISION_GPU_STREAM=1): layer-streamed CUDA vision tower embedded in `strata`.
/// Keeps the mmproj weights in host RAM (converted once to F16 K_HF like VitGpu) and streams
/// layers double-buffered over PCIe into caller-provided idle GPU scratch buffers (0 permanent VRAM
/// for weights or activations, 0 expert slots lost).
class VitGpuStream {
public:
    VitGpuStream();
    ~VitGpuStream();
    VitGpuStream(const VitGpuStream&) = delete;
    VitGpuStream& operator=(const VitGpuStream&) = delete;

    bool loaded() const;
    bool load(const std::string& mmproj_path, std::string& err);

    /// Encode an image file into a Strata .sve embeddings file using caller-owned idle GPU scratch
    /// (`buf0`, `buf1`) on `device`. Restores the caller's active CUDA device before returning.
    bool encode_file(const std::string& img_path, const std::string& out_sve_path,
                     int min_tokens, int max_tokens,
                     int device, void* buf0, size_t bytes0, void* buf1, size_t bytes1,
                     int& n_out, int& nx_out, int& ny_out, double& ms_out, std::string& err);

    /// Encode a batch of image files, sharing PCIe ViT layer weight streaming across same-resolution
    /// frames while keeping attention strictly per-frame (zero cross-frame mixing).
    bool encode_batch(const std::vector<std::string>& img_paths, const std::vector<std::string>& out_sve_paths,
                      int min_tokens, int max_tokens,
                      int device, void* buf0, size_t bytes0, void* buf1, size_t bytes1,
                      std::vector<int>& n_outs, double& ms_out, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::vision
