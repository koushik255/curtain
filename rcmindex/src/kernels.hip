#include "kernels.hpp"

namespace rcm {
namespace {

// In constant memory: CUDA can't index a host constexpr array from a kernel.
__constant__ float kMean[3] = {0.485f, 0.456f, 0.406f};
__constant__ float kStd[3] = {0.229f, 0.224f, 0.225f};

// Source span and weight of output pixel `o` along one axis (PyTorch's
// antialiased bilinear: a triangle filter widened by the downscale factor).
struct Taps {
    int first;
    int count;
    float center;
    float inv_scale;
};

__device__ Taps taps_for(int o, int in_size, int out_size) {
    const float scale = float(in_size) / float(out_size);
    const float support = scale >= 1.0f ? scale : 1.0f;
    const float center = scale * (o + 0.5f);
    const int first = max(int(center - support + 0.5f), 0);
    const int last = min(int(center + support + 0.5f), in_size);
    return {first, last - first, center, scale >= 1.0f ? 1.0f / scale : 1.0f};
}

__device__ float tap_weight(const Taps& t, int j) {
    const float x = (j + t.first - t.center + 0.5f) * t.inv_scale;
    return fmaxf(0.0f, 1.0f - fabsf(x));
}

__device__ inline float warp_sum(float v) {
#if defined(RCM_CUDA)
    for (int off = warpSize / 2; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
#else
    for (int off = warpSize / 2; off > 0; off >>= 1)
        v += __shfl_down(v, off);
#endif
    return v;
}

// Pass 1: uint8 planes -> horizontally resized floats [frame, c, y, size].
__global__ void horizontal(const FrameView* __restrict__ frames, int max_height, int size,
                           float* __restrict__ scratch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    const int fc = blockIdx.z;  // frame * 3 + channel
    const FrameView& f = frames[fc / 3];
    const int c = fc % 3;
    if (x >= size || y >= int(f.height)) return;
    const Taps t = taps_for(x, int(f.width), size);
    const std::uint32_t step = f.step;
    const std::uint8_t* __restrict__ row =
        f.plane[c] + std::size_t(y) * f.pitch[c] + std::size_t(t.first) * step;
    float sum = 0.0f, total = 0.0f;
    for (int j = 0; j < t.count; ++j) {
        const float w = tap_weight(t, j);
        sum = fmaf(w, float(row[std::size_t(j) * step]), sum);
        total += w;
    }
    scratch[(std::size_t(fc) * max_height + y) * size + x] = sum / total;
}

// Pass 2: vertical resize + ImageNet normalization -> fp16 [frame, c, size, size].
__global__ void vertical(const FrameView* __restrict__ frames, int max_height, int size,
                         const float* __restrict__ scratch, __half* __restrict__ out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;
    const int fc = blockIdx.z;
    if (x >= size) return;
    const int c = fc % 3;
    const Taps t = taps_for(y, int(frames[fc / 3].height), size);
    const float* __restrict__ column = scratch + (std::size_t(fc) * max_height + t.first) * size + x;
    float sum = 0.0f, total = 0.0f;
    for (int j = 0; j < t.count; ++j) {
        const float w = tap_weight(t, j);
        sum = fmaf(w, column[std::size_t(j) * size], sum);
        total += w;
    }
    const float value = (sum / total / 255.0f - kMean[c]) / kStd[c];
    out[(std::size_t(fc) * size + y) * size + x] = __float2half(value);
}

// One block per (window, frame).
// Phase 1: one warp per channel so lanes read contiguous pixels within each
//   window instead of striding across channel planes (1,152 B/thread).
// Phase 2: weight is [channels, dim] so threads reading d=0..dim-1 coalesce.
// Phase 3: parallel warp-shuffle L2 norm (warpSize-agnostic for CUDA & HIP).
__global__ void pool_project_kernel(const __half* __restrict__ features, int channels, int side,
                                    int window, int stride, int steps,
                                    const float* __restrict__ weight,
                                    const float* __restrict__ bias, int dim,
                                    __half* __restrict__ out) {
    extern __shared__ float shared[];
    float* pooled = shared;                // [channels]
    float* projected = shared + channels;  // [dim]
    const int view = blockIdx.x;
    const int frame = blockIdx.y;
    const int top = (view / steps) * stride;
    const int left = (view % steps) * stride;
    const int area = window * window;
    const float inv_area = 1.0f / float(area);
    const int warp_id = threadIdx.x / warpSize;
    const int lane = threadIdx.x % warpSize;
    const int num_warps = blockDim.x / warpSize;
    const std::size_t plane = std::size_t(side) * side;
    const __half* __restrict__ fbase = features + std::size_t(frame) * channels * plane;

    for (int c = warp_id; c < channels; c += num_warps) {
        const __half* __restrict__ map = fbase + std::size_t(c) * plane;
        float sum = 0.0f;
        for (int idx = lane; idx < area; idx += warpSize) {
            const int dy = idx / window;
            const int dx = idx % window;
            sum += __half2float(map[(top + dy) * side + (left + dx)]);
        }
        sum = warp_sum(sum);
        if (lane == 0) pooled[c] = sum * inv_area;
    }
    __syncthreads();

    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float acc = bias[d];
        for (int c = 0; c < channels; ++c)
            acc = fmaf(pooled[c], weight[std::size_t(c) * dim + d], acc);
        projected[d] = acc;
    }
    __syncthreads();

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x)
        sq = fmaf(projected[d], projected[d], sq);
    sq = warp_sum(sq);
    if (lane == 0) pooled[warp_id] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float norm = 0.0f;
        for (int w = 0; w < num_warps; ++w) norm += pooled[w];
        pooled[0] = rsqrtf(fmaxf(norm, 1e-24f));
    }
    __syncthreads();

    const float inv = pooled[0];
    __half* __restrict__ row = out + (std::size_t(frame) * steps * steps + view) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) row[d] = __float2half(projected[d] * inv);
}

}  // namespace

void resize_normalize(const FrameView* frames, int count, int max_height, int size, float* scratch,
                      __half* out, hipStream_t stream) {
    constexpr int threads = 256;
    const dim3 h_grid((size + threads - 1) / threads, max_height, count * 3);
    horizontal<<<h_grid, threads, 0, stream>>>(frames, max_height, size, scratch);
    const dim3 v_grid((size + threads - 1) / threads, size, count * 3);
    vertical<<<v_grid, threads, 0, stream>>>(frames, max_height, size, scratch, out);
}

void pool_project(const __half* features, int count, int channels, int side, int window,
                  int stride, int steps, const float* weight, const float* bias, int dim,
                  __half* out, hipStream_t stream) {
    const dim3 grid(steps * steps, count);
    const std::size_t shared = sizeof(float) * (channels + dim);
    pool_project_kernel<<<grid, 256, shared, stream>>>(features, channels, side, window, stride,
                                                       steps, weight, bias, dim, out);
}

}  // namespace rcm
