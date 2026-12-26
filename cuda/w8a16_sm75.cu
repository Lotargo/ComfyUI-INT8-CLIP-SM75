// SM75 CUDA kernels for ConvRot256 INT8 text encoders (W8A16 FP16 Tensor Core path).
// - w8a16_rotate_h256_fp16: Regular Hadamard H4^4 (256-point) on FP16 activations.
// - w8a16_wmma_gemm: Fused SM75 FP16 Tensor Core WMMA GEMM with in-register INT8->FP16
//   dequantization (zero FP16 weight materialization in VRAM) for small/medium M.
// - w8a16_dequant_int8_fp16: Streaming int4->FP16 per-channel dequant (no Hadamard)
//   for large M paired with cuBLAS FP16 Tensor Core GEMM.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

#ifdef _WIN32
#define CLIP_SM75_EXPORT __declspec(dllexport)
#else
#define CLIP_SM75_EXPORT __attribute__((visibility("default")))
#endif

struct alignas(16) Half8 {
    __half2 v[4];
};

__device__ __forceinline__ float radix4(float x, float a, float b, float c) {
    return ((x + a) + b) - c;
}

__global__ void rotate_h256_fp16_kernel(
    const Half8* __restrict__ input,
    Half8* __restrict__ output,
    int M, int K_vec
) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= K_vec) return;
    const int64_t idx = int64_t(row) * K_vec + col;
    Half8 x = input[idx];
    float v[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(x.v[j]);
        v[2 * j] = f.x;
        v[2 * j + 1] = f.y;
    }
    // Stage 1: bits (0, 1) -> in-register Regular H4
    {
        float x0 = v[0], x1 = v[1], x2 = v[2], x3 = v[3];
        v[0] = radix4(x0, x1, x2, x3);
        v[1] = radix4(x1, x0, x3, x2);
        v[2] = radix4(x2, x3, x0, x1);
        v[3] = radix4(x3, x2, x1, x0);
        float x4 = v[4], x5 = v[5], x6 = v[6], x7 = v[7];
        v[4] = radix4(x4, x5, x6, x7);
        v[5] = radix4(x5, x4, x7, x6);
        v[6] = radix4(x6, x7, x4, x5);
        v[7] = radix4(x7, x6, x5, x4);
    }
    // Stage 2: bits (2, 3) -> local bit2 + lane bit0
    {
        float s[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float xi = v[i], a = v[i ^ 4];
            s[i] = radix4(
                xi, a,
                __shfl_xor_sync(0xffffffff, xi, 1),
                __shfl_xor_sync(0xffffffff, a, 1)
            );
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = s[i];
    }
    // Stage 3: bits (4, 5)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float xi = v[i];
        v[i] = radix4(
            xi,
            __shfl_xor_sync(0xffffffff, xi, 2),
            __shfl_xor_sync(0xffffffff, xi, 4),
            __shfl_xor_sync(0xffffffff, xi, 6)
        );
    }
    // Stage 4: bits (6, 7)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float xi = v[i];
        v[i] = radix4(
            xi,
            __shfl_xor_sync(0xffffffff, xi, 8),
            __shfl_xor_sync(0xffffffff, xi, 16),
            __shfl_xor_sync(0xffffffff, xi, 24)
        );
    }
    Half8 y;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        y.v[j] = __halves2half2(
            __float2half_rn(v[2 * j] * 0.0625f),
            __float2half_rn(v[2 * j + 1] * 0.0625f)
        );
    }
    output[idx] = y;
}

// Fast bit-exact int8x4 -> two __half2 conversion via FP16 exponent bias 2^10 (0x6400).
// Signed v in [-128, 127] -> unsigned u = v + 128 in [0, 255].
// IEEE FP16(0x6400 | u) = 1024.0 + u = 1152.0 + v; subtracting 1152.0 gives exact half(v).
__device__ __forceinline__ void i8x4_to_half2x2(uint32_t packed, __half2& h01, __half2& h23) {
    uint32_t u = packed ^ 0x80808080u;
    uint32_t lo = ((u & 0x000000ffu) | ((u & 0x0000ff00u) << 8)) | 0x64006400u;
    uint32_t hi = (((u >> 16) & 0x000000ffu) | ((u >> 8) & 0x00ff0000u)) | 0x64006400u;
    const __half2 sub = __float2half2_rn(-1152.0f);
    h01 = __hadd2(*reinterpret_cast<const __half2*>(&lo), sub);
    h23 = __hadd2(*reinterpret_cast<const __half2*>(&hi), sub);
}

template <int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__(128, 3)
w8a16_wmma_gemm_kernel(
    const __half* __restrict__ A,
    const int8_t* __restrict__ B,
    const float* __restrict__ w_scale,
    const __half* __restrict__ bias,
    __half* __restrict__ C,
    int M, int N, int K
) {
    constexpr int BK = 32;
    constexpr int SA_STRIDE = BK + 8;
    constexpr int SB_STRIDE = BK + 8;

    __shared__ __half sA[BM * SA_STRIDE];
    __shared__ __half sB[BN * SB_STRIDE];
    __shared__ float sC[BM * BN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int warp_m = warp / (BN / WN);
    const int warp_n = warp % (BN / WN);

    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;

    constexpr int TM = WM / 16;
    constexpr int TN = WN / 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            wmma::fill_fragment(acc[i][j], 0.0f);

    const int b_row = tid >> 1;
    const int b_col16 = (tid & 1) * 16;

    for (int k = 0; k < K; k += BK) {
        #pragma unroll
        for (int idx = tid; idx < BM * (BK / 8); idx += 128) {
            int r = idx >> 2;
            int c = (idx & 3) * 8;
            int gr = bm + r;
            Half8 val;
            if (gr < M) {
                val = *reinterpret_cast<const Half8*>(A + int64_t(gr) * K + k + c);
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) val.v[q] = __float2half2_rn(0.0f);
            }
            *reinterpret_cast<Half8*>(sA + r * SA_STRIDE + c) = val;
        }

        if (b_row < BN) {
            int gn = bn + b_row;
            int4 qv = (gn < N)
                ? *reinterpret_cast<const int4*>(B + int64_t(gn) * K + k + b_col16)
                : make_int4(0, 0, 0, 0);
            Half8 h0, h1;
            i8x4_to_half2x2(uint32_t(qv.x), h0.v[0], h0.v[1]);
            i8x4_to_half2x2(uint32_t(qv.y), h0.v[2], h0.v[3]);
            i8x4_to_half2x2(uint32_t(qv.z), h1.v[0], h1.v[1]);
            i8x4_to_half2x2(uint32_t(qv.w), h1.v[2], h1.v[3]);
            *reinterpret_cast<Half8*>(sB + b_row * SB_STRIDE + b_col16) = h0;
            *reinterpret_cast<Half8*>(sB + b_row * SB_STRIDE + b_col16 + 8) = h1;
        }

        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[TM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                wmma::load_matrix_sync(fa[i], sA + (warp_m * WM + i * 16) * SA_STRIDE + ks, SA_STRIDE);
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                wmma::load_matrix_sync(fb[j], sB + (warp_n * WN + j * 16) * SB_STRIDE + ks, SB_STRIDE);
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            wmma::store_matrix_sync(
                sC + (warp_m * WM + i * 16) * BN + (warp_n * WN + j * 16),
                acc[i][j], BN, wmma::mem_row_major
            );
    __syncthreads();

    for (int idx = tid; idx < BM * BN; idx += 128) {
        int r = idx / BN;
        int c = idx % BN;
        int gr = bm + r;
        int gn = bn + c;
        if (gr < M && gn < N) {
            float val = sC[idx] * w_scale[gn];
            if (bias != nullptr) val += __half2float(bias[gn]);
            C[int64_t(gr) * N + gn] = __float2half_rn(val);
        }
    }
}

__global__ void dequant_int8_to_fp16_rowscale_kernel(
    const int4* __restrict__ qweight,
    const float* __restrict__ scale,
    Half8* __restrict__ out,
    int N, int K16
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= N || col >= K16) return;
    const float sc = scale[row];
    const int4 packed = qweight[int64_t(row) * K16 + col];
    const uint32_t words[4] = {
        uint32_t(packed.x), uint32_t(packed.y), uint32_t(packed.z), uint32_t(packed.w)
    };
    Half8 h0, h1;
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        int8_t b0 = int8_t(words[w] & 0xffu);
        int8_t b1 = int8_t((words[w] >> 8) & 0xffu);
        int8_t b2 = int8_t((words[w] >> 16) & 0xffu);
        int8_t b3 = int8_t((words[w] >> 24) & 0xffu);
        h0.v[2 * w] = __halves2half2(__float2half_rn(float(b0) * sc), __float2half_rn(float(b1) * sc));
        h0.v[2 * w + 1] = __halves2half2(__float2half_rn(float(b2) * sc), __float2half_rn(float(b3) * sc));
    }
    #pragma unroll
    for (int w = 0; w < 2; ++w) {
        int8_t b0 = int8_t(words[w + 2] & 0xffu);
        int8_t b1 = int8_t((words[w + 2] >> 8) & 0xffu);
        int8_t b2 = int8_t((words[w + 2] >> 16) & 0xffu);
        int8_t b3 = int8_t((words[w + 2] >> 24) & 0xffu);
        h1.v[2 * w] = __halves2half2(__float2half_rn(float(b0) * sc), __float2half_rn(float(b1) * sc));
        h1.v[2 * w + 1] = __halves2half2(__float2half_rn(float(b2) * sc), __float2half_rn(float(b3) * sc));
    }
    const int64_t out_idx = (int64_t(row) * K16 + col) * 2;
    out[out_idx] = h0;
    out[out_idx + 1] = h1;
}

extern "C" {

CLIP_SM75_EXPORT int w8a16_rotate_h256_fp16(const void* x, void* out, int M, int K, void* stream) {
    if (M <= 0 || K <= 0 || (K & 255) != 0) return int(cudaErrorInvalidValue);
    int K_vec = K >> 3;
    dim3 block(256);
    dim3 grid((K_vec + 255) / 256, M);
    rotate_h256_fp16_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Half8*>(x), static_cast<Half8*>(out), M, K_vec);
    return int(cudaPeekAtLastError());
}

CLIP_SM75_EXPORT int w8a16_wmma_gemm(
    const void* A, const void* B, const void* w_scale, const void* bias, void* C,
    int M, int N, int K, void* stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0) return int(cudaErrorInvalidValue);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (M <= 48) {
        dim3 grid((N + 63) / 64, (M + 31) / 32);
        w8a16_wmma_gemm_kernel<32, 64, 32, 16><<<grid, 128, 0, s>>>(
            static_cast<const __half*>(A), static_cast<const int8_t*>(B),
            static_cast<const float*>(w_scale), static_cast<const __half*>(bias),
            static_cast<__half*>(C), M, N, K);
    } else {
        dim3 grid((N + 63) / 64, (M + 63) / 64);
        w8a16_wmma_gemm_kernel<64, 64, 32, 32><<<grid, 128, 0, s>>>(
            static_cast<const __half*>(A), static_cast<const int8_t*>(B),
            static_cast<const float*>(w_scale), static_cast<const __half*>(bias),
            static_cast<__half*>(C), M, N, K);
    }
    return int(cudaPeekAtLastError());
}

CLIP_SM75_EXPORT int w8a16_dequant_int8_fp16(const void* qw, const void* sc, void* out, int N, int K, void* stream) {
    if (N <= 0 || K <= 0 || (K & 15) != 0) return int(cudaErrorInvalidValue);
    int K16 = K >> 4;
    dim3 block(128);
    dim3 grid((K16 + 127) / 128, N);
    dequant_int8_to_fp16_rowscale_kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int4*>(qw), static_cast<const float*>(sc),
        static_cast<Half8*>(out), N, K16);
    return int(cudaPeekAtLastError());
}

}
