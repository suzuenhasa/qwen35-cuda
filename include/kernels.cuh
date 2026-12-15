#pragma once
#include "ggml_quants.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

struct DeviceTensor {
    void*    ptr    = nullptr;
    GGMLType type   = GGML_TYPE_F32;
    int64_t  ne0    = 0; // K (inner dim)
    int64_t  ne1    = 0; // N (outer dim / rows)
    int64_t  ne2    = 1;
    size_t   nbytes = 0;
};

namespace q35 {

// 1. Activation Quantization (FP32 -> Q8_1 for Turing __dp4a)
void quantize_f32_to_q8_1(const float* x, block_q8_1* y, int M, int K, cudaStream_t stream);

// 2. Unified Quantized & FP MatMul: Y[M, N] = X[M, K] @ W[N, K]^T
//    TILE_M = 1..7, 8 (solo/draft/verify — Turing __dp4a, unpack weight ONCE!)
void linear_forward(const DeviceTensor& W, const float* x_f32, const block_q8_1* x_q8,
                    float* y, int M, cudaStream_t stream);

// 2b. Turing FP16 Tensor-Core (HMMA via cuBLAS) Prefill MatMul for large M (M >= 16):
//     Vectorized dequantize weight tiles -> FP16 + cublasGemmEx (FP16 in, FP32 acc/out).
void linear_forward_tc(const DeviceTensor& W, const float* x_f32,
                       float* y, int M, cudaStream_t stream);

void linear_forward_auto(const DeviceTensor& W, const float* x_f32, block_q8_1* scratch_q8,
                         float* y, int M, cudaStream_t stream);

// 3. GPU-side quantized embedding lookup (for tied 0.8B draft — zero host sync inside CUDA Graph!)
void embed_lookup_gpu(const DeviceTensor& tok_embd, const int32_t* d_tok_ids,
                      float* out, int M, cudaStream_t stream);

// 4. Fused Norms & Activations (cuts kernel launches & GDDR6 traffic in half!)
void rmsnorm_f32(const float* x, const float* gamma, float* out,
                 int M, int D, float eps, cudaStream_t stream);

// Fused RMSNorm(x, gamma) -> out_f32 (optional) AND out_q8 (inline Q8_1 quantization!)
void rmsnorm_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                int M, int D, float eps, cudaStream_t stream);

// Fused x += residual; h = RMSNorm(x, gamma) -> out_f32 (optional) AND out_q8!
void add_rmsnorm_q8(float* x, const float* residual, const float* gamma,
                    float* out_f32, block_q8_1* out_q8,
                    int M, int D, float eps, cudaStream_t stream);

void add_inplace(float* x, const float* delta, int n, cudaStream_t stream);

// Fused silu(gate) * up -> inline Q8_1 quantization (zero intermediate FP32 store/load!)
void silu_mul_q8(const float* gate, const float* up, block_q8_1* out_q8,
                 int M, int ff, cudaStream_t stream);

// FP32 silu(gate) * up -> out_f32 (supports in-place out_f32 == gate for Tensor-Core prefill!)
void silu_mul_f32(const float* gate, const float* up, float* out_f32,
                  int M, int ff, cudaStream_t stream);

// 5. Gated DeltaNet Ops (75% of Qwen3.5 layers! Uses SiLU(z) gated RMSNorm!)
void gdn_conv1d_silu(const float* qkv_in, int stride_in, const float* conv_w,
                     float* conv_state, float* conv_out,
                     int M, int conv_dim, int K, cudaStream_t stream);

// Supports BOTH fused beta_alpha [M, 2*H_v] (alpha_in == nullptr) AND separate beta [M, H_v] + alpha [M, H_v]!
void gdn_prep_qk_bg(const float* conv_out, int conv_dim,
                    const float* beta_in, const float* alpha_in,
                    const float* ssm_dt, const float* ssm_a,
                    float* q_norm, float* k_norm, float* beta_out, float* gate_out,
                    int M, int n_k_heads, int n_v_heads, int head_dim, float eps,
                    cudaStream_t stream);

// Register-tiled Gated DeltaNet state update & output (S = 128, arbitrary H_k & H_v)
// state layout: [H_v, 128, 128] transposed M[h][col][i] = S[h][i][col]
void gdn_recurrent_step(const float* q_norm, const float* k_norm,
                        const float* conv_out, int conv_dim, int v_offset,
                        const float* gate_log, const float* beta,
                        float* state, float* attn_out,
                        int M, int n_k_heads, int n_v_heads, int head_dim,
                        cudaStream_t stream);

// Qwen3.5 Gated RMSNorm: RMSNorm(attn_out, ssm_norm) * SiLU(z) -> inline Q8_1 for ssm_out!
void gdn_norm_silu_gate_q8(const float* attn_out, const float* ssm_norm,
                           const float* z, int stride_z, int z_offset,
                           float* out_f32, block_q8_1* out_q8,
                           int M, int n_v_heads, int head_dim, float eps,
                           cudaStream_t stream);

// 6. Full Gated Attention Ops (25% of Qwen3.5 layers! Device-pointer d_pos for CUDA Graphs!)
void attn_q_split_norm_rope(const float* q_full, const float* q_norm_w,
                            float* q_out, float* gate_out,
                            int M, const int32_t* d_pos, int n_heads, int head_dim,
                            int rope_dims, float freq_base, float eps, cudaStream_t stream);

void attn_kv_norm_rope_store_i8(const float* k_in, const float* v_in, const float* k_norm_w,
                                int8_t* k_cache_i8, half* k_scale,
                                int8_t* v_cache_i8, half* v_scale,
                                int M, const int32_t* d_pos, int n_kv_heads, int head_dim,
                                int rope_dims, float freq_base, float eps, cudaStream_t stream);

// 4-Warp (4:1 GQA) Shared-KV INT8 + Turing __dp4a FlashDecoding + fused sigmoid gate + inline Q8_1!
void attn_gqa_gated_i8_q8(const float* q, const int8_t* k_cache_i8, const half* k_scale,
                          const int8_t* v_cache_i8, const half* v_scale,
                          const float* gate, float* out_f32, block_q8_1* out_q8,
                          int M, const int32_t* d_pos, int n_heads, int n_kv_heads,
                          int head_dim, cudaStream_t stream);

// 7. Argmax + GPU position increment (for zero-sync multi-step CUDA Graph drafting!)
void argmax_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream);
void increment_pos_gpu(int32_t* d_pos, int delta, cudaStream_t stream);

} // namespace q35
