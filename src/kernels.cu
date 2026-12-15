#include "kernels.cuh"
#include <cublas_v2.h>
#include <cmath>
#include <cfloat>
#include <type_traits>

namespace {

__constant__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
    return v;
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    return __dp4a(a, b, c);
}

__device__ __forceinline__ float half_u16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    return __int_as_float(((int)b) << 16);
}

__device__ __forceinline__ uint16_t load_u16_u(const void* p) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    return (uint16_t)b[0] | ((uint16_t)b[1] << 8);
}

__device__ __forceinline__ int load_i32_u(const void* p) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
    return (int)b[0] | ((int)b[1] << 8) | ((int)b[2] << 16) | ((int)b[3] << 24);
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// Inline warp-level Q8_1 quantizer: 32 lanes each hold 1 float `v` for block `blk`
__device__ __forceinline__ void warp_store_q8_1(float v, block_q8_1* dst, int lane) {
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xffffffff, amax, 0);
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    float sum_q = warp_reduce_sum((float)q);
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->d = d;
        dst->s = d * sum_q;
    }
}

// =========================================================================
// 1. Standalone Q8_1 Quantization
// =========================================================================
__global__ void quantize_f32_to_q8_1_kernel(const float* __restrict__ x,
                                            block_q8_1* __restrict__ y,
                                            int M, int K) {
    int nb = K >> 5;
    int blk = blockIdx.x * blockDim.y + threadIdx.y;
    int m   = blockIdx.y;
    if (m >= M || blk >= nb) return;
    int lane = threadIdx.x;
    float v = x[(size_t)m * K + blk * 32 + lane];
    warp_store_q8_1(v, &y[(size_t)m * nb + blk], lane);
}

// =========================================================================
// 2. Cooperative 32-Lane Superblock Turing __dp4a Helpers (Unpack-Once!)
// =========================================================================
template <int TILE_M>
__device__ __forceinline__ void coop_q8_0_step_multi(const block_q8_0* w_row,
                                                     const block_q8_1* x_base,
                                                     int m_base, int n_toks,
                                                     int nb_x, int b4, int lane, float* acc) {
    int bi = b4 + (lane >> 3);
    int j  = lane & 7;
    const block_q8_0& w = w_row[bi];
    int wi = load_i32_u(w.qs + j * 4);
    float wd = half_u16_to_f32(load_u16_u(&w.d));
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& x = x_base[(size_t)(m_base + t) * nb_x + bi];
            int xi = *reinterpret_cast<const int*>(x.qs + j * 4);
            acc[t] += wd * x.d * (float)dp4a(wi, xi, 0);
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_iq4_xs_block_multi(const block_iq4_xs& w,
                                                        const block_q8_1* x_base,
                                                        int m_base, int n_toks,
                                                        int nb_x, int b, int lane, float* acc) {
    int ib    = lane >> 2;
    int chunk = lane & 3;
    float d = half_u16_to_f32(w.d);
    int ls = ((w.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((w.scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * (float)(ls - 32);

    const uint8_t* q = w.qs + ib * 16 + chunk * 4;
    uint8_t b0 = q[0], b1 = q[1], b2 = q[2], b3 = q[3];
    int w_lo = (int)(uint8_t)c_kvalues_iq4nl[b0 & 0xF]
             | ((int)(uint8_t)c_kvalues_iq4nl[b1 & 0xF] << 8)
             | ((int)(uint8_t)c_kvalues_iq4nl[b2 & 0xF] << 16)
             | ((int)(uint8_t)c_kvalues_iq4nl[b3 & 0xF] << 24);
    int w_hi = (int)(uint8_t)c_kvalues_iq4nl[b0 >> 4]
             | ((int)(uint8_t)c_kvalues_iq4nl[b1 >> 4] << 8)
             | ((int)(uint8_t)c_kvalues_iq4nl[b2 >> 4] << 16)
             | ((int)(uint8_t)c_kvalues_iq4nl[b3 >> 4] << 24);

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)(m_base + t) * nb_x + b * 8 + ib];
            int x_lo = *reinterpret_cast<const int*>(xb.qs + chunk * 4);
            int x_hi = *reinterpret_cast<const int*>(xb.qs + 16 + chunk * 4);
            int ia = dp4a(w_lo, x_lo, 0);
            ia = dp4a(w_hi, x_hi, ia);
            acc[t] += dl * xb.d * (float)ia;
        }
    }
}

// Bank-Conflict-Free (BCF) lane-indexed SoA shared memory for 4 superblocks across TILE_M tokens.
// Every lane l = 0..31 accesses s.q0[t][l], s.q1[t][l], s.ds0[t][l], s.ds1[t][l] with unit stride ->
// 100% coalesced LDS.128 / LDS.64 with ZERO shared-memory bank conflicts!
template <int TILE_M>
struct SmemBCF {
    int4   q0[TILE_M][32];
    int4   q1[TILE_M][32];
    float2 ds0[TILE_M][32];
    float2 ds1[TILE_M][32];
};

// Loader for Q4_K / Q5_K: lane l = (bo=l>>3, pair=(l>>1)&3, h16=l&1) -> ib0=pair*2, ib1=pair*2+1
template <int TILE_M>
__device__ __forceinline__ void load_x4_bcf_k45(const block_q8_1* __restrict__ X,
                                                SmemBCF<TILE_M>& sm,
                                                int m_base, int n_toks, int nb_x,
                                                int b0, int nb_w, int tid, int nthreads) {
    int tot = n_toks << 5; // n_toks * 32 <= 256 == nthreads
    for (int idx = tid; idx < tot; idx += nthreads) {
        int t   = idx >> 5;
        int l   = idx & 31;
        int bo  = l >> 3;
        int pr  = (l >> 1) & 3;
        int h16 = l & 1;
        if (b0 + bo < nb_w) {
            size_t base = (size_t)(m_base + t) * nb_x + (size_t)(b0 + bo) * 8 + pr * 2;
            const block_q8_1& xb0 = X[base];
            const block_q8_1& xb1 = X[base + 1];
            const int2* p0 = reinterpret_cast<const int2*>(xb0.qs + h16 * 16);
            const int2* p1 = reinterpret_cast<const int2*>(xb1.qs + h16 * 16);
            sm.q0[t][l]  = make_int4(p0[0].x, p0[0].y, p0[1].x, p0[1].y);
            sm.q1[t][l]  = make_int4(p1[0].x, p1[0].y, p1[1].x, p1[1].y);
            sm.ds0[t][l] = make_float2(xb0.d, xb0.s);
            sm.ds1[t][l] = make_float2(xb1.d, xb1.s);
        }
    }
}

// Loader for Q6_K: lane l = (bo=l>>3, hi=(l>>2)&1, p1=(l>>1)&1, h16=l&1) -> ib0=hi*4+p1, ib1=ib0+2
template <int TILE_M>
__device__ __forceinline__ void load_x4_bcf_k6(const block_q8_1* __restrict__ X,
                                               SmemBCF<TILE_M>& sm,
                                               int m_base, int n_toks, int nb_x,
                                               int b0, int nb_w, int tid, int nthreads) {
    int tot = n_toks << 5;
    for (int idx = tid; idx < tot; idx += nthreads) {
        int t   = idx >> 5;
        int l   = idx & 31;
        int bo  = l >> 3;
        int hi  = (l >> 2) & 1;
        int p1  = (l >> 1) & 1;
        int h16 = l & 1;
        int ib0 = hi * 4 + p1;
        int ib1 = ib0 + 2;
        if (b0 + bo < nb_w) {
            size_t base = (size_t)(m_base + t) * nb_x + (size_t)(b0 + bo) * 8;
            const block_q8_1& xb0 = X[base + ib0];
            const block_q8_1& xb1 = X[base + ib1];
            const int2* p0 = reinterpret_cast<const int2*>(xb0.qs + h16 * 16);
            const int2* p1p = reinterpret_cast<const int2*>(xb1.qs + h16 * 16);
            sm.q0[t][l]  = make_int4(p0[0].x, p0[0].y, p0[1].x, p0[1].y);
            sm.q1[t][l]  = make_int4(p1p[0].x, p1p[0].y, p1p[1].x, p1p[1].y);
            sm.ds0[t][l] = make_float2(xb0.d, 0.0f);
            sm.ds1[t][l] = make_float2(xb1.d, 0.0f);
        }
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_q4_K_smem(const block_q4_K* __restrict__ w_row, int nb_w,
                                                const block_q8_1* __restrict__ X,
                                                SmemBCF<TILE_M>& sm,
                                                int m_base, int n_toks, int nb_x,
                                                int lane, int tid, int nthreads, bool row_valid, float* acc) {
    int b_off  = lane >> 3;
    int sl     = lane & 7;
    int pair   = sl >> 1;
    int half16 = sl & 1;
    int ib0    = pair * 2;
    int ib1    = ib0 + 1;
    int boff   = half16 * 16;

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_k45<TILE_M>(X, sm, m_base, n_toks, nb_x, b0, nb_w, tid, nthreads);
        __syncthreads();

        int b = b0 + b_off;
        if (row_valid && b < nb_w) {
            const block_q4_K& w = w_row[b];
            float d    = half_u16_to_f32(w.d);
            float dmin = half_u16_to_f32(w.dmin);
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(ib0, w.scales, sc0, m0);
            get_scale_min_k4_dev(ib1, w.scales, sc1, m1);

            uint4 q16 = *reinterpret_cast<const uint4*>(w.qs + pair * 32 + boff);

            {
                float d0 = d * (float)sc0, dm0 = dmin * (float)m0;
                int w0 = (int)(q16.x & 0x0F0F0F0Fu);
                int w1 = (int)(q16.y & 0x0F0F0F0Fu);
                int w2 = (int)(q16.z & 0x0F0F0F0Fu);
                int w3 = (int)(q16.w & 0x0F0F0F0Fu);
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q0[t][lane];
                        float2 ds = sm.ds0[t][lane];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        float res = d0 * ds.x * (float)s;
                        if (half16 == 0) res -= dm0 * ds.y;
                        acc[t] += res;
                    }
                }
            }
            {
                float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
                int w0 = (int)((q16.x >> 4) & 0x0F0F0F0Fu);
                int w1 = (int)((q16.y >> 4) & 0x0F0F0F0Fu);
                int w2 = (int)((q16.z >> 4) & 0x0F0F0F0Fu);
                int w3 = (int)((q16.w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q1[t][lane];
                        float2 ds = sm.ds1[t][lane];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        float res = d1 * ds.x * (float)s;
                        if (half16 == 0) res -= dm1 * ds.y;
                        acc[t] += res;
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_q5_K_smem(const block_q5_K* __restrict__ w_row, int nb_w,
                                                const block_q8_1* __restrict__ X,
                                                SmemBCF<TILE_M>& sm,
                                                int m_base, int n_toks, int nb_x,
                                                int lane, int tid, int nthreads, bool row_valid, float* acc) {
    int b_off  = lane >> 3;
    int sl     = lane & 7;
    int pair   = sl >> 1;
    int half16 = sl & 1;
    int ib0    = pair * 2;
    int ib1    = ib0 + 1;
    int boff   = half16 * 16;

    uint32_t mask0 = 0x01010101u << ib0;
    uint32_t mask1 = 0x01010101u << ib1;
    auto extract_hi = [](uint32_t qh, uint32_t mask, int ib) -> uint32_t {
        return (ib <= 4) ? ((qh & mask) << (4 - ib)) : ((qh & mask) >> (ib - 4));
    };

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_k45<TILE_M>(X, sm, m_base, n_toks, nb_x, b0, nb_w, tid, nthreads);
        __syncthreads();

        int b = b0 + b_off;
        if (row_valid && b < nb_w) {
            const block_q5_K& w = w_row[b];
            float d    = half_u16_to_f32(w.d);
            float dmin = half_u16_to_f32(w.dmin);
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_dev(ib0, w.scales, sc0, m0);
            get_scale_min_k4_dev(ib1, w.scales, sc1, m1);

            uint4 ql = *reinterpret_cast<const uint4*>(w.qs + pair * 32 + boff);
            uint4 qh = *reinterpret_cast<const uint4*>(w.qh + boff);

            {
                float d0 = d * (float)sc0, dm0 = dmin * (float)m0;
                int w0 = (int)((ql.x & 0x0F0F0F0Fu) | extract_hi(qh.x, mask0, ib0));
                int w1 = (int)((ql.y & 0x0F0F0F0Fu) | extract_hi(qh.y, mask0, ib0));
                int w2 = (int)((ql.z & 0x0F0F0F0Fu) | extract_hi(qh.z, mask0, ib0));
                int w3 = (int)((ql.w & 0x0F0F0F0Fu) | extract_hi(qh.w, mask0, ib0));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q0[t][lane];
                        float2 ds = sm.ds0[t][lane];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        float res = d0 * ds.x * (float)s;
                        if (half16 == 0) res -= dm0 * ds.y;
                        acc[t] += res;
                    }
                }
            }
            {
                float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
                int w0 = (int)(((ql.x >> 4) & 0x0F0F0F0Fu) | extract_hi(qh.x, mask1, ib1));
                int w1 = (int)(((ql.y >> 4) & 0x0F0F0F0Fu) | extract_hi(qh.y, mask1, ib1));
                int w2 = (int)(((ql.z >> 4) & 0x0F0F0F0Fu) | extract_hi(qh.z, mask1, ib1));
                int w3 = (int)(((ql.w >> 4) & 0x0F0F0F0Fu) | extract_hi(qh.w, mask1, ib1));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q1[t][lane];
                        float2 ds = sm.ds1[t][lane];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        float res = d1 * ds.x * (float)s;
                        if (half16 == 0) res -= dm1 * ds.y;
                        acc[t] += res;
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_q6_K_smem(const block_q6_K* __restrict__ w_row, int nb_w,
                                                const block_q8_1* __restrict__ X,
                                                SmemBCF<TILE_M>& sm,
                                                int m_base, int n_toks, int nb_x,
                                                int lane, int tid, int nthreads, bool row_valid, float* acc) {
    int b_off  = lane >> 3;
    int sl     = lane & 7;
    int half_i = sl >> 2;
    int p1     = (sl >> 1) & 1;
    int half16 = sl & 1;
    int ib0    = half_i * 4 + p1;
    int ib1    = ib0 + 2;
    int boff   = half16 * 16;
    int sh0    = p1 * 2;
    int sh1    = (p1 + 2) * 2;

    auto sign6 = [](uint32_t q) -> int {
        uint32_t m = (~q) & 0x20202020u;
        return (int)((q & 0x1F1F1F1Fu) | (m | (m << 1) | (m << 2)));
    };

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_k6<TILE_M>(X, sm, m_base, n_toks, nb_x, b0, nb_w, tid, nthreads);
        __syncthreads();

        int b = b0 + b_off;
        if (row_valid && b < nb_w) {
            const block_q6_K& w = w_row[b];
            float d_blk = half_u16_to_f32(load_u16_u(&w.d));
            const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(w.ql + half_i * 64 + p1 * 32 + boff);
            const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(w.qh + half_i * 32 + boff);
            uint32_t ql[4], qh[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ql[i] = (uint32_t)ql16[2 * i] | ((uint32_t)ql16[2 * i + 1] << 16);
                qh[i] = (uint32_t)qh16[2 * i] | ((uint32_t)qh16[2 * i + 1] << 16);
            }

            {
                float d0 = d_blk * (float)w.scales[ib0 * 2 + half16];
                int w0 = sign6((ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> sh0) & 0x03030303u) << 4));
                int w1 = sign6((ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> sh0) & 0x03030303u) << 4));
                int w2 = sign6((ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> sh0) & 0x03030303u) << 4));
                int w3 = sign6((ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> sh0) & 0x03030303u) << 4));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q0[t][lane];
                        float xd = sm.ds0[t][lane].x;
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        acc[t] += d0 * xd * (float)s;
                    }
                }
            }
            {
                float d1 = d_blk * (float)w.scales[ib1 * 2 + half16];
                int w0 = sign6(((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> sh1) & 0x03030303u) << 4));
                int w1 = sign6(((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> sh1) & 0x03030303u) << 4));
                int w2 = sign6(((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> sh1) & 0x03030303u) << 4));
                int w3 = sign6(((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> sh1) & 0x03030303u) << 4));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q1[t][lane];
                        float xd = sm.ds1[t][lane].x;
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        acc[t] += d1 * xd * (float)s;
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <GGMLType WTYPE, int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(256, 2) matmul_q8_kernel(const uint8_t* __restrict__ W,
                                                           const block_q8_1* __restrict__ X,
                                                           float* __restrict__ Y,
                                                           int M, int N, int K) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    bool row_valid = (row < N);
    int m_base = blockIdx.y * TILE_M;
    int lane = threadIdx.x;
    int tid  = threadIdx.y * 32 + lane;
    int nthreads = blockDim.y * 32;
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x = K >> 5;

    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if constexpr (WTYPE == GGML_TYPE_Q4_K) {
        __shared__ SmemBCF<TILE_M> sm;
        int nb_w = K >> 8;
        const block_q4_K* w_row = reinterpret_cast<const block_q4_K*>(W) + (size_t)row * nb_w;
        coop4_q4_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, sm, m_base, n_toks, nb_x, lane, tid, nthreads, row_valid, acc);
    } else if constexpr (WTYPE == GGML_TYPE_Q5_K) {
        __shared__ SmemBCF<TILE_M> sm;
        int nb_w = K >> 8;
        const block_q5_K* w_row = reinterpret_cast<const block_q5_K*>(W) + (size_t)row * nb_w;
        coop4_q5_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, sm, m_base, n_toks, nb_x, lane, tid, nthreads, row_valid, acc);
    } else if constexpr (WTYPE == GGML_TYPE_Q6_K) {
        __shared__ SmemBCF<TILE_M> sm;
        int nb_w = K >> 8;
        const block_q6_K* w_row = reinterpret_cast<const block_q6_K*>(W) + (size_t)row * nb_w;
        coop4_q6_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, sm, m_base, n_toks, nb_x, lane, tid, nthreads, row_valid, acc);
    } else if constexpr (WTYPE == GGML_TYPE_Q8_0) {
        if (!row_valid) return;
        const block_q8_0* w_row = reinterpret_cast<const block_q8_0*>(W) + (size_t)row * nb_x;
        int b = 0;
        for (; b + 4 <= nb_x; b += 4) {
            coop_q8_0_step_multi<TILE_M>(w_row, X, m_base, n_toks, nb_x, b, lane, acc);
        }
        if (b < nb_x && (lane >> 3) < (nb_x - b)) {
            coop_q8_0_step_multi<TILE_M>(w_row, X, m_base, n_toks, nb_x, b, lane, acc);
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ4_XS) {
        if (!row_valid) return;
        int nb_w = K >> 8;
        const block_iq4_xs* w_row = reinterpret_cast<const block_iq4_xs*>(W) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) {
            coop_iq4_xs_block_multi<TILE_M>(w_row[b], X, m_base, n_toks, nb_x, b, lane, acc);
        }
    }

    if (!row_valid) return;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float res = warp_reduce_sum(acc[t]);
            if (lane == 0) Y[(size_t)(m_base + t) * N + row] = res;
        }
    }
}

template <GGMLType WTYPE, int TILE_M>
__global__ void matmul_fp_kernel(const uint8_t* __restrict__ W,
                                 const float* __restrict__ X,
                                 float* __restrict__ Y,
                                 int M, int N, int K) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int m_base = blockIdx.y * TILE_M;
    int lane = threadIdx.x;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if constexpr (WTYPE == GGML_TYPE_F32) {
        const float* w_row = reinterpret_cast<const float*>(W) + (size_t)row * K;
        for (int k = lane; k < K; k += 32) {
            float wv = w_row[k];
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m_base + t;
                if (m < M) acc[t] += wv * X[(size_t)m * K + k];
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_F16) {
        const uint16_t* w_row = reinterpret_cast<const uint16_t*>(W) + (size_t)row * K;
        for (int k = lane; k < K; k += 32) {
            float wv = half_u16_to_f32(w_row[k]);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m_base + t;
                if (m < M) acc[t] += wv * X[(size_t)m * K + k];
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_BF16) {
        const uint16_t* w_row = reinterpret_cast<const uint16_t*>(W) + (size_t)row * K;
        for (int k = lane; k < K; k += 32) {
            float wv = bf16_u16_to_f32(w_row[k]);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m_base + t;
                if (m < M) acc[t] += wv * X[(size_t)m * K + k];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        int m = m_base + t;
        if (m < M) {
            float res = warp_reduce_sum(acc[t]);
            if (lane == 0) Y[(size_t)m * N + row] = res;
        }
    }
}

// =========================================================================
// 3. GPU-Side Quantized Embedding Lookup (for 0.8B tied draft — zero host sync!)
// =========================================================================
__global__ void embed_lookup_gpu_kernel(const uint8_t* __restrict__ W,
                                        GGMLType type,
                                        const int32_t* __restrict__ tok_ids,
                                        float* __restrict__ out,
                                        int M, int D, int vocab_size) {
    int m = blockIdx.y;
    if (m >= M) return;
    int tid = tok_ids[m];
    if (tid < 0) tid = 0;
    if (tid >= vocab_size) tid = vocab_size - 1;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;

    float val = 0.0f;
    if (type == GGML_TYPE_Q6_K) {
        int nb = D >> 8;
        int b = d >> 8;
        int off = d & 255;
        const block_q6_K& blk = reinterpret_cast<const block_q6_K*>(W)[(size_t)tid * nb + b];
        int half_i = off >> 7;
        int rem = off & 127;
        int sub = rem >> 5;
        int l = rem & 31;
        int sc_idx = half_i * 8 + sub * 2 + (l >> 4);
        const uint8_t* ql = blk.ql + half_i * 64 + ((sub & 1) ? 32 : 0);
        const uint8_t* qh = blk.qh + half_i * 32;
        int q = ((ql[l] >> ((sub >= 2) ? 4 : 0)) & 0xF) | (((qh[l] >> (sub * 2)) & 3) << 4);
        val = half_u16_to_f32(load_u16_u(&blk.d)) * (float)blk.scales[sc_idx] * (float)(q - 32);
    } else if (type == GGML_TYPE_Q4_K) {
        int nb = D >> 8;
        int b = d >> 8;
        int off = d & 255;
        const block_q4_K& blk = reinterpret_cast<const block_q4_K*>(W)[(size_t)tid * nb + b];
        int ib = off >> 5;
        int pair = ib >> 1;
        int is_hi = ib & 1;
        int l = off & 31;
        uint8_t sc, mn;
        get_scale_min_k4_dev(ib, blk.scales, sc, mn);
        uint8_t qbyte = blk.qs[pair * 32 + l];
        int q = is_hi ? (qbyte >> 4) : (qbyte & 0xF);
        val = half_u16_to_f32(blk.d) * (float)sc * (float)q - half_u16_to_f32(blk.dmin) * (float)mn;
    } else if (type == GGML_TYPE_Q5_K) {
        int nb = D >> 8;
        int b = d >> 8;
        int off = d & 255;
        const block_q5_K& blk = reinterpret_cast<const block_q5_K*>(W)[(size_t)tid * nb + b];
        int ib = off >> 5;
        int pair = ib >> 1;
        int is_hi = ib & 1;
        int l = off & 31;
        uint8_t sc, mn;
        get_scale_min_k4_dev(ib, blk.scales, sc, mn);
        uint8_t qbyte = blk.qs[pair * 32 + l];
        uint8_t u = (uint8_t)(1u << ib);
        int q = (is_hi ? (qbyte >> 4) : (qbyte & 0xF)) + ((blk.qh[l] & u) ? 16 : 0);
        val = half_u16_to_f32(blk.d) * (float)sc * (float)q - half_u16_to_f32(blk.dmin) * (float)mn;
    } else if (type == GGML_TYPE_Q8_0) {
        int nb = D >> 5;
        int b = d >> 5;
        int l = d & 31;
        const block_q8_0& blk = reinterpret_cast<const block_q8_0*>(W)[(size_t)tid * nb + b];
        val = half_u16_to_f32(load_u16_u(&blk.d)) * (float)blk.qs[l];
    } else if (type == GGML_TYPE_IQ4_XS) {
        int nb = D >> 8;
        int b = d >> 8;
        int off = d & 255;
        const block_iq4_xs& blk = reinterpret_cast<const block_iq4_xs*>(W)[(size_t)tid * nb + b];
        int ib = off >> 5;
        int l = off & 31;
        int ls = ((blk.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((blk.scales_h >> (2 * ib)) & 3) << 4);
        uint8_t qbyte = blk.qs[ib * 16 + (l & 15)];
        int q = (l < 16) ? (qbyte & 0xF) : (qbyte >> 4);
        val = half_u16_to_f32(blk.d) * (float)(ls - 32) * (float)c_kvalues_iq4nl[q];
    } else if (type == GGML_TYPE_F16) {
        val = half_u16_to_f32(reinterpret_cast<const uint16_t*>(W)[(size_t)tid * D + d]);
    } else if (type == GGML_TYPE_BF16) {
        val = bf16_u16_to_f32(reinterpret_cast<const uint16_t*>(W)[(size_t)tid * D + d]);
    } else {
        val = reinterpret_cast<const float*>(W)[(size_t)tid * D + d];
    }
    out[(size_t)m * D + d] = val;
}

// =========================================================================
// 4. Fused Norms & Activations (Inline Q8_1 Quantization!)
// =========================================================================
__global__ void rmsnorm_f32_kernel(const float* __restrict__ x,
                                   const float* __restrict__ gamma,
                                   float* __restrict__ out,
                                   int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* xr = x + (size_t)m * D;
    float*       yr = out + (size_t)m * D;
    float sum2 = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        sum2 += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) smem[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float scale = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * scale * gamma[i];
    }
}

// Fused optional residual-add + RMSNorm + inline warp-level Q8_1 quantization!
// Block = 256 threads (8 warps); each warp handles contiguous 32-element blocks so warp_store_q8_1 is exact!
__global__ void add_rmsnorm_q8_kernel(float* __restrict__ x,
                                      const float* __restrict__ residual, // nullptr if no residual add
                                      const float* __restrict__ gamma,
                                      float* __restrict__ out_f32,        // optional
                                      block_q8_1* __restrict__ out_q8,
                                      int M, int D, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nwarps = blockDim.x >> 5;
    int nb = D >> 5;

    float* xr = x + (size_t)m * D;
    const float* rr = residual ? (residual + (size_t)m * D) : nullptr;
    float* yr = out_f32 ? (out_f32 + (size_t)m * D) : nullptr;
    block_q8_1* qrow = out_q8 + (size_t)m * nb;

    float sum2 = 0.0f;
    for (int b = warp; b < nb; b += nwarps) {
        int i = b * 32 + lane;
        float v = xr[i];
        if (rr) {
            v += rr[i];
            xr[i] = v;
        }
        sum2 += v * v;
    }
    __shared__ float smem[32];
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) smem[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float scale = smem[0];

    for (int b = warp; b < nb; b += nwarps) {
        int i = b * 32 + lane;
        float h = xr[i] * scale * gamma[i];
        if (yr) yr[i] = h;
        if (out_q8) warp_store_q8_1(h, &qrow[b], lane);
    }
}

__global__ void add_inplace_kernel(float* __restrict__ x, const float* __restrict__ d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += d[i];
}

__global__ void silu_mul_q8_kernel(const float* __restrict__ gate,
                                   const float* __restrict__ up,
                                   block_q8_1* __restrict__ out_q8,
                                   int M, int ff) {
    int nb = ff >> 5;
    int blk = blockIdx.x * blockDim.y + threadIdx.y;
    int m   = blockIdx.y;
    if (m >= M || blk >= nb) return;
    int lane = threadIdx.x;
    size_t idx = (size_t)m * ff + blk * 32 + lane;
    float g = gate[idx];
    float v = (g / (1.0f + expf(-g))) * up[idx];
    warp_store_q8_1(v, &out_q8[(size_t)m * nb + blk], lane);
}

__global__ void silu_mul_f32_kernel(const float* __restrict__ gate,
                                    const float* __restrict__ up,
                                    float* __restrict__ out,
                                    int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// =========================================================================
// 4b. Vectorized Dequantize-to-FP16 Kernels for Turing Tensor-Core Prefill
// =========================================================================
__global__ void f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half(src[i]);
}

__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ src, half* __restrict__ dst, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2half(bf16_u16_to_f32(src[i]));
}

// 1 warp (32 lanes) per Q4_K superblock (256 weights) -> 100% coalesced 32-lane half stores!
__global__ void dequant_q4_K_to_f16_kernel(const block_q4_K* __restrict__ W, half* __restrict__ out,
                                           int n_rows, int nb_row) {
    int sb_idx = blockIdx.x * blockDim.y + threadIdx.y;
    int total_sb = n_rows * nb_row;
    if (sb_idx >= total_sb) return;
    int lane = threadIdx.x;
    const block_q4_K& w = W[sb_idx];
    float d    = half_u16_to_f32(w.d);
    float dmin = half_u16_to_f32(w.dmin);
    half* dst  = out + (size_t)sb_idx * 256;

    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_dev(pair * 2,     w.scales, sc0, m0);
        get_scale_min_k4_dev(pair * 2 + 1, w.scales, sc1, m1);
        float d0 = d * (float)sc0, dm0 = dmin * (float)m0;
        float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
        uint8_t q = w.qs[pair * 32 + lane];
        dst[pair * 64 + lane]      = __float2half(d0 * (float)(q & 0xF) - dm0);
        dst[pair * 64 + 32 + lane] = __float2half(d1 * (float)(q >> 4)  - dm1);
    }
}

__global__ void dequant_q5_K_to_f16_kernel(const block_q5_K* __restrict__ W, half* __restrict__ out,
                                           int n_rows, int nb_row) {
    int sb_idx = blockIdx.x * blockDim.y + threadIdx.y;
    int total_sb = n_rows * nb_row;
    if (sb_idx >= total_sb) return;
    int lane = threadIdx.x;
    const block_q5_K& w = W[sb_idx];
    float d    = half_u16_to_f32(w.d);
    float dmin = half_u16_to_f32(w.dmin);
    uint8_t qh = w.qh[lane];
    half* dst  = out + (size_t)sb_idx * 256;

    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        int ib0 = pair * 2, ib1 = ib0 + 1;
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4_dev(ib0, w.scales, sc0, m0);
        get_scale_min_k4_dev(ib1, w.scales, sc1, m1);
        float d0 = d * (float)sc0, dm0 = dmin * (float)m0;
        float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
        uint8_t q = w.qs[pair * 32 + lane];
        int v0 = (q & 0xF) + ((qh & (1u << ib0)) ? 16 : 0);
        int v1 = (q >> 4)  + ((qh & (1u << ib1)) ? 16 : 0);
        dst[pair * 64 + lane]      = __float2half(d0 * (float)v0 - dm0);
        dst[pair * 64 + 32 + lane] = __float2half(d1 * (float)v1 - dm1);
    }
}

__global__ void dequant_q6_K_to_f16_kernel(const block_q6_K* __restrict__ W, half* __restrict__ out,
                                           int n_rows, int nb_row) {
    int sb_idx = blockIdx.x * blockDim.y + threadIdx.y;
    int total_sb = n_rows * nb_row;
    if (sb_idx >= total_sb) return;
    int lane = threadIdx.x;
    int h16  = lane >> 4;
    const block_q6_K& w = W[sb_idx];
    float d = half_u16_to_f32(load_u16_u(&w.d));
    half* dst = out + (size_t)sb_idx * 256;

    #pragma unroll
    for (int half_i = 0; half_i < 2; ++half_i) {
        uint8_t qh = w.qh[half_i * 32 + lane];
        #pragma unroll
        for (int p1 = 0; p1 < 2; ++p1) {
            int ib0 = half_i * 4 + p1;
            int ib1 = ib0 + 2;
            uint8_t ql = w.ql[half_i * 64 + p1 * 32 + lane];
            int q0 = ((ql & 0xF) | (((qh >> (p1 * 2))       & 3) << 4)) - 32;
            int q1 = ((ql >> 4)  | (((qh >> ((p1 + 2) * 2)) & 3) << 4)) - 32;
            float d0 = d * (float)w.scales[ib0 * 2 + h16];
            float d1 = d * (float)w.scales[ib1 * 2 + h16];
            dst[half_i * 128 + p1 * 32 + lane]       = __float2half(d0 * (float)q0);
            dst[half_i * 128 + (p1 + 2) * 32 + lane] = __float2half(d1 * (float)q1);
        }
    }
}

__global__ void dequant_q8_0_to_f16_kernel(const block_q8_0* __restrict__ W, half* __restrict__ out,
                                           int n_rows, int nb_row) {
    int b_idx = blockIdx.x * blockDim.y + threadIdx.y;
    int total_b = n_rows * nb_row;
    if (b_idx >= total_b) return;
    int lane = threadIdx.x;
    const block_q8_0& w = W[b_idx];
    float d = half_u16_to_f32(load_u16_u(&w.d));
    out[(size_t)b_idx * 32 + lane] = __float2half(d * (float)w.qs[lane]);
}

__global__ void dequant_iq4_xs_to_f16_kernel(const block_iq4_xs* __restrict__ W, half* __restrict__ out,
                                             int n_rows, int nb_row) {
    int sb_idx = blockIdx.x * blockDim.y + threadIdx.y;
    int total_sb = n_rows * nb_row;
    if (sb_idx >= total_sb) return;
    int lane = threadIdx.x;
    const block_iq4_xs& w = W[sb_idx];
    float d = half_u16_to_f32(w.d);
    half* dst = out + (size_t)sb_idx * 256;

    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        int ls = ((w.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((w.scales_h >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        uint8_t qb = w.qs[ib * 16 + (lane & 15)];
        int q = (lane < 16) ? (qb & 0xF) : (qb >> 4);
        dst[ib * 32 + lane] = __float2half(dl * (float)c_kvalues_iq4nl[q]);
    }
}

// =========================================================================
// 5. Gated DeltaNet Kernels (Qwen3.5: SiLU(z) gated RMSNorm!)
// =========================================================================
__global__ void gdn_conv1d_silu_kernel(const float* __restrict__ qkv_in,
                                       int stride_in,
                                       const float* __restrict__ conv_w, // [C, K]
                                       float* __restrict__ conv_state,   // [K-1, C]
                                       float* __restrict__ conv_out,     // [M, C]
                                       int M, int C, int K) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = (k < K) ? conv_w[(size_t)c * K + k] : 0.0f;

    int hist = K - 1;
    float h0 = conv_state[0 * (size_t)C + c];
    float h1 = conv_state[1 * (size_t)C + c];
    float h2 = conv_state[2 * (size_t)C + c];

    for (int m = 0; m < M; ++m) {
        float x = qkv_in[(size_t)m * stride_in + c];
        float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
        conv_out[(size_t)m * C + c] = acc / (1.0f + expf(-acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (hist >= 1) conv_state[0 * (size_t)C + c] = h0;
    if (hist >= 2) conv_state[1 * (size_t)C + c] = h1;
    if (hist >= 3) conv_state[2 * (size_t)C + c] = h2;
}

__global__ void gdn_prep_qk_bg_kernel(const float* __restrict__ conv_out,
                                      int conv_dim,
                                      const float* __restrict__ beta_in,
                                      const float* __restrict__ alpha_in, // nullptr => fused [beta | alpha]
                                      const float* __restrict__ ssm_dt,
                                      const float* __restrict__ ssm_a,
                                      float* __restrict__ q_norm,
                                      float* __restrict__ k_norm,
                                      float* __restrict__ beta_out,
                                      float* __restrict__ gate_out,
                                      int M, int n_k_heads, int n_v_heads, int head_dim, float eps) {
    // Grid: ((2*n_k_heads + 3)/4, M), Block: (32, 4) -> 1 warp per Q/K head (head_dim=128 => 4 vals/lane)
    int w_id = blockIdx.x * blockDim.y + threadIdx.y;
    int m    = blockIdx.y;
    int lane = threadIdx.x;
    if (m >= M) return;

    int k_dim = n_k_heads * head_dim;
    if (w_id < 2 * n_k_heads) {
        bool is_q = (w_id < n_k_heads);
        int h = is_q ? w_id : (w_id - n_k_heads);
        const float* src = conv_out + (size_t)m * conv_dim + (is_q ? 0 : k_dim) + h * head_dim;
        float* dst = (is_q ? q_norm : k_norm) + (size_t)m * k_dim + h * head_dim;

        float v[4];
        float s2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = src[lane + 32 * i];
            s2 += v[i] * v[i];
        }
        s2 = warp_reduce_sum(s2);
        s2 = __shfl_sync(0xffffffff, s2, 0);
        float inv = rsqrtf(s2 + eps);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = v[i] * inv;
    }

    if (w_id == 0 && lane < n_v_heads) {
        float b_raw, a_raw;
        if (alpha_in == nullptr) {
            b_raw = beta_in[(size_t)m * (2 * n_v_heads) + lane];
            a_raw = beta_in[(size_t)m * (2 * n_v_heads) + n_v_heads + lane];
        } else {
            b_raw = beta_in[(size_t)m * n_v_heads + lane];
            a_raw = alpha_in[(size_t)m * n_v_heads + lane];
        }
        beta_out[(size_t)m * n_v_heads + lane] = 1.0f / (1.0f + expf(-b_raw));
        float x = a_raw + ssm_dt[lane];
        float sp = (x > 20.0f) ? x : log1pf(expf(x));
        gate_out[(size_t)m * n_v_heads + lane] = sp * ssm_a[lane];
    }
}

// Register-tiled Gated DeltaNet recurrent step (S=128, arbitrary H_k, H_v, k_head = h % H_k)
__global__ void gdn_recurrent_step_kernel(const float* __restrict__ q_norm,
                                          const float* __restrict__ k_norm,
                                          const float* __restrict__ conv_out,
                                          int conv_dim, int v_offset,
                                          const float* __restrict__ gate_log,
                                          const float* __restrict__ beta,
                                          float* __restrict__ state,    // [H_v, 128, 128]
                                          float* __restrict__ attn_out, // [M, H_v, 128]
                                          int M, int n_k_heads, int n_v_heads, int head_dim) {
    // Grid: (H_v, 32), Block: (32, 4) -> 4 warps/block, each warp owns 1 column of S (32*4 = 128 cols!)
    int h    = blockIdx.x;
    int col  = blockIdx.y * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (h >= n_v_heads || col >= 128) return;

    int kh = h % n_k_heads;
    int k_dim = n_k_heads * 128;
    float* s_col = state + ((size_t)h * 128 + col) * 128;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = s_col[lane + 32 * i];

    float q_scale = rsqrtf(128.0f);

    for (int m = 0; m < M; ++m) {
        const float* qp = q_norm + (size_t)m * k_dim + kh * 128;
        const float* kp = k_norm + (size_t)m * k_dim + kh * 128;
        float v_val = conv_out[(size_t)m * conv_dim + v_offset + h * 128 + col];
        float g_dec = expf(gate_log[(size_t)m * n_v_heads + h]);
        float b_val = beta[(size_t)m * n_v_heads + h];

        float kv = 0.0f;
        float kr[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] *= g_dec;
            kr[i] = kp[lane + 32 * i];
            kv += s[i] * kr[i];
        }
        kv = warp_reduce_sum(kv);
        kv = __shfl_sync(0xffffffff, kv, 0);

        float delta = (v_val - kv) * b_val;
        float out_c = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] += kr[i] * delta;
            out_c += s[i] * (qp[lane + 32 * i] * q_scale);
        }
        out_c = warp_reduce_sum(out_c);
        if (lane == 0) {
            attn_out[(size_t)m * (n_v_heads * 128) + h * 128 + col] = out_c;
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) s_col[lane + 32 * i] = s[i];
}

// Qwen3.5 Gated RMSNorm: RMSNorm(attn_out, ssm_norm) * SiLU(z) + inline Q8_1 quantization!
// Grid: (H_v, M), Block: (32, 4) -> 4 warps per head (each warp owns 32 elements = 1 Q8_1 block!)
__global__ void gdn_norm_silu_gate_q8_kernel(const float* __restrict__ attn_out,
                                             const float* __restrict__ ssm_norm,
                                             const float* __restrict__ z,
                                             int stride_z, int z_offset,
                                             float* __restrict__ out_f32,
                                             block_q8_1* __restrict__ out_q8,
                                             int M, int n_v_heads, int head_dim, float eps) {
    int h    = blockIdx.x;
    int m    = blockIdx.y;
    int lane = threadIdx.x; // 0..31
    int warp = threadIdx.y; // 0..3 (4 warps * 32 = 128 = head_dim)
    if (h >= n_v_heads || m >= M) return;

    int d = warp * 32 + lane;
    int v_dim = n_v_heads * head_dim;
    float v = attn_out[(size_t)m * v_dim + h * head_dim + d];
    float s2 = warp_reduce_sum(v * v);

    __shared__ float smem[4];
    if (lane == 0) smem[warp] = s2;
    __syncthreads();
    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float inv = rsqrtf(tot / (float)head_dim + eps);

    float zv = z[(size_t)m * stride_z + z_offset + h * head_dim + d];
    float silu_z = zv / (1.0f + expf(-zv));
    float y = (v * inv * ssm_norm[d]) * silu_z;

    if (out_f32) out_f32[(size_t)m * v_dim + h * head_dim + d] = y;
    if (out_q8) {
        int nb = v_dim >> 5;
        warp_store_q8_1(y, &out_q8[(size_t)m * nb + h * 4 + warp], lane);
    }
}

// =========================================================================
// 6. Full Gated Attention Kernels (Device-Pointer d_pos for CUDA Graphs!)
// =========================================================================
__global__ void attn_q_split_norm_rope_kernel(const float* __restrict__ q_full,
                                              const float* __restrict__ q_norm_w,
                                              float* __restrict__ q_out,
                                              float* __restrict__ gate_out,
                                              int M, const int32_t* __restrict__ d_pos,
                                              int n_heads, int head_dim, int rope_dims,
                                              float freq_base, float eps) {
    // Grid: (n_heads, M), Block: 256 (head_dim=256 => 1 thread/dim)
    int h = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x;
    if (h >= n_heads || m >= M || d >= head_dim) return;

    const float* q_src = q_full + ((size_t)m * n_heads + h) * (2 * head_dim);
    const float* g_src = q_src + head_dim;
    float qv = q_src[d];
    gate_out[((size_t)m * n_heads + h) * head_dim + d] = g_src[d];

    __shared__ float s_q[256];
    __shared__ float smem[8];
    int lane = d & 31;
    int warp = d >> 5;
    float s2 = warp_reduce_sum(qv * qv);
    if (lane == 0) smem[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (head_dim >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)head_dim + eps);
    }
    __syncthreads();
    s_q[d] = qv * smem[0] * q_norm_w[d];
    __syncthreads();

    int half_r = rope_dims >> 1;
    int pos = (*d_pos) + m;
    float out_v = s_q[d];
    if (d < rope_dims) {
        int i = (d < half_r) ? d : (d - half_r);
        float inv_freq = powf(freq_base, -(2.0f * (float)i) / (float)rope_dims);
        float sn, cs;
        sincosf((float)pos * inv_freq, &sn, &cs);
        float x0 = s_q[i];
        float x1 = s_q[i + half_r];
        out_v = (d < half_r) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    }
    q_out[((size_t)m * n_heads + h) * head_dim + d] = out_v;
}

__global__ void attn_kv_norm_rope_store_i8_kernel(const float* __restrict__ k_in,
                                                  const float* __restrict__ v_in,
                                                  const float* __restrict__ k_norm_w,
                                                  int8_t* __restrict__ k_cache_i8,
                                                  half*   __restrict__ k_scale,
                                                  int8_t* __restrict__ v_cache_i8,
                                                  half*   __restrict__ v_scale,
                                                  int M, const int32_t* __restrict__ d_pos,
                                                  int n_kv_heads, int head_dim, int rope_dims,
                                                  float freq_base, float eps) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    int d = threadIdx.x;
    if (h >= n_kv_heads || m >= M || d >= head_dim) return;

    const float* ks = k_in + ((size_t)m * n_kv_heads + h) * head_dim;
    const float* vs = v_in + ((size_t)m * n_kv_heads + h) * head_dim;
    float kv = ks[d];
    float vv = vs[d];

    __shared__ float s_k[256];
    __shared__ float smem[8];
    int lane = d & 31;
    int warp = d >> 5;
    float s2 = warp_reduce_sum(kv * kv);
    if (lane == 0) smem[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < (head_dim >> 5)) ? smem[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / (float)head_dim + eps);
    }
    __syncthreads();
    s_k[d] = kv * smem[0] * k_norm_w[d];
    __syncthreads();

    int half_r = rope_dims >> 1;
    int pos = (*d_pos) + m;
    float rk = s_k[d];
    if (d < rope_dims) {
        int i = (d < half_r) ? d : (d - half_r);
        float inv_freq = powf(freq_base, -(2.0f * (float)i) / (float)rope_dims);
        float sn, cs;
        sincosf((float)pos * inv_freq, &sn, &cs);
        float x0 = s_k[i];
        float x1 = s_k[i + half_r];
        rk = (d < half_r) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    }

    // Per-head symmetric INT8 quantization for K and V
    float kamax = warp_reduce_max(fabsf(rk));
    float vamax = warp_reduce_max(fabsf(vv));
    __shared__ float sk_max[8], sv_max[8];
    if (lane == 0) { sk_max[warp] = kamax; sv_max[warp] = vamax; }
    __syncthreads();
    if (warp == 0) {
        float km = (lane < 8) ? sk_max[lane] : 0.0f;
        float vm = (lane < 8) ? sv_max[lane] : 0.0f;
        km = warp_reduce_max(km);
        vm = warp_reduce_max(vm);
        if (lane == 0) { sk_max[0] = km; sv_max[0] = vm; }
    }
    __syncthreads();

    float kd = sk_max[0] / 127.0f;
    float vd = sv_max[0] / 127.0f;
    float inv_kd = (sk_max[0] > 0.0f) ? (127.0f / sk_max[0]) : 0.0f;
    float inv_vd = (sv_max[0] > 0.0f) ? (127.0f / sv_max[0]) : 0.0f;

    size_t dst_off = ((size_t)pos * n_kv_heads + h) * head_dim;
    k_cache_i8[dst_off + d] = (int8_t)max(-127, min(127, __float2int_rn(rk * inv_kd)));
    v_cache_i8[dst_off + d] = (int8_t)max(-127, min(127, __float2int_rn(vv * inv_vd)));
    if (d == 0) {
        k_scale[(size_t)pos * n_kv_heads + h] = __float2half(kd);
        v_scale[(size_t)pos * n_kv_heads + h] = __float2half(vd);
    }
}

// 4-Warp Shared-KV INT8 + Turing __dp4a GQA (4:1) FlashDecoding + fused sigmoid gate + inline Q8_1!
// Grid: (n_kv_heads, M), Block: (32, 4) -> 128 threads, 4 warps share 1 KV head (4x KV reuse!)
__global__ void attn_gqa4_gated_i8_q8_kernel(const float* __restrict__ q,
                                             const int8_t* __restrict__ k_cache_i8,
                                             const half* __restrict__ k_scale,
                                             const int8_t* __restrict__ v_cache_i8,
                                             const half* __restrict__ v_scale,
                                             const float* __restrict__ gate,
                                             float* __restrict__ out_f32,
                                             block_q8_1* __restrict__ out_q8,
                                             int M, const int32_t* __restrict__ d_pos,
                                             int n_heads, int n_kv_heads, int head_dim) {
    int kvh  = blockIdx.x;
    int m    = blockIdx.y;
    int lane = threadIdx.x; // 0..31 (8 dims per lane = 256)
    int warp = threadIdx.y; // 0..3  (4 Q heads per KV head!)
    int h    = kvh * 4 + warp;
    if (h >= n_heads || m >= M) return;

    int seq_len = (*d_pos) + m + 1;
    float q_scale = rsqrtf((float)head_dim);

    const float* qp = q    + ((size_t)m * n_heads + h) * head_dim;
    const float* gp = gate + ((size_t)m * n_heads + h) * head_dim;

    // Quantize Q_h into 2 int32s (8 int8s per lane) for Turing __dp4a
    float qf[8];
    float qamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qf[i] = qp[lane * 8 + i] * q_scale;
        qamax = fmaxf(qamax, fabsf(qf[i]));
    }
    qamax = warp_reduce_max(qamax);
    qamax = __shfl_sync(0xffffffff, qamax, 0);
    float qd = qamax / 127.0f;
    float inv_qd = (qamax > 0.0f) ? (127.0f / qamax) : 0.0f;

    int q_i0 = 0, q_i1 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int8_t v0 = (int8_t)max(-127, min(127, __float2int_rn(qf[k]     * inv_qd)));
        int8_t v1 = (int8_t)max(-127, min(127, __float2int_rn(qf[4 + k] * inv_qd)));
        q_i0 |= ((int)(uint8_t)v0 << (8 * k));
        q_i1 |= ((int)(uint8_t)v1 << (8 * k));
    }

    __shared__ int    s_k[64];
    __shared__ int8_t s_v[256];
    __shared__ float  s_ks, s_vs;

    int tid = warp * 32 + lane; // 0..127
    float max_l = -FLT_MAX;
    float sum_e = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int p = 0; p < seq_len; ++p) {
        const int8_t* kp = k_cache_i8 + ((size_t)p * n_kv_heads + kvh) * head_dim;
        const int8_t* vp = v_cache_i8 + ((size_t)p * n_kv_heads + kvh) * head_dim;
        if (tid < 64) s_k[tid] = reinterpret_cast<const int*>(kp)[tid];
        s_v[tid]       = vp[tid];
        s_v[tid + 128] = vp[tid + 128];
        if (tid == 0) {
            s_ks = __half2float(k_scale[(size_t)p * n_kv_heads + kvh]);
            s_vs = __half2float(v_scale[(size_t)p * n_kv_heads + kvh]);
        }
        __syncthreads();

        int idot = dp4a(q_i0, s_k[lane * 2 + 0], 0);
        idot     = dp4a(q_i1, s_k[lane * 2 + 1], idot);
        float dot = warp_reduce_sum((float)idot) * (qd * s_ks);
        dot = __shfl_sync(0xffffffff, dot, 0);

        float new_max = fmaxf(max_l, dot);
        float alpha = (max_l == -FLT_MAX) ? 0.0f : expf(max_l - new_max);
        float w = expf(dot - new_max);
        sum_e = sum_e * alpha + w;
        float wv = w * s_vs;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + wv * (float)s_v[lane * 8 + i];
        }
        max_l = new_max;
        __syncthreads();
    }

    // Apply sigmoid output gate, store optional FP32, and inline-quantize 8 blocks of 32 into Q8_1!
    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
    __shared__ float s_out[4][256];
    float* op = out_f32 ? (out_f32 + ((size_t)m * n_heads + h) * head_dim) : nullptr;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        float sig = 1.0f / (1.0f + expf(-gp[d]));
        float y = acc[i] * inv_s * sig;
        s_out[warp][d] = y;
        if (op) op[d] = y;
    }
    __syncwarp();
    if (out_q8) {
        int nb_row = (n_heads * head_dim) >> 5;
        block_q8_1* qdst = out_q8 + (size_t)m * nb_row + h * 8;
        #pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            float v = s_out[warp][blk * 32 + lane];
            warp_store_q8_1(v, &qdst[blk], lane);
        }
    }
}

// =========================================================================
// 7. 2-Stage Multi-SM Argmax (36 SMs in parallel!) + GPU Position Increment
// =========================================================================
static constexpr int ARGMAX_BLOCKS = 36;
static constexpr int ARGMAX_MAX_M  = 16;
__device__ float g_argmax_val[ARGMAX_MAX_M * ARGMAX_BLOCKS];
__device__ int   g_argmax_idx[ARGMAX_MAX_M * ARGMAX_BLOCKS];

__global__ void argmax_f32_stage1_kernel(const float* __restrict__ logits, int M, int V) {
    int m = blockIdx.y;
    if (m >= M) return;
    const float* lr = logits + (size_t)m * V;

    int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x  * blockDim.x;

    float best_v = -FLT_MAX;
    int   best_i = 0;

    // Vectorized float4 scan when aligned and multiple of 4
    int v4 = V >> 2;
    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (int i = tid; i < v4; i += stride) {
        float4 v = lr4[i];
        int base = i << 2;
        if (v.x > best_v) { best_v = v.x; best_i = base; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
    }
    for (int i = (v4 << 2) + tid; i < V; i += stride) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int   oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -FLT_MAX;
        int   i = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, off);
            int   oi = __shfl_down_sync(0xffffffff, i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) {
            g_argmax_val[m * ARGMAX_BLOCKS + blockIdx.x] = v;
            g_argmax_idx[m * ARGMAX_BLOCKS + blockIdx.x] = i;
        }
    }
}

__global__ void argmax_f32_stage2_kernel(int32_t* __restrict__ out_ids, int M) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    float v = (tid < ARGMAX_BLOCKS) ? g_argmax_val[m * ARGMAX_BLOCKS + tid] : -FLT_MAX;
    int   i = (tid < ARGMAX_BLOCKS) ? g_argmax_idx[m * ARGMAX_BLOCKS + tid] : 0;
    if (tid + 32 < ARGMAX_BLOCKS) {
        float v2 = g_argmax_val[m * ARGMAX_BLOCKS + tid + 32];
        int   i2 = g_argmax_idx[m * ARGMAX_BLOCKS + tid + 32];
        if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, v, off);
        int   oi = __shfl_down_sync(0xffffffff, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    if (tid == 0) out_ids[m] = i;
}

__global__ void argmax_f32_fallback_kernel(const float* __restrict__ logits,
                                           int32_t* __restrict__ out_ids,
                                           int M, int V) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* lr = logits + (size_t)m * V;

    float best_v = -FLT_MAX;
    int   best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_v, off);
        int   oi = __shfl_down_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -FLT_MAX;
        int   i = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, v, off);
            int   oi = __shfl_down_sync(0xffffffff, i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0) out_ids[m] = i;
    }
}

__global__ void increment_pos_kernel(int32_t* d_pos, int delta) {
    *d_pos += delta;
}

} // namespace

namespace q35 {

void quantize_f32_to_q8_1(const float* x, block_q8_1* y, int M, int K, cudaStream_t stream) {
    int nb = K >> 5;
    dim3 block(32, 4);
    dim3 grid((nb + 3) / 4, M);
    quantize_f32_to_q8_1_kernel<<<grid, block, 0, stream>>>(x, y, M, K);
}

void linear_forward(const DeviceTensor& W, const float* x_f32, const block_q8_1* x_q8,
                    float* y, int M, cudaStream_t stream) {
    int K = (int)W.ne0;
    int N = (int)W.ne1;
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(W.ptr);

    auto launch_q = [&](auto tag) {
        constexpr GGMLType T = decltype(tag)::value;
        dim3 block(32, 8);
        dim3 grid1((N + 7) / 8, 1);
        switch (M) {
            case 1: matmul_q8_kernel<T, 1, true> <<<grid1, block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 2: matmul_q8_kernel<T, 2, true> <<<grid1, block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 3: matmul_q8_kernel<T, 3, true> <<<grid1, block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 4: matmul_q8_kernel<T, 4, true> <<<grid1, block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 5: matmul_q8_kernel<T, 5, true> <<<grid1, block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 6: matmul_q8_kernel<T, 6, true> <<<grid1, block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 7: matmul_q8_kernel<T, 7, true> <<<grid1, block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            default: {
                dim3 grid((N + 7) / 8, (M + 7) / 8);
                matmul_q8_kernel<T, 8, false><<<grid, block, 0, stream>>>(wp, x_q8, y, M, N, K);
                break;
            }
        }
    };
    auto launch_fp = [&](auto tag) {
        constexpr GGMLType T = decltype(tag)::value;
        dim3 block(32, 4);
        if (M == 1) {
            dim3 grid((N + 3) / 4, 1);
            matmul_fp_kernel<T, 1><<<grid, block, 0, stream>>>(wp, x_f32, y, M, N, K);
        } else if (M <= 4) {
            dim3 grid((N + 3) / 4, 1);
            matmul_fp_kernel<T, 4><<<grid, block, 0, stream>>>(wp, x_f32, y, M, N, K);
        } else {
            dim3 grid((N + 3) / 4, (M + 7) / 8);
            matmul_fp_kernel<T, 8><<<grid, block, 0, stream>>>(wp, x_f32, y, M, N, K);
        }
    };

    switch (W.type) {
        case GGML_TYPE_Q8_0:   launch_q(std::integral_constant<GGMLType, GGML_TYPE_Q8_0>{}); break;
        case GGML_TYPE_IQ4_XS: launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ4_XS>{}); break;
        case GGML_TYPE_Q4_K:   launch_q(std::integral_constant<GGMLType, GGML_TYPE_Q4_K>{}); break;
        case GGML_TYPE_Q5_K:   launch_q(std::integral_constant<GGMLType, GGML_TYPE_Q5_K>{}); break;
        case GGML_TYPE_Q6_K:   launch_q(std::integral_constant<GGMLType, GGML_TYPE_Q6_K>{}); break;
        case GGML_TYPE_F32:    launch_fp(std::integral_constant<GGMLType, GGML_TYPE_F32>{}); break;
        case GGML_TYPE_F16:    launch_fp(std::integral_constant<GGMLType, GGML_TYPE_F16>{}); break;
        case GGML_TYPE_BF16:   launch_fp(std::integral_constant<GGMLType, GGML_TYPE_BF16>{}); break;
        default:
            std::fprintf(stderr, "[q35] Unsupported weight type %d\n", (int)W.type);
            std::abort();
    }
}

void linear_forward_tc(const DeviceTensor& W, const float* x_f32,
                       float* y, int M, cudaStream_t stream) {
    // Shared lazy-initialized cuBLAS handle & compact FP16 tile scratch (~38 MiB total, shared across 9B & 0.8B!)
    static cublasHandle_t s_cublas = nullptr;
    static half*          s_w_f16  = nullptr;
    static half*          s_x_f16  = nullptr;
    static size_t         s_x_cap  = 0;
    static constexpr size_t TC_W_ELEMS = 16ULL * 1024ULL * 1024ULL; // 16M halfs = 32 MiB

    if (!s_cublas) {
        cublasStatus_t st = cublasCreate(&s_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "[q35] cublasCreate failed (%d)\n", (int)st);
            std::abort();
        }
        cublasSetMathMode(s_cublas, CUBLAS_TENSOR_OP_MATH);
        CUDA_CHECK(cudaMalloc(&s_w_f16, TC_W_ELEMS * sizeof(half)));
    }

    int K = (int)W.ne0;
    int N = (int)W.ne1;
    size_t need_x = (size_t)M * (size_t)K;
    if (need_x > s_x_cap) {
        if (s_x_f16) cudaFree(s_x_f16);
        s_x_cap = std::max(need_x, (size_t)256 * 12288);
        CUDA_CHECK(cudaMalloc(&s_x_f16, s_x_cap * sizeof(half)));
    }

    cublasSetStream(s_cublas, stream);
    f32_to_f16_kernel<<<(int)((need_x + 255) / 256), 256, 0, stream>>>(x_f32, s_x_f16, (int)need_x);

    int max_rows = (int)(TC_W_ELEMS / (size_t)K);
    int tile_n = std::min(N, (max_rows >= 64) ? (max_rows & ~63) : max_rows);
    size_t row_bytes = ggml_row_nbytes(W.type, K);
    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(W.ptr);

    float alpha = 1.0f, beta = 0.0f;
    for (int n0 = 0; n0 < N; n0 += tile_n) {
        int nt = std::min(tile_n, N - n0);
        const uint8_t* w_src = w_base + (size_t)n0 * row_bytes;
        const half* a_ptr = s_w_f16;

        if (W.type == GGML_TYPE_Q4_K) {
            int nb = K >> 8;
            dim3 blk(32, 8);
            dequant_q4_K_to_f16_kernel<<<(nt * nb + 7) / 8, blk, 0, stream>>>(
                reinterpret_cast<const block_q4_K*>(w_src), s_w_f16, nt, nb);
        } else if (W.type == GGML_TYPE_Q5_K) {
            int nb = K >> 8;
            dim3 blk(32, 8);
            dequant_q5_K_to_f16_kernel<<<(nt * nb + 7) / 8, blk, 0, stream>>>(
                reinterpret_cast<const block_q5_K*>(w_src), s_w_f16, nt, nb);
        } else if (W.type == GGML_TYPE_Q6_K) {
            int nb = K >> 8;
            dim3 blk(32, 8);
            dequant_q6_K_to_f16_kernel<<<(nt * nb + 7) / 8, blk, 0, stream>>>(
                reinterpret_cast<const block_q6_K*>(w_src), s_w_f16, nt, nb);
        } else if (W.type == GGML_TYPE_Q8_0) {
            int nb = K >> 5;
            dim3 blk(32, 8);
            dequant_q8_0_to_f16_kernel<<<(nt * nb + 7) / 8, blk, 0, stream>>>(
                reinterpret_cast<const block_q8_0*>(w_src), s_w_f16, nt, nb);
        } else if (W.type == GGML_TYPE_IQ4_XS) {
            int nb = K >> 8;
            dim3 blk(32, 8);
            dequant_iq4_xs_to_f16_kernel<<<(nt * nb + 7) / 8, blk, 0, stream>>>(
                reinterpret_cast<const block_iq4_xs*>(w_src), s_w_f16, nt, nb);
        } else if (W.type == GGML_TYPE_F16) {
            a_ptr = reinterpret_cast<const half*>(w_src);
        } else if (W.type == GGML_TYPE_F32) {
            int tot = nt * K;
            f32_to_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float*>(w_src), s_w_f16, tot);
        } else if (W.type == GGML_TYPE_BF16) {
            int tot = nt * K;
            bf16_to_f16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(w_src), s_w_f16, tot);
        } else {
            std::fprintf(stderr, "[q35] Unsupported TC weight type %d\n", (int)W.type);
            std::abort();
        }

        // Row-major Y[M, N] = X[M, K] @ W[N, K]^T  <=>  Col-major C[nt, M] = A^T[nt, K] @ B[K, M]
        cublasStatus_t st = cublasGemmEx(
            s_cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            nt, M, K,
            &alpha,
            a_ptr,   CUDA_R_16F, K,
            s_x_f16, CUDA_R_16F, K,
            &beta,
            y + n0,  CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "[q35] cublasGemmEx failed (%d) nt=%d M=%d K=%d\n", (int)st, nt, M, K);
            std::abort();
        }
    }
}

void linear_forward_auto(const DeviceTensor& W, const float* x_f32, block_q8_1* scratch_q8,
                         float* y, int M, cudaStream_t stream) {
    bool is_fp = (W.type == GGML_TYPE_F32 || W.type == GGML_TYPE_F16 || W.type == GGML_TYPE_BF16);
    if (!is_fp) quantize_f32_to_q8_1(x_f32, scratch_q8, M, (int)W.ne0, stream);
    linear_forward(W, x_f32, scratch_q8, y, M, stream);
}

void embed_lookup_gpu(const DeviceTensor& tok_embd, const int32_t* d_tok_ids,
                      float* out, int M, cudaStream_t stream) {
    int D = (int)tok_embd.ne0;
    int V = (int)tok_embd.ne1;
    dim3 grid((D + 255) / 256, M);
    embed_lookup_gpu_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(tok_embd.ptr), tok_embd.type, d_tok_ids, out, M, D, V);
}

void rmsnorm_f32(const float* x, const float* gamma, float* out, int M, int D, float eps, cudaStream_t stream) {
    rmsnorm_f32_kernel<<<M, 256, 0, stream>>>(x, gamma, out, M, D, eps);
}

void rmsnorm_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                int M, int D, float eps, cudaStream_t stream) {
    add_rmsnorm_q8_kernel<<<M, 256, 0, stream>>>(const_cast<float*>(x), nullptr, gamma, out_f32, out_q8, M, D, eps);
}

void add_rmsnorm_q8(float* x, const float* residual, const float* gamma,
                    float* out_f32, block_q8_1* out_q8,
                    int M, int D, float eps, cudaStream_t stream) {
    add_rmsnorm_q8_kernel<<<M, 256, 0, stream>>>(x, residual, gamma, out_f32, out_q8, M, D, eps);
}

void add_inplace(float* x, const float* delta, int n, cudaStream_t stream) {
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, delta, n);
}

void silu_mul_q8(const float* gate, const float* up, block_q8_1* out_q8, int M, int ff, cudaStream_t stream) {
    int nb = ff >> 5;
    dim3 block(32, 4);
    dim3 grid((nb + 3) / 4, M);
    silu_mul_q8_kernel<<<grid, block, 0, stream>>>(gate, up, out_q8, M, ff);
}

void silu_mul_f32(const float* gate, const float* up, float* out_f32, int M, int ff, cudaStream_t stream) {
    int tot = M * ff;
    silu_mul_f32_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(gate, up, out_f32, tot);
}

void gdn_conv1d_silu(const float* qkv_in, int stride_in, const float* conv_w,
                     float* conv_state, float* conv_out, int M, int conv_dim, int K, cudaStream_t stream) {
    gdn_conv1d_silu_kernel<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
        qkv_in, stride_in, conv_w, conv_state, conv_out, M, conv_dim, K);
}

void gdn_prep_qk_bg(const float* conv_out, int conv_dim,
                    const float* beta_in, const float* alpha_in,
                    const float* ssm_dt, const float* ssm_a,
                    float* q_norm, float* k_norm, float* beta_out, float* gate_out,
                    int M, int n_k_heads, int n_v_heads, int head_dim, float eps, cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid((2 * n_k_heads + 3) / 4, M);
    gdn_prep_qk_bg_kernel<<<grid, block, 0, stream>>>(
        conv_out, conv_dim, beta_in, alpha_in, ssm_dt, ssm_a,
        q_norm, k_norm, beta_out, gate_out, M, n_k_heads, n_v_heads, head_dim, eps);
}

void gdn_recurrent_step(const float* q_norm, const float* k_norm,
                        const float* conv_out, int conv_dim, int v_offset,
                        const float* gate_log, const float* beta,
                        float* state, float* attn_out,
                        int M, int n_k_heads, int n_v_heads, int head_dim, cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid(n_v_heads, 32); // 32 * 4 = 128 columns
    gdn_recurrent_step_kernel<<<grid, block, 0, stream>>>(
        q_norm, k_norm, conv_out, conv_dim, v_offset, gate_log, beta,
        state, attn_out, M, n_k_heads, n_v_heads, head_dim);
}

void gdn_norm_silu_gate_q8(const float* attn_out, const float* ssm_norm,
                           const float* z, int stride_z, int z_offset,
                           float* out_f32, block_q8_1* out_q8,
                           int M, int n_v_heads, int head_dim, float eps, cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid(n_v_heads, M);
    gdn_norm_silu_gate_q8_kernel<<<grid, block, 0, stream>>>(
        attn_out, ssm_norm, z, stride_z, z_offset, out_f32, out_q8, M, n_v_heads, head_dim, eps);
}

void attn_q_split_norm_rope(const float* q_full, const float* q_norm_w,
                            float* q_out, float* gate_out,
                            int M, const int32_t* d_pos, int n_heads, int head_dim,
                            int rope_dims, float freq_base, float eps, cudaStream_t stream) {
    dim3 grid(n_heads, M);
    attn_q_split_norm_rope_kernel<<<grid, head_dim, 0, stream>>>(
        q_full, q_norm_w, q_out, gate_out, M, d_pos, n_heads, head_dim, rope_dims, freq_base, eps);
}

void attn_kv_norm_rope_store_i8(const float* k_in, const float* v_in, const float* k_norm_w,
                                int8_t* k_cache_i8, half* k_scale,
                                int8_t* v_cache_i8, half* v_scale,
                                int M, const int32_t* d_pos, int n_kv_heads, int head_dim,
                                int rope_dims, float freq_base, float eps, cudaStream_t stream) {
    dim3 grid(n_kv_heads, M);
    attn_kv_norm_rope_store_i8_kernel<<<grid, head_dim, 0, stream>>>(
        k_in, v_in, k_norm_w, k_cache_i8, k_scale, v_cache_i8, v_scale,
        M, d_pos, n_kv_heads, head_dim, rope_dims, freq_base, eps);
}

void attn_gqa_gated_i8_q8(const float* q, const int8_t* k_cache_i8, const half* k_scale,
                          const int8_t* v_cache_i8, const half* v_scale,
                          const float* gate, float* out_f32, block_q8_1* out_q8,
                          int M, const int32_t* d_pos, int n_heads, int n_kv_heads,
                          int head_dim, cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid(n_kv_heads, M);
    attn_gqa4_gated_i8_q8_kernel<<<grid, block, 0, stream>>>(
        q, k_cache_i8, k_scale, v_cache_i8, v_scale, gate, out_f32, out_q8,
        M, d_pos, n_heads, n_kv_heads, head_dim);
}

void argmax_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream) {
    if (M <= ARGMAX_MAX_M && V >= 4096 && ((V & 3) == 0) && (((uintptr_t)logits & 15u) == 0)) {
        dim3 grid1(ARGMAX_BLOCKS, M);
        argmax_f32_stage1_kernel<<<grid1, 256, 0, stream>>>(logits, M, V);
        argmax_f32_stage2_kernel<<<M, 32, 0, stream>>>(out_ids, M);
    } else {
        argmax_f32_fallback_kernel<<<M, 256, 0, stream>>>(logits, out_ids, M, V);
    }
}

void increment_pos_gpu(int32_t* d_pos, int delta, cudaStream_t stream) {
    increment_pos_kernel<<<1, 1, 0, stream>>>(d_pos, delta);
}

} // namespace q35
