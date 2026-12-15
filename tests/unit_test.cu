#include "kernels.cuh"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>

static float rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return (float)std::sqrt(num / std::max(den, 1e-12));
}

static bool test_matmul(GGMLType type, const char* name, int M, int N, int K, float tol) {
    std::mt19937 rng(123 + (int)type * 17 + M);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    size_t row_bytes = ggml_row_nbytes(type, K);
    std::vector<uint8_t> h_w(N * row_bytes);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = (uint8_t)(rng() & 0xFF);

    // Fix FP16 scales so values are well-conditioned
    auto set_f16 = [](uint16_t& dst, float v) {
        __half h = __float2half(v);
        std::memcpy(&dst, &h, 2);
    };
    if (type == GGML_TYPE_Q8_0) {
        auto* b = (block_q8_0*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q8_0); ++i) set_f16(b[i].d, 0.02f);
    } else if (type == GGML_TYPE_IQ4_XS) {
        auto* b = (block_iq4_xs*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_iq4_xs); ++i) set_f16(b[i].d, 0.02f);
    } else if (type == GGML_TYPE_Q4_K) {
        auto* b = (block_q4_K*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q4_K); ++i) { set_f16(b[i].d, 0.02f); set_f16(b[i].dmin, 0.01f); }
    } else if (type == GGML_TYPE_Q5_K) {
        auto* b = (block_q5_K*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q5_K); ++i) { set_f16(b[i].d, 0.02f); set_f16(b[i].dmin, 0.01f); }
    } else if (type == GGML_TYPE_Q6_K) {
        auto* b = (block_q6_K*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q6_K); ++i) set_f16(b[i].d, 0.02f);
    }

    std::vector<float> h_x(M * K);
    for (float& v : h_x) v = dist(rng);

    std::vector<float> ref(M * N, 0.0f), w_row(K);
    for (int n = 0; n < N; ++n) {
        dequant_row_host(type, h_w.data() + (size_t)n * row_bytes, w_row.data(), K);
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)h_x[m * K + k] * (double)w_row[k];
            ref[m * N + n] = (float)s;
        }
    }

    void* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    block_q8_1* d_xq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)M * (K / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    DeviceTensor W{d_w, type, K, N, 1, h_w.size()};
    q35::linear_forward_auto(W, d_x, d_xq, d_y, M, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(M * N);
    CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_xq);
    float err = rel_l2(got, ref);
    bool ok = err < tol;
    std::printf("  [matmul %-6s M=%d N=%d K=%d] rel_L2 = %.6f -> %s\n", name, M, N, K, err, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_matmul_tc(GGMLType type, const char* name, int M, int N, int K, float tol) {
    std::mt19937 rng(999 + (int)type * 31 + M);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    size_t row_bytes = ggml_row_nbytes(type, K);
    std::vector<uint8_t> h_w(N * row_bytes);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = (uint8_t)(rng() & 0xFF);
    auto set_f16 = [](uint16_t& dst, float v) { __half h = __float2half(v); std::memcpy(&dst, &h, 2); };
    if (type == GGML_TYPE_Q8_0) {
        auto* b = (block_q8_0*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q8_0); ++i) set_f16(b[i].d, 0.02f);
    } else if (type == GGML_TYPE_IQ4_XS) {
        auto* b = (block_iq4_xs*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_iq4_xs); ++i) set_f16(b[i].d, 0.02f);
    } else if (type == GGML_TYPE_Q4_K) {
        auto* b = (block_q4_K*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q4_K); ++i) { set_f16(b[i].d, 0.02f); set_f16(b[i].dmin, 0.01f); }
    } else if (type == GGML_TYPE_Q5_K) {
        auto* b = (block_q5_K*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q5_K); ++i) { set_f16(b[i].d, 0.02f); set_f16(b[i].dmin, 0.01f); }
    } else if (type == GGML_TYPE_Q6_K) {
        auto* b = (block_q6_K*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q6_K); ++i) set_f16(b[i].d, 0.02f);
    }

    std::vector<float> h_x(M * K);
    for (float& v : h_x) v = dist(rng);

    std::vector<float> ref(M * N, 0.0f), w_row(K);
    for (int n = 0; n < N; ++n) {
        dequant_row_host(type, h_w.data() + (size_t)n * row_bytes, w_row.data(), K);
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)h_x[m * K + k] * (double)w_row[k];
            ref[m * N + n] = (float)s;
        }
    }

    void* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    DeviceTensor W{d_w, type, K, N, 1, h_w.size()};
    q35::linear_forward_tc(W, d_x, d_y, M, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(M * N);
    CUDA_CHECK(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);

    float err = rel_l2(got, ref);
    bool ok = err < tol;
    std::printf("  [TC-HMMA %-6s M=%d N=%d K=%d] rel_L2 = %.6f -> %s\n", name, M, N, K, err, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_embed_lookup_gpu(GGMLType type, const char* name) {
    int V = 32, D = 512, M = 4;
    size_t row_bytes = ggml_row_nbytes(type, D);
    std::mt19937 rng(77 + (int)type);
    std::vector<uint8_t> h_w(V * row_bytes);
    for (auto& b : h_w) b = (uint8_t)(rng() & 0xFF);
    auto set_f16 = [](uint16_t& dst, float v) { __half h = __float2half(v); std::memcpy(&dst, &h, 2); };
    if (type == GGML_TYPE_Q6_K) {
        auto* b = (block_q6_K*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q6_K); ++i) set_f16(b[i].d, 0.02f);
    } else if (type == GGML_TYPE_Q4_K) {
        auto* b = (block_q4_K*)h_w.data();
        for (size_t i = 0; i < h_w.size() / sizeof(block_q4_K); ++i) { set_f16(b[i].d, 0.02f); set_f16(b[i].dmin, 0.01f); }
    }
    int32_t tids[4] = {0, 7, 19, 31};
    std::vector<float> ref(M * D);
    for (int m = 0; m < M; ++m) dequant_row_host(type, h_w.data() + (size_t)tids[m] * row_bytes, ref.data() + m * D, D);

    void* d_w = nullptr; int32_t* d_t = nullptr; float* d_o = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_t, sizeof(tids)));
    CUDA_CHECK(cudaMalloc(&d_o, M * D * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_t, tids, sizeof(tids), cudaMemcpyHostToDevice));

    DeviceTensor T{d_w, type, D, V, 1, h_w.size()};
    q35::embed_lookup_gpu(T, d_t, d_o, M, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(M * D);
    CUDA_CHECK(cudaMemcpy(got.data(), d_o, M * D * sizeof(float), cudaMemcpyDeviceToHost));
    cudaFree(d_w); cudaFree(d_t); cudaFree(d_o);
    float err = rel_l2(got, ref);
    bool ok = err < 1e-5f;
    std::printf("  [embed_lookup_gpu %-4s] rel_L2 = %.6f -> %s\n", name, err, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_deltanet_m6_equivalence() {
    int M = 6, H_k = 16, H_v = 32, S = 128;
    int k_dim = H_k * S, v_dim = H_v * S, conv_dim = 2 * k_dim + v_dim;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    std::vector<float> h_q(M * k_dim), h_k(M * k_dim), h_c(M * conv_dim), h_g(M * H_v), h_b(M * H_v);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_c) x = dist(rng);
    for (float& x : h_g) x = -0.1f * (1.0f + std::fabs(dist(rng)));
    for (float& x : h_b) x = 0.5f + 0.3f * dist(rng);

    float *dq, *dk, *dc, *dg, *db, *ds1, *ds6, *do1, *do6;
    CUDA_CHECK(cudaMalloc(&dq, h_q.size() * 4));
    CUDA_CHECK(cudaMalloc(&dk, h_k.size() * 4));
    CUDA_CHECK(cudaMalloc(&dc, h_c.size() * 4));
    CUDA_CHECK(cudaMalloc(&dg, h_g.size() * 4));
    CUDA_CHECK(cudaMalloc(&db, h_b.size() * 4));
    CUDA_CHECK(cudaMalloc(&ds1, (size_t)H_v * 128 * 128 * 4));
    CUDA_CHECK(cudaMalloc(&ds6, (size_t)H_v * 128 * 128 * 4));
    CUDA_CHECK(cudaMalloc(&do1, (size_t)M * v_dim * 4));
    CUDA_CHECK(cudaMalloc(&do6, (size_t)M * v_dim * 4));
    CUDA_CHECK(cudaMemcpy(dq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dc, h_c.data(), h_c.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ds1, 0, (size_t)H_v * 128 * 128 * 4));
    CUDA_CHECK(cudaMemset(ds6, 0, (size_t)H_v * 128 * 128 * 4));

    for (int m = 0; m < M; ++m) {
        q35::gdn_recurrent_step(dq + m * k_dim, dk + m * k_dim, dc + m * conv_dim, conv_dim, 2 * k_dim,
                                dg + m * H_v, db + m * H_v, ds1, do1 + m * v_dim, 1, H_k, H_v, S, nullptr);
    }
    q35::gdn_recurrent_step(dq, dk, dc, conv_dim, 2 * k_dim, dg, db, ds6, do6, M, H_k, H_v, S, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> o1(M * v_dim), o6(M * v_dim);
    CUDA_CHECK(cudaMemcpy(o1.data(), do1, o1.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o6.data(), do6, o6.size() * 4, cudaMemcpyDeviceToHost));
    float max_d = 0.0f;
    for (size_t i = 0; i < o1.size(); ++i) max_d = std::max(max_d, std::fabs(o1[i] - o6[i]));
    cudaFree(dq); cudaFree(dk); cudaFree(dc); cudaFree(dg); cudaFree(db);
    cudaFree(ds1); cudaFree(ds6); cudaFree(do1); cudaFree(do6);
    bool ok = max_d < 1e-6f;
    std::printf("  [DeltaNet M=6 vs 6x(M=1)] max_abs_diff = %.2e -> %s\n", max_d, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_gqa4_i8() {
    int n_heads = 16, n_kv_heads = 4, HD = 256, ctx = 128;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_q(n_heads * HD), h_g(n_heads * HD);
    std::vector<float> h_k(ctx * n_kv_heads * HD), h_v(ctx * n_kv_heads * HD);
    std::vector<float> h_kn(HD, 1.0f);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_g) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);

    // Exact FP32 reference (with K RMSNorm + RoPE applied via GPU? Let's test raw INT8 K/V store & GQA!)
    // Actually quantize K & V directly into INT8 cache on host so we isolate GQA attention accuracy!
    std::vector<int8_t> ki8(ctx * n_kv_heads * HD), vi8(ctx * n_kv_heads * HD);
    std::vector<half>   ks(ctx * n_kv_heads), vs(ctx * n_kv_heads);
    for (int p = 0; p < ctx; ++p) {
        for (int kh = 0; kh < n_kv_heads; ++kh) {
            float km = 0, vm = 0;
            for (int d = 0; d < HD; ++d) {
                km = std::max(km, std::fabs(h_k[(p * n_kv_heads + kh) * HD + d]));
                vm = std::max(vm, std::fabs(h_v[(p * n_kv_heads + kh) * HD + d]));
            }
            float kd = km / 127.0f, vd = vm / 127.0f;
            ks[p * n_kv_heads + kh] = __float2half(kd);
            vs[p * n_kv_heads + kh] = __float2half(vd);
            for (int d = 0; d < HD; ++d) {
                ki8[(p * n_kv_heads + kh) * HD + d] = (int8_t)std::round(h_k[(p * n_kv_heads + kh) * HD + d] / kd);
                vi8[(p * n_kv_heads + kh) * HD + d] = (int8_t)std::round(h_v[(p * n_kv_heads + kh) * HD + d] / vd);
            }
        }
    }

    std::vector<float> ref(n_heads * HD, 0.0f);
    float scale = 1.0f / std::sqrt((float)HD);
    for (int h = 0; h < n_heads; ++h) {
        int kh = h / 4;
        std::vector<double> sc(ctx);
        double mx = -1e30;
        for (int p = 0; p < ctx; ++p) {
            double s = 0.0;
            for (int d = 0; d < HD; ++d) s += (double)h_q[h * HD + d] * (double)h_k[(p * n_kv_heads + kh) * HD + d];
            sc[p] = s * scale;
            mx = std::max(mx, sc[p]);
        }
        double se = 0.0;
        for (int p = 0; p < ctx; ++p) { sc[p] = std::exp(sc[p] - mx); se += sc[p]; }
        for (int d = 0; d < HD; ++d) {
            double acc = 0.0;
            for (int p = 0; p < ctx; ++p) acc += (sc[p] / se) * (double)h_v[(p * n_kv_heads + kh) * HD + d];
            float sig = 1.0f / (1.0f + std::exp(-h_g[h * HD + d]));
            ref[h * HD + d] = (float)acc * sig;
        }
    }

    float *dq, *dg, *do_f; int8_t *dk, *dv; half *dks, *dvs; int32_t *dp; block_q8_1 *dq8;
    CUDA_CHECK(cudaMalloc(&dq, h_q.size() * 4));
    CUDA_CHECK(cudaMalloc(&dg, h_g.size() * 4));
    CUDA_CHECK(cudaMalloc(&do_f, h_q.size() * 4));
    CUDA_CHECK(cudaMalloc(&dk, ki8.size()));
    CUDA_CHECK(cudaMalloc(&dv, vi8.size()));
    CUDA_CHECK(cudaMalloc(&dks, ks.size() * 2));
    CUDA_CHECK(cudaMalloc(&dvs, vs.size() * 2));
    CUDA_CHECK(cudaMalloc(&dp, 4));
    CUDA_CHECK(cudaMalloc(&dq8, (n_heads * HD / 32) * sizeof(block_q8_1)));

    int32_t pos = ctx - 1;
    CUDA_CHECK(cudaMemcpy(dq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, ki8.data(), ki8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, vi8.data(), vi8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dp, &pos, 4, cudaMemcpyHostToDevice));

    q35::attn_gqa_gated_i8_q8(dq, dk, dks, dv, dvs, dg, do_f, dq8, 1, dp, n_heads, n_kv_heads, HD, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got(n_heads * HD);
    CUDA_CHECK(cudaMemcpy(got.data(), do_f, got.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(dq); cudaFree(dg); cudaFree(do_f); cudaFree(dk); cudaFree(dv);
    cudaFree(dks); cudaFree(dvs); cudaFree(dp); cudaFree(dq8);

    float err = rel_l2(got, ref);
    float snr = -20.0f * std::log10(std::max(err, 1e-9f));
    bool ok = err < 0.015f;
    std::printf("  [4-Warp Shared-KV INT8 GQA (4:1)] rel_L2 = %.5f | SNR = %.1f dB -> %s\n", err, snr, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    std::printf("=== qwen35-cuda Kernel Verification Suite ===\n");
    bool ok = true;
    for (int M : {1, 4, 8}) {
        ok &= test_matmul(GGML_TYPE_Q4_K,   "Q4_K",   M, 64, 512, 0.015f);
        ok &= test_matmul(GGML_TYPE_Q5_K,   "Q5_K",   M, 64, 512, 0.015f);
        ok &= test_matmul(GGML_TYPE_Q6_K,   "Q6_K",   M, 64, 512, 0.015f);
        ok &= test_matmul(GGML_TYPE_Q8_0,   "Q8_0",   M, 64, 512, 0.015f);
        ok &= test_matmul(GGML_TYPE_IQ4_XS, "IQ4_XS", M, 64, 512, 0.015f);
    }
    ok &= test_matmul_tc(GGML_TYPE_Q4_K,   "Q4_K",   64, 128, 512, 0.002f);
    ok &= test_matmul_tc(GGML_TYPE_Q5_K,   "Q5_K",   64, 128, 512, 0.002f);
    ok &= test_matmul_tc(GGML_TYPE_Q6_K,   "Q6_K",   64, 128, 512, 0.002f);
    ok &= test_matmul_tc(GGML_TYPE_Q8_0,   "Q8_0",   64, 128, 512, 0.002f);
    ok &= test_matmul_tc(GGML_TYPE_IQ4_XS, "IQ4_XS", 64, 128, 512, 0.002f);
    ok &= test_embed_lookup_gpu(GGML_TYPE_Q6_K, "Q6_K");
    ok &= test_embed_lookup_gpu(GGML_TYPE_Q4_K, "Q4_K");
    ok &= test_deltanet_m6_equivalence();
    ok &= test_gqa4_i8();
    std::printf("=== RESULT: %s ===\n", ok ? "ALL TESTS PASSED!" : "FAILED!");
    return ok ? 0 : 1;
}
