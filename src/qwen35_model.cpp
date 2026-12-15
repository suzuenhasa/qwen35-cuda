#include "qwen35_model.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <random>

namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::string blk_name(int il, const char* suffix) {
    return "blk." + std::to_string(il) + "." + suffix;
}

int32_t sample_logits_host(const float* logits, int V, float temp, int top_k, float top_p, std::mt19937& rng) {
    if (temp <= 1e-5f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    int k = std::min(V, std::max(1, top_k));
    std::vector<std::pair<float, int>> top;
    top.reserve(V);
    for (int i = 0; i < V; ++i) top.emplace_back(logits[i], i);
    std::nth_element(top.begin(), top.begin() + k, top.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    top.resize(k);
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    float max_l = top[0].first;
    float sum = 0.0f;
    std::vector<float> probs(k);
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((top[i].first - max_l) / temp);
        sum += probs[i];
    }
    float cum = 0.0f;
    int cut = k;
    for (int i = 0; i < k; ++i) {
        probs[i] /= sum;
        cum += probs[i];
        if (cum >= top_p) { cut = i + 1; break; }
    }
    float renorm = 0.0f;
    for (int i = 0; i < cut; ++i) renorm += probs[i];
    std::uniform_real_distribution<float> dist(0.0f, renorm);
    float r = dist(rng), acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        acc += probs[i];
        if (r <= acc) return top[i].second;
    }
    return top[cut - 1].second;
}

} // namespace

Qwen35Model::~Qwen35Model() {
    if (graph_m1_)     cudaGraphExecDestroy(graph_m1_);
    if (graph_verify_) cudaGraphExecDestroy(graph_verify_);
    if (graph_draft_)  cudaGraphExecDestroy(graph_draft_);
    if (stream_)       cudaStreamDestroy(stream_);
    for (void* p : gpu_allocs_) cudaFree(p);
    if (h_embd_pin_)   cudaFreeHost(h_embd_pin_);
    if (h_argmax_pin_) cudaFreeHost(h_argmax_pin_);
    if (h_pos_pin_)    cudaFreeHost(h_pos_pin_);
    if (h_tok_pin_)    cudaFreeHost(h_tok_pin_);
}

DeviceTensor Qwen35Model::upload_tensor(const std::string& name, bool required) {
    DeviceTensor dt;
    const GGUFTensorInfo* ti = gguf_.find_tensor(name);
    if (!ti) {
        if (required) {
            std::fprintf(stderr, "[qwen35] Missing required tensor: %s\n", name.c_str());
            std::abort();
        }
        return dt;
    }
    dt.type   = ti->type;
    dt.ne0    = ti->ne[0];
    dt.ne1    = ti->ne[1];
    dt.ne2    = ti->ne[2];
    dt.nbytes = ti->nbytes;

    CUDA_CHECK(cudaMalloc(&dt.ptr, dt.nbytes));
    gpu_allocs_.push_back(dt.ptr);
    vram_bytes_ += dt.nbytes;

    const uint8_t* mptr = gguf_.tensor_ptr(*ti);
    if (mptr) {
        CUDA_CHECK(cudaMemcpy(dt.ptr, mptr, dt.nbytes, cudaMemcpyHostToDevice));
    } else {
        std::vector<uint8_t> tmp(dt.nbytes);
        if (!gguf_.read_tensor_slice(*ti, 0, tmp.data(), dt.nbytes)) {
            std::fprintf(stderr, "[qwen35] Failed reading tensor %s\n", name.c_str());
            std::abort();
        }
        CUDA_CHECK(cudaMemcpy(dt.ptr, tmp.data(), dt.nbytes, cudaMemcpyHostToDevice));
    }
    gguf_.drop_page_cache(*ti);
    return dt;
}

bool Qwen35Model::load(const std::string& gguf_path, int max_ctx,
                       bool keep_embd_on_gpu, bool alloc_rollback) {
    double t0 = now_ms();
    max_ctx_ = max_ctx;

    bool use_mmap = (gguf_path.rfind("/mnt/", 0) != 0);
    if (!gguf_.open_shard(gguf_path, use_mmap, /*madvise_random=*/false)) {
        return false;
    }

    cfg_.n_layers       = (int)gguf_.get_u32("qwen35.block_count", 32);
    cfg_.hidden_size    = (int)gguf_.get_u32("qwen35.embedding_length", 4096);
    cfg_.ff_size        = (int)gguf_.get_u32("qwen35.feed_forward_length", 12288);
    cfg_.rms_eps        = gguf_.get_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);

    cfg_.n_heads        = (int)gguf_.get_u32("qwen35.attention.head_count", 16);
    cfg_.n_kv_heads     = (int)gguf_.get_u32("qwen35.attention.head_count_kv", 4);
    cfg_.head_dim       = (int)gguf_.get_u32("qwen35.attention.key_length", 256);
    cfg_.rope_dims      = (int)gguf_.get_u32("qwen35.rope.dimension_count", 64);
    cfg_.rope_theta     = gguf_.get_f32("qwen35.rope.freq_base", 10000000.0f);

    cfg_.ssm_conv_k     = (int)gguf_.get_u32("qwen35.ssm.conv_kernel", 4);
    cfg_.ssm_state_size = (int)gguf_.get_u32("qwen35.ssm.state_size", 128);
    cfg_.ssm_n_k_heads  = (int)gguf_.get_u32("qwen35.ssm.group_count", 16);
    cfg_.ssm_n_v_heads  = (int)gguf_.get_u32("qwen35.ssm.time_step_rank", 32);
    cfg_.ssm_inner_size = (int)gguf_.get_u32("qwen35.ssm.inner_size", 4096);

    cfg_.is_recurrent.assign(cfg_.n_layers, false);
    int full_interval = (int)gguf_.get_u32("qwen35.full_attention_interval", 4);
    for (int i = 0; i < cfg_.n_layers; ++i) {
        cfg_.is_recurrent[i] = ((i + 1) % full_interval != 0);
    }

    if (!tok_.load(gguf_)) return false;
    cfg_.vocab_size = tok_.vocab_size();

    CUDA_CHECK(cudaStreamCreate(&stream_));

    // Check tied vs untied embeddings
    ti_tok_embd_ = gguf_.find_tensor("token_embd.weight");
    if (!ti_tok_embd_) {
        std::fprintf(stderr, "[qwen35] Missing token_embd.weight\n");
        return false;
    }
    const GGUFTensorInfo* ti_out = gguf_.find_tensor("output.weight");
    cfg_.tie_embeddings = (ti_out == nullptr);

    output_norm_ = upload_tensor("output_norm.weight");

    if (cfg_.tie_embeddings || keep_embd_on_gpu) {
        keep_embd_on_gpu_ = true;
        d_tok_embd_ = upload_tensor("token_embd.weight");
        output_w_   = cfg_.tie_embeddings ? d_tok_embd_ : upload_tensor("output.weight");
    } else {
        // Untied large target (9B): keep token_embd in Host RAM (~550 MiB VRAM saved!)
        keep_embd_on_gpu_ = false;
        h_tok_embd_.resize(ti_tok_embd_->nbytes);
        if (!gguf_.read_tensor_slice(*ti_tok_embd_, 0, h_tok_embd_.data(), ti_tok_embd_->nbytes)) return false;
        gguf_.drop_page_cache(*ti_tok_embd_);
        output_w_ = upload_tensor("output.weight");
    }

    layers_.resize(cfg_.n_layers);
    layer_to_recr_idx_.assign(cfg_.n_layers, -1);
    layer_to_full_idx_.assign(cfg_.n_layers, -1);

    for (int il = 0; il < cfg_.n_layers; ++il) {
        auto& L = layers_[il];
        L.is_recurrent = cfg_.is_recurrent[il];
        if (L.is_recurrent) layer_to_recr_idx_[il] = n_recr_layers_++;
        else                layer_to_full_idx_[il] = n_full_layers_++;

        L.attn_norm      = upload_tensor(blk_name(il, "attn_norm.weight"));
        L.attn_post_norm = upload_tensor(blk_name(il, "post_attention_norm.weight"));

        if (L.is_recurrent) {
            L.wqkv_z = upload_tensor(blk_name(il, "attn_qkv_gate.weight"), false);
            if (!L.wqkv_z.ptr) {
                L.wqkv      = upload_tensor(blk_name(il, "attn_qkv.weight"));
                L.wqkv_gate = upload_tensor(blk_name(il, "attn_gate.weight"));
            }
            L.ssm_conv1d = upload_tensor(blk_name(il, "ssm_conv1d.weight"));
            L.ssm_dt     = upload_tensor(blk_name(il, "ssm_dt.bias"));
            L.ssm_a      = upload_tensor(blk_name(il, "ssm_a"));
            L.ssm_beta_alpha = upload_tensor(blk_name(il, "ssm_ba.weight"), false);
            if (!L.ssm_beta_alpha.ptr) {
                L.ssm_beta  = upload_tensor(blk_name(il, "ssm_beta.weight"));
                L.ssm_alpha = upload_tensor(blk_name(il, "ssm_alpha.weight"));
            }
            L.ssm_norm = upload_tensor(blk_name(il, "ssm_norm.weight"));
            L.ssm_out  = upload_tensor(blk_name(il, "ssm_out.weight"));
        } else {
            L.wq          = upload_tensor(blk_name(il, "attn_q.weight"));
            L.wk          = upload_tensor(blk_name(il, "attn_k.weight"));
            L.wv          = upload_tensor(blk_name(il, "attn_v.weight"));
            L.wo          = upload_tensor(blk_name(il, "attn_output.weight"));
            L.attn_q_norm = upload_tensor(blk_name(il, "attn_q_norm.weight"));
            L.attn_k_norm = upload_tensor(blk_name(il, "attn_k_norm.weight"));
        }

        L.ffn_gate = upload_tensor(blk_name(il, "ffn_gate.weight"));
        L.ffn_up   = upload_tensor(blk_name(il, "ffn_up.weight"));
        L.ffn_down = upload_tensor(blk_name(il, "ffn_down.weight"));
    }

    // Allocate recurrent states, INT8 KV caches, rollback snapshots, and scratch buffers
    auto alloc_gpu = [&](auto*& ptr, size_t count) {
        size_t nb = count * sizeof(*ptr);
        CUDA_CHECK(cudaMalloc(&ptr, nb));
        CUDA_CHECK(cudaMemset(ptr, 0, nb));
        gpu_allocs_.push_back(ptr);
        vram_bytes_ += nb;
    };

    int k_dim    = cfg_.ssm_n_k_heads * cfg_.ssm_state_size;
    int v_dim    = cfg_.ssm_n_v_heads * cfg_.ssm_state_size;
    int conv_dim = 2 * k_dim + v_dim;
    int q_dim    = cfg_.n_heads * cfg_.head_dim;
    int kv_dim   = cfg_.n_kv_heads * cfg_.head_dim;

    alloc_gpu(d_gdn_state_,      (size_t)n_recr_layers_ * cfg_.ssm_n_v_heads * 128 * 128);
    alloc_gpu(d_gdn_conv_state_, (size_t)n_recr_layers_ * (cfg_.ssm_conv_k - 1) * conv_dim);

    alloc_gpu(d_k_cache_i8_, (size_t)n_full_layers_ * max_ctx_ * kv_dim);
    alloc_gpu(d_k_scale_,    (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads);
    alloc_gpu(d_v_cache_i8_, (size_t)n_full_layers_ * max_ctx_ * kv_dim);
    alloc_gpu(d_v_scale_,    (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads);

    if (alloc_rollback) {
        alloc_gpu(d_gdn_state_snap_,      (size_t)n_recr_layers_ * cfg_.ssm_n_v_heads * 128 * 128);
        alloc_gpu(d_gdn_conv_state_snap_, (size_t)n_recr_layers_ * (cfg_.ssm_conv_k - 1) * conv_dim);
        alloc_gpu(d_trace_qkv_pre_,       (size_t)n_recr_layers_ * MAX_BATCH * conv_dim);
        alloc_gpu(d_trace_q_,             (size_t)n_recr_layers_ * MAX_BATCH * k_dim);
        alloc_gpu(d_trace_k_,             (size_t)n_recr_layers_ * MAX_BATCH * k_dim);
        alloc_gpu(d_trace_v_,             (size_t)n_recr_layers_ * MAX_BATCH * conv_dim);
        alloc_gpu(d_trace_g_,             (size_t)n_recr_layers_ * MAX_BATCH * cfg_.ssm_n_v_heads);
        alloc_gpu(d_trace_b_,             (size_t)n_recr_layers_ * MAX_BATCH * cfg_.ssm_n_v_heads);
    }

    int max_h_dim = std::max({cfg_.hidden_size, q_dim, v_dim});
    alloc_gpu(d_x_,          (size_t)PREFILL_CHUNK * cfg_.hidden_size);
    alloc_gpu(d_h_,          (size_t)PREFILL_CHUNK * max_h_dim);
    alloc_gpu(d_block_out_,  (size_t)PREFILL_CHUNK * cfg_.hidden_size);
    alloc_gpu(d_qkvz_,       (size_t)PREFILL_CHUNK * (conv_dim + v_dim));
    alloc_gpu(d_z_,          (size_t)PREFILL_CHUNK * v_dim);
    alloc_gpu(d_conv_out_,   (size_t)PREFILL_CHUNK * conv_dim);
    alloc_gpu(d_ba_,         (size_t)PREFILL_CHUNK * (2 * cfg_.ssm_n_v_heads));
    alloc_gpu(d_beta_raw_,   (size_t)PREFILL_CHUNK * cfg_.ssm_n_v_heads);
    alloc_gpu(d_alpha_raw_,  (size_t)PREFILL_CHUNK * cfg_.ssm_n_v_heads);
    alloc_gpu(d_gdn_q_,      (size_t)PREFILL_CHUNK * k_dim);
    alloc_gpu(d_gdn_k_,      (size_t)PREFILL_CHUNK * k_dim);
    alloc_gpu(d_gdn_beta_,   (size_t)PREFILL_CHUNK * cfg_.ssm_n_v_heads);
    alloc_gpu(d_gdn_gate_,   (size_t)PREFILL_CHUNK * cfg_.ssm_n_v_heads);
    alloc_gpu(d_gdn_out_,    (size_t)PREFILL_CHUNK * v_dim);
    alloc_gpu(d_attn_qfull_, (size_t)PREFILL_CHUNK * (2 * q_dim));
    alloc_gpu(d_attn_q_,     (size_t)PREFILL_CHUNK * q_dim);
    alloc_gpu(d_attn_gate_,  (size_t)PREFILL_CHUNK * q_dim);
    alloc_gpu(d_attn_k_,     (size_t)PREFILL_CHUNK * kv_dim);
    alloc_gpu(d_attn_v_,     (size_t)PREFILL_CHUNK * kv_dim);
    alloc_gpu(d_ff_gate_,    (size_t)PREFILL_CHUNK * cfg_.ff_size);
    alloc_gpu(d_ff_up_,      (size_t)PREFILL_CHUNK * cfg_.ff_size);
    int max_q8_k = std::max({cfg_.hidden_size, cfg_.ff_size, q_dim, v_dim});
    alloc_gpu(d_q8_,         (size_t)MAX_BATCH * (max_q8_k / 32));
    alloc_gpu(d_logits_,     (size_t)MAX_BATCH * cfg_.vocab_size);
    alloc_gpu(d_argmax_,     (size_t)MAX_BATCH);
    alloc_gpu(d_draft_out_,  (size_t)MAX_BATCH);
    alloc_gpu(d_pos_,        1);
    alloc_gpu(d_tok_in_,     (size_t)PREFILL_CHUNK);

    CUDA_CHECK(cudaHostAlloc(&h_embd_pin_,   (size_t)PREFILL_CHUNK * cfg_.hidden_size * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_argmax_pin_, (size_t)MAX_BATCH * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pos_pin_,    sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_tok_pin_,    (size_t)PREFILL_CHUNK * sizeof(int32_t), cudaHostAllocDefault));

    size_t vf = 0, vt = 0;
    CUDA_CHECK(cudaMemGetInfo(&vf, &vt));
    std::printf("[qwen35] Loaded %s (%dL: %d DeltaNet + %d GQA | D=%d FF=%d | ctx=%d) in %.2f s | Model VRAM: %.2f GiB | Free VRAM: %.2f / %.2f GiB\n",
                gguf_.get_str("general.name", "Qwen3.5").c_str(),
                cfg_.n_layers, n_recr_layers_, n_full_layers_,
                cfg_.hidden_size, cfg_.ff_size, max_ctx_,
                (now_ms() - t0) / 1000.0,
                vram_bytes_ / (1024.0 * 1024.0 * 1024.0),
                vf / (1024.0 * 1024.0 * 1024.0),
                vt / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    return true;
}

void Qwen35Model::reset_state() {
    int k_dim = cfg_.ssm_n_k_heads * cfg_.ssm_state_size;
    int v_dim = cfg_.ssm_n_v_heads * cfg_.ssm_state_size;
    int conv_dim = 2 * k_dim + v_dim;
    CUDA_CHECK(cudaMemsetAsync(d_gdn_state_, 0, (size_t)n_recr_layers_ * cfg_.ssm_n_v_heads * 128 * 128 * sizeof(float), stream_));
    CUDA_CHECK(cudaMemsetAsync(d_gdn_conv_state_, 0, (size_t)n_recr_layers_ * (cfg_.ssm_conv_k - 1) * conv_dim * sizeof(float), stream_));
}

void Qwen35Model::lookup_embeddings_host(const std::vector<int32_t>& tokens, float* dst) {
    size_t row_bytes = ggml_row_nbytes(ti_tok_embd_->type, cfg_.hidden_size);
    for (size_t i = 0; i < tokens.size(); ++i) {
        int32_t tid = std::max(0, std::min(tokens[i], cfg_.vocab_size - 1));
        dequant_row_host(ti_tok_embd_->type,
                         h_tok_embd_.data() + (size_t)tid * row_bytes,
                         dst + i * cfg_.hidden_size,
                         cfg_.hidden_size);
    }
}

void Qwen35Model::run_layers_body(int M, bool only_last_logits, bool save_trace,
                                  bool compute_logits, bool compute_argmax,
                                  int trace_slot_offset) {
    int D        = cfg_.hidden_size;
    int k_dim    = cfg_.ssm_n_k_heads * cfg_.ssm_state_size;
    int v_dim    = cfg_.ssm_n_v_heads * cfg_.ssm_state_size;
    int conv_dim = 2 * k_dim + v_dim;
    int kv_dim   = cfg_.n_kv_heads * cfg_.head_dim;
    int H_v      = cfg_.ssm_n_v_heads;

    // Use Turing FP16 Tensor Cores (HMMA via cuBLAS) for prefill batches (M > MAX_BATCH),
    // and our zero-overhead BCF SoA __dp4a kernels (CUDA Graph compatible!) for M <= MAX_BATCH!
    const bool use_tc = (M > MAX_BATCH);
    auto lin = [&](const DeviceTensor& W, const float* xf, const block_q8_1* xq, float* y) {
        if (use_tc) q35::linear_forward_tc(W, xf, y, M, stream_);
        else        q35::linear_forward(W, xf, xq, y, M, stream_);
    };

    // Layer 0 initial RMSNorm (+ inline Q8_1 for decode/verify, or FP32 -> d_h_ for Tensor-Core prefill)
    q35::rmsnorm_q8(d_x_, (const float*)layers_[0].attn_norm.ptr,
                    use_tc ? d_h_ : nullptr, use_tc ? nullptr : d_q8_, M, D, cfg_.rms_eps, stream_);

    for (int il = 0; il < cfg_.n_layers; ++il) {
        const auto& L = layers_[il];

        if (L.is_recurrent) {
            int ridx = layer_to_recr_idx_[il];
            float* ssm_state  = d_gdn_state_      + (size_t)ridx * H_v * 128 * 128;
            float* conv_state = d_gdn_conv_state_ + (size_t)ridx * (cfg_.ssm_conv_k - 1) * conv_dim;

            const float* qkv_src = nullptr;
            int qkv_stride = 0;
            const float* z_src = nullptr;
            int z_stride = 0, z_off = 0;

            if (L.wqkv_z.ptr) {
                lin(L.wqkv_z, d_h_, d_q8_, d_qkvz_);
                qkv_src = d_qkvz_; qkv_stride = conv_dim + v_dim;
                z_src   = d_qkvz_; z_stride   = conv_dim + v_dim; z_off = conv_dim;
            } else {
                lin(L.wqkv,      d_h_, d_q8_, d_qkvz_);
                lin(L.wqkv_gate, d_h_, d_q8_, d_z_);
                qkv_src = d_qkvz_; qkv_stride = conv_dim;
                z_src   = d_z_;    z_stride   = v_dim; z_off = 0;
            }

            if (L.ssm_beta_alpha.ptr) {
                lin(L.ssm_beta_alpha, d_h_, d_q8_, d_ba_);
            } else {
                lin(L.ssm_beta,  d_h_, d_q8_, d_beta_raw_);
                lin(L.ssm_alpha, d_h_, d_q8_, d_alpha_raw_);
            }

            if (save_trace && d_trace_qkv_pre_) {
                float* dst_pre = d_trace_qkv_pre_ + ((size_t)ridx * MAX_BATCH + trace_slot_offset) * conv_dim;
                if (qkv_stride == conv_dim) {
                    CUDA_CHECK(cudaMemcpyAsync(dst_pre, qkv_src, (size_t)M * conv_dim * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream_));
                } else {
                    CUDA_CHECK(cudaMemcpy2DAsync(dst_pre, conv_dim * sizeof(float),
                                                 qkv_src, qkv_stride * sizeof(float),
                                                 conv_dim * sizeof(float), (size_t)M,
                                                 cudaMemcpyDeviceToDevice, stream_));
                }
            }

            q35::gdn_conv1d_silu(qkv_src, qkv_stride, (const float*)L.ssm_conv1d.ptr,
                                 conv_state, d_conv_out_, M, conv_dim, cfg_.ssm_conv_k, stream_);

            q35::gdn_prep_qk_bg(d_conv_out_, conv_dim,
                                L.ssm_beta_alpha.ptr ? d_ba_ : d_beta_raw_,
                                L.ssm_beta_alpha.ptr ? nullptr : d_alpha_raw_,
                                (const float*)L.ssm_dt.ptr, (const float*)L.ssm_a.ptr,
                                d_gdn_q_, d_gdn_k_, d_gdn_beta_, d_gdn_gate_,
                                M, cfg_.ssm_n_k_heads, H_v, cfg_.ssm_state_size, cfg_.rms_eps, stream_);

            if (save_trace && d_trace_q_) {
                size_t base_m = (size_t)ridx * MAX_BATCH + trace_slot_offset;
                CUDA_CHECK(cudaMemcpyAsync(d_trace_q_ + base_m * k_dim,    d_gdn_q_,    (size_t)M * k_dim * sizeof(float),    cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_trace_k_ + base_m * k_dim,    d_gdn_k_,    (size_t)M * k_dim * sizeof(float),    cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_trace_v_ + base_m * conv_dim, d_conv_out_, (size_t)M * conv_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_trace_g_ + base_m * H_v,      d_gdn_gate_, (size_t)M * H_v * sizeof(float),      cudaMemcpyDeviceToDevice, stream_));
                CUDA_CHECK(cudaMemcpyAsync(d_trace_b_ + base_m * H_v,      d_gdn_beta_, (size_t)M * H_v * sizeof(float),      cudaMemcpyDeviceToDevice, stream_));
            }

            q35::gdn_recurrent_step(d_gdn_q_, d_gdn_k_, d_conv_out_, conv_dim, 2 * k_dim,
                                    d_gdn_gate_, d_gdn_beta_, ssm_state, d_gdn_out_,
                                    M, cfg_.ssm_n_k_heads, H_v, cfg_.ssm_state_size, stream_);

            // Qwen3.5 SiLU(z) gated RMSNorm -> d_h_ (TC prefill) or inline Q8_1 d_q8_ (decode/verify)
            q35::gdn_norm_silu_gate_q8(d_gdn_out_, (const float*)L.ssm_norm.ptr, z_src, z_stride, z_off,
                                       use_tc ? d_h_ : nullptr, use_tc ? nullptr : d_q8_,
                                       M, H_v, cfg_.ssm_state_size, cfg_.rms_eps, stream_);
            lin(L.ssm_out, d_h_, d_q8_, d_block_out_);
        } else {
            int fidx = layer_to_full_idx_[il];
            int8_t* kc = d_k_cache_i8_ + (size_t)fidx * max_ctx_ * kv_dim;
            half*   ks = d_k_scale_    + (size_t)fidx * max_ctx_ * cfg_.n_kv_heads;
            int8_t* vc = d_v_cache_i8_ + (size_t)fidx * max_ctx_ * kv_dim;
            half*   vs = d_v_scale_    + (size_t)fidx * max_ctx_ * cfg_.n_kv_heads;

            lin(L.wq, d_h_, d_q8_, d_attn_qfull_);
            lin(L.wk, d_h_, d_q8_, d_attn_k_);
            lin(L.wv, d_h_, d_q8_, d_attn_v_);

            q35::attn_q_split_norm_rope(d_attn_qfull_, (const float*)L.attn_q_norm.ptr,
                                        d_attn_q_, d_attn_gate_, M, d_pos_,
                                        cfg_.n_heads, cfg_.head_dim, cfg_.rope_dims,
                                        cfg_.rope_theta, cfg_.rms_eps, stream_);
            q35::attn_kv_norm_rope_store_i8(d_attn_k_, d_attn_v_, (const float*)L.attn_k_norm.ptr,
                                            kc, ks, vc, vs, M, d_pos_,
                                            cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_dims,
                                            cfg_.rope_theta, cfg_.rms_eps, stream_);
            // 4-Warp Shared-KV INT8 GQA + sigmoid output gate -> d_h_ (TC) or inline Q8_1 (decode)
            q35::attn_gqa_gated_i8_q8(d_attn_q_, kc, ks, vc, vs, d_attn_gate_,
                                      use_tc ? d_h_ : nullptr, use_tc ? nullptr : d_q8_,
                                      M, d_pos_, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim, stream_);
            lin(L.wo, d_h_, d_q8_, d_block_out_);
        }

        // Fused Attn Residual Add + Post-Attn RMSNorm
        q35::add_rmsnorm_q8(d_x_, d_block_out_, (const float*)L.attn_post_norm.ptr,
                            use_tc ? d_h_ : nullptr, use_tc ? nullptr : d_q8_, M, D, cfg_.rms_eps, stream_);

        // Dense SwiGLU FFN
        lin(L.ffn_gate, d_h_, d_q8_, d_ff_gate_);
        lin(L.ffn_up,   d_h_, d_q8_, d_ff_up_);
        if (use_tc) {
            q35::silu_mul_f32(d_ff_gate_, d_ff_up_, d_ff_gate_, M, cfg_.ff_size, stream_);
            q35::linear_forward_tc(L.ffn_down, d_ff_gate_, d_block_out_, M, stream_);
        } else {
            q35::silu_mul_q8(d_ff_gate_, d_ff_up_, d_q8_, M, cfg_.ff_size, stream_);
            q35::linear_forward(L.ffn_down, nullptr, d_q8_, d_block_out_, M, stream_);
        }

        // Fused FFN Residual Add + Next Layer's Attn RMSNorm (or Final Output Norm!)
        if (il + 1 < cfg_.n_layers) {
            q35::add_rmsnorm_q8(d_x_, d_block_out_, (const float*)layers_[il + 1].attn_norm.ptr,
                                use_tc ? d_h_ : nullptr, use_tc ? nullptr : d_q8_, M, D, cfg_.rms_eps, stream_);
        } else if (compute_logits) {
            if (only_last_logits && M > 1) {
                q35::add_inplace(d_x_, d_block_out_, M * D, stream_);
                q35::rmsnorm_q8(d_x_ + (size_t)(M - 1) * D, (const float*)output_norm_.ptr,
                                nullptr, d_q8_, 1, D, cfg_.rms_eps, stream_);
            } else {
                q35::add_rmsnorm_q8(d_x_, d_block_out_, (const float*)output_norm_.ptr,
                                    nullptr, d_q8_, M, D, cfg_.rms_eps, stream_);
            }
        } else {
            q35::add_inplace(d_x_, d_block_out_, M * D, stream_);
        }
    }

    if (compute_logits) {
        int m_out = (only_last_logits && M > 1) ? 1 : M;
        q35::linear_forward(output_w_, nullptr, d_q8_, d_logits_, m_out, stream_);
        if (compute_argmax) {
            q35::argmax_f32(d_logits_, d_argmax_, m_out, cfg_.vocab_size, stream_);
        }
    }
}

void Qwen35Model::forward(const std::vector<int32_t>& tokens, int pos_start,
                          bool only_last_logits, bool save_replay_trace,
                          bool compute_logits, bool compute_argmax) {
    int M = (int)tokens.size();
    // Wait for any previous chunk's H2D copy of h_pos_pin_ / h_embd_pin_ / h_tok_pin_ before overwriting!
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    *h_pos_pin_ = pos_start;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pos_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (keep_embd_on_gpu_) {
        for (int i = 0; i < M; ++i) h_tok_pin_[i] = tokens[i];
        CUDA_CHECK(cudaMemcpyAsync(d_tok_in_, h_tok_pin_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        q35::embed_lookup_gpu(d_tok_embd_, d_tok_in_, d_x_, M, stream_);
    } else {
        lookup_embeddings_host(tokens, h_embd_pin_);
        CUDA_CHECK(cudaMemcpyAsync(d_x_, h_embd_pin_, (size_t)M * cfg_.hidden_size * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    run_layers_body(M, only_last_logits, save_replay_trace, compute_logits, compute_argmax, 0);
}

int32_t Qwen35Model::decode_one_graph(int32_t token, int pos, bool use_graph) {
    *h_pos_pin_ = pos;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pos_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    if (keep_embd_on_gpu_) {
        h_tok_pin_[0] = token;
        CUDA_CHECK(cudaMemcpyAsync(d_tok_in_, h_tok_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    } else {
        std::vector<int32_t> one = {token};
        lookup_embeddings_host(one, h_embd_pin_);
        CUDA_CHECK(cudaMemcpyAsync(d_x_, h_embd_pin_, (size_t)cfg_.hidden_size * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    if (!use_graph) {
        if (keep_embd_on_gpu_) q35::embed_lookup_gpu(d_tok_embd_, d_tok_in_, d_x_, 1, stream_);
        run_layers_body(1, true, false, true, true, 0);
    } else {
        if (!graph_m1_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            if (keep_embd_on_gpu_) q35::embed_lookup_gpu(d_tok_embd_, d_tok_in_, d_x_, 1, stream_);
            run_layers_body(1, true, false, true, true, 0);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&graph_m1_, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        CUDA_CHECK(cudaGraphLaunch(graph_m1_, stream_));
    }

    CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return h_argmax_pin_[0];
}

void Qwen35Model::draft_k_tokens(int32_t anchor_token, int pos, int K,
                                 std::vector<int32_t>& out_drafts, bool use_graph) {
    *h_pos_pin_   = pos;
    h_tok_pin_[0] = anchor_token;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_,    h_pos_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_in_, h_tok_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    auto record_body = [&]() {
        snapshot_states();
        for (int d = 0; d < K; ++d) {
            q35::embed_lookup_gpu(d_tok_embd_, d_tok_in_, d_x_, 1, stream_);
            run_layers_body(1, true, /*save_trace=*/true, /*compute_logits=*/true, /*compute_argmax=*/true, /*trace_slot_offset=*/d);
            // Feed drafted token directly on GPU into next draft step AND output slot d — ZERO host sync!
            CUDA_CHECK(cudaMemcpyAsync(d_tok_in_,        d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_draft_out_ + d, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream_));
            q35::increment_pos_gpu(d_pos_, 1, stream_);
        }
    };

    if (!use_graph) {
        record_body();
    } else {
        if (!graph_draft_ || graph_draft_k_ != K) {
            if (graph_draft_) { cudaGraphExecDestroy(graph_draft_); graph_draft_ = nullptr; }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            record_body();
            CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&graph_draft_, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            graph_draft_k_ = K;
        }
        CUDA_CHECK(cudaGraphLaunch(graph_draft_, stream_));
    }

    CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_draft_out_, (size_t)K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    out_drafts.assign(h_argmax_pin_, h_argmax_pin_ + K);
}

void Qwen35Model::advance_state_one(int32_t token, int pos) {
    std::vector<int32_t> one = {token};
    forward(one, pos, /*only_last_logits=*/true, /*save_replay_trace=*/false,
            /*compute_logits=*/false, /*compute_argmax=*/false);
}

void Qwen35Model::verify_batch(const std::vector<int32_t>& tokens, int pos_start,
                               std::vector<int32_t>& out_argmax, bool use_graph) {
    int M = (int)tokens.size();
    *h_pos_pin_ = pos_start;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_, h_pos_pin_, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (keep_embd_on_gpu_) {
        for (int i = 0; i < M; ++i) h_tok_pin_[i] = tokens[i];
        CUDA_CHECK(cudaMemcpyAsync(d_tok_in_, h_tok_pin_, (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    } else {
        lookup_embeddings_host(tokens, h_embd_pin_);
        CUDA_CHECK(cudaMemcpyAsync(d_x_, h_embd_pin_, (size_t)M * cfg_.hidden_size * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    auto record_body = [&]() {
        snapshot_states();
        if (keep_embd_on_gpu_) q35::embed_lookup_gpu(d_tok_embd_, d_tok_in_, d_x_, M, stream_);
        run_layers_body(M, /*only_last_logits=*/false, /*save_trace=*/true,
                        /*compute_logits=*/true, /*compute_argmax=*/true, 0);
    };

    if (!use_graph) {
        record_body();
    } else {
        if (!graph_verify_ || graph_verify_m_ != M) {
            if (graph_verify_) { cudaGraphExecDestroy(graph_verify_); graph_verify_ = nullptr; }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
            record_body();
            CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&graph_verify_, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            graph_verify_m_ = M;
        }
        CUDA_CHECK(cudaGraphLaunch(graph_verify_, stream_));
    }

    CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    out_argmax.assign(h_argmax_pin_, h_argmax_pin_ + M);
}

void Qwen35Model::snapshot_states() {
    if (!d_gdn_state_snap_) return;
    int k_dim    = cfg_.ssm_n_k_heads * cfg_.ssm_state_size;
    int v_dim    = cfg_.ssm_n_v_heads * cfg_.ssm_state_size;
    int conv_dim = 2 * k_dim + v_dim;
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_state_snap_, d_gdn_state_,
                               (size_t)n_recr_layers_ * cfg_.ssm_n_v_heads * 128 * 128 * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state_snap_, d_gdn_conv_state_,
                               (size_t)n_recr_layers_ * (cfg_.ssm_conv_k - 1) * conv_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
}

void Qwen35Model::restore_and_replay_states(int n_accept) {
    if (!d_gdn_state_snap_) return;
    int k_dim    = cfg_.ssm_n_k_heads * cfg_.ssm_state_size;
    int v_dim    = cfg_.ssm_n_v_heads * cfg_.ssm_state_size;
    int conv_dim = 2 * k_dim + v_dim;
    int H_v      = cfg_.ssm_n_v_heads;

    CUDA_CHECK(cudaMemcpyAsync(d_gdn_state_, d_gdn_state_snap_,
                               (size_t)n_recr_layers_ * H_v * 128 * 128 * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state_, d_gdn_conv_state_snap_,
                               (size_t)n_recr_layers_ * (cfg_.ssm_conv_k - 1) * conv_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream_));
    if (n_accept <= 0) return;

    for (int il = 0; il < cfg_.n_layers; ++il) {
        if (!layers_[il].is_recurrent) continue;
        int ridx = layer_to_recr_idx_[il];
        float* ssm_state  = d_gdn_state_      + (size_t)ridx * H_v * 128 * 128;
        float* conv_state = d_gdn_conv_state_ + (size_t)ridx * (cfg_.ssm_conv_k - 1) * conv_dim;

        q35::gdn_conv1d_silu(
            d_trace_qkv_pre_ + (size_t)ridx * MAX_BATCH * conv_dim, conv_dim,
            (const float*)layers_[il].ssm_conv1d.ptr, conv_state, d_conv_out_,
            n_accept, conv_dim, cfg_.ssm_conv_k, stream_);

        q35::gdn_recurrent_step(
            d_trace_q_ + (size_t)ridx * MAX_BATCH * k_dim,
            d_trace_k_ + (size_t)ridx * MAX_BATCH * k_dim,
            d_trace_v_ + (size_t)ridx * MAX_BATCH * conv_dim, conv_dim, 2 * k_dim,
            d_trace_g_ + (size_t)ridx * MAX_BATCH * H_v,
            d_trace_b_ + (size_t)ridx * MAX_BATCH * H_v,
            ssm_state, d_gdn_out_,
            n_accept, cfg_.ssm_n_k_heads, H_v, cfg_.ssm_state_size, stream_);
    }
}

std::vector<int32_t> Qwen35Model::generate_solo(const std::vector<int32_t>& prompt_tokens,
                                                const Qwen35GenOptions& opts,
                                                Qwen35GenStats& stats) {
    stats = Qwen35GenStats{};
    stats.prompt_tokens = (int)prompt_tokens.size();
    reset_state();

    std::mt19937 rng(42);
    std::vector<float> h_logits;
    if (opts.temperature > 1e-5f) h_logits.resize(cfg_.vocab_size);

    // 1. PREFILL (chunked by PREFILL_CHUNK = 256 using Turing FP16 Tensor Cores!)
    double t_pf0 = now_ms();
    int pos = 0, n_prompt = (int)prompt_tokens.size();
    while (pos < n_prompt) {
        int chunk = std::min(PREFILL_CHUNK, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        std::vector<int32_t> sub(prompt_tokens.begin() + pos, prompt_tokens.begin() + pos + chunk);
        forward(sub, pos, /*only_last_logits=*/true, /*save_replay_trace=*/false,
                /*compute_logits=*/is_last, /*compute_argmax=*/is_last && opts.temperature <= 1e-5f);
        pos += chunk;
    }
    int32_t next_tok = 0;
    if (opts.temperature <= 1e-5f) {
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        next_tok = h_argmax_pin_[0];
    } else {
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits_, (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        next_tok = sample_logits_host(h_logits.data(), cfg_.vocab_size, opts.temperature, opts.top_k, opts.top_p, rng);
    }
    stats.prefill_ms = now_ms() - t_pf0;

    // 2. DECODE (CUDA Graph accelerated!)
    double t_dec0 = now_ms();
    std::vector<int32_t> generated;
    generated.reserve(opts.max_tokens);

    auto emit = [&](int32_t t) -> bool {
        if (t == tok_.eos_id() || t == tok_.im_end_id() || t == 248044) return false;
        generated.push_back(t);
        if (opts.stream_stdout) {
            std::string s = tok_.decode_token(t);
            std::fwrite(s.data(), 1, s.size(), stdout);
            std::fflush(stdout);
        }
        return true;
    };

    if (!emit(next_tok)) {
        stats.decode_ms = now_ms() - t_dec0;
        stats.gen_tokens = (int)generated.size();
        return generated;
    }

    while ((int)generated.size() < opts.max_tokens && pos + 2 < max_ctx_) {
        if (opts.temperature <= 1e-5f) {
            next_tok = decode_one_graph(next_tok, pos, opts.use_graphs);
        } else {
            std::vector<int32_t> one = {next_tok};
            forward(one, pos, true, false, true, false);
            CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits_, (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            next_tok = sample_logits_host(h_logits.data(), cfg_.vocab_size, opts.temperature, opts.top_k, opts.top_p, rng);
        }
        pos++;
        if (!emit(next_tok)) break;
    }

    stats.decode_ms = now_ms() - t_dec0;
    stats.gen_tokens = (int)generated.size();
    return generated;
}

std::vector<int32_t> Qwen35Model::generate_speculative(Qwen35Model& draft,
                                                       const std::vector<int32_t>& prompt_tokens,
                                                       const Qwen35GenOptions& opts,
                                                       Qwen35GenStats& stats) {
    stats = Qwen35GenStats{};
    stats.prompt_tokens = (int)prompt_tokens.size();
    reset_state();
    draft.reset_state();

    // 1. PREFILL BOTH Target (9B) and Draft (0.8B) using Turing FP16 Tensor Cores!
    double t_pf0 = now_ms();
    int pos = 0, n_prompt = (int)prompt_tokens.size();
    while (pos < n_prompt) {
        int chunk = std::min(PREFILL_CHUNK, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        std::vector<int32_t> sub(prompt_tokens.begin() + pos, prompt_tokens.begin() + pos + chunk);
        forward(sub, pos, /*only_last_logits=*/true, false, /*compute_logits=*/is_last, /*compute_argmax=*/is_last);
        draft.forward(sub, pos, /*only_last_logits=*/true, false, /*compute_logits=*/false, false);
        pos += chunk;
    }
    CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    CUDA_CHECK(cudaStreamSynchronize(draft.stream_));
    int32_t next_tok = h_argmax_pin_[0];
    stats.prefill_ms = now_ms() - t_pf0;

    // 2. ZERO-SYNC SPECULATIVE DECODE LOOP (100% BIT-EXACT LOSSLESS!)
    double t_dec0 = now_ms();
    std::vector<int32_t> generated;
    generated.reserve(opts.max_tokens);

    auto emit = [&](int32_t t) -> bool {
        if (t == tok_.eos_id() || t == tok_.im_end_id() || t == 248044) return false;
        generated.push_back(t);
        if (opts.stream_stdout) {
            std::string s = tok_.decode_token(t);
            std::fwrite(s.data(), 1, s.size(), stdout);
            std::fflush(stdout);
        }
        return true;
    };

    if (!emit(next_tok)) {
        stats.decode_ms = now_ms() - t_dec0;
        stats.gen_tokens = (int)generated.size();
        return generated;
    }

    int K = std::max(1, std::min(MAX_BATCH - 1, opts.draft_k));
    std::vector<int32_t> drafted;
    std::vector<int32_t> verify_toks;
    std::vector<int32_t> target_argmax;

    while ((int)generated.size() < opts.max_tokens && pos + K + 2 < max_ctx_) {
        // (a) Draft K tokens on 0.8B in ONE single CUDA Graph launch (zero inter-token host sync!)
        draft.draft_k_tokens(next_tok, pos, K, drafted, opts.use_graphs);

        // (b) Verify ALL (K + 1) tokens on 9B in ONE single CUDA Graph launch (TILE_M=8 unpack-once!)
        verify_toks.clear();
        verify_toks.reserve(K + 1);
        verify_toks.push_back(next_tok);
        for (int32_t dt : drafted) verify_toks.push_back(dt);

        verify_batch(verify_toks, pos, target_argmax, opts.use_graphs);

        // (c) Exact greedy prefix match
        int n_accept = 0;
        for (int d = 0; d < K; ++d) {
            if (target_argmax[d] == drafted[d]) n_accept++;
            else break;
        }
        stats.spec_steps++;
        stats.spec_drafted  += K;
        stats.spec_accepted += n_accept;

        int32_t bonus_tok = target_argmax[n_accept];

        bool stopped = false;
        for (int d = 0; d < n_accept; ++d) {
            if ((int)generated.size() >= opts.max_tokens) { stopped = true; break; }
            if (!emit(drafted[d])) { stopped = true; break; }
        }
        if (!stopped && (int)generated.size() < opts.max_tokens) {
            if (!emit(bonus_tok)) stopped = true;
        }
        if (stopped) break;

        int committed = n_accept + 1;
        // (d) Exact < 0.2 ms DeltaNet rollback for Target (9B)
        if (committed < K + 1) {
            restore_and_replay_states(committed);
        }
        // (e) Exact < 0.1 ms DeltaNet sync for Draft (0.8B)
        if (committed < K) {
            draft.restore_and_replay_states(committed);
        } else if (committed == K + 1) {
            // All K drafts accepted! Advance 0.8B state by the final accepted draft token at pos + K
            draft.advance_state_one(drafted[K - 1], pos + K);
        }

        pos += committed;
        next_tok = bonus_tok;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    CUDA_CHECK(cudaStreamSynchronize(draft.stream_));
    stats.decode_ms = now_ms() - t_dec0;
    stats.gen_tokens = (int)generated.size();
    return generated;
}
