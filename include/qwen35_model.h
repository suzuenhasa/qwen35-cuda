#pragma once
#include "gguf.h"
#include "tokenizer.h"
#include "kernels.cuh"
#include <vector>
#include <string>
#include <cstdint>

using Qwen35Tokenizer = Qwen4Tokenizer;

struct Qwen35Config {
    int   n_layers       = 32;
    int   hidden_size    = 4096;
    int   ff_size        = 12288;
    int   vocab_size     = 248320;
    float rms_eps        = 1e-6f;

    // Full Gated Attention (every 4th layer)
    int   n_heads        = 16;
    int   n_kv_heads     = 4;
    int   head_dim       = 256;
    int   rope_dims      = 64;
    float rope_theta     = 10000000.0f;

    // Gated DeltaNet (75% of layers)
    int   ssm_conv_k     = 4;
    int   ssm_state_size = 128;
    int   ssm_n_k_heads  = 16;
    int   ssm_n_v_heads  = 32;
    int   ssm_inner_size = 4096;

    bool  tie_embeddings = false;
    std::vector<bool> is_recurrent;
};

struct Qwen35LayerWeights {
    bool is_recurrent = true;

    DeviceTensor attn_norm;
    DeviceTensor attn_post_norm;

    // Gated DeltaNet
    DeviceTensor wqkv_z;         // fused optional
    DeviceTensor wqkv;           // separate
    DeviceTensor wqkv_gate;      // separate
    DeviceTensor ssm_conv1d;
    DeviceTensor ssm_dt;
    DeviceTensor ssm_a;
    DeviceTensor ssm_beta_alpha; // fused optional
    DeviceTensor ssm_beta;       // separate
    DeviceTensor ssm_alpha;      // separate
    DeviceTensor ssm_norm;
    DeviceTensor ssm_out;

    // Full Gated Attention
    DeviceTensor wq;
    DeviceTensor wk;
    DeviceTensor wv;
    DeviceTensor wo;
    DeviceTensor attn_q_norm;
    DeviceTensor attn_k_norm;

    // Dense SwiGLU FFN
    DeviceTensor ffn_gate;
    DeviceTensor ffn_up;
    DeviceTensor ffn_down;
};

struct Qwen35GenOptions {
    int   max_tokens    = 128;
    float temperature   = 0.0f;
    float top_p         = 0.95f;
    int   top_k         = 20;
    int   draft_k       = 5;
    bool  use_graphs    = true;
    bool  stream_stdout = true;
};

struct Qwen35GenStats {
    int    prompt_tokens = 0;
    int    gen_tokens    = 0;
    double prefill_ms    = 0.0;
    double decode_ms     = 0.0;
    int    spec_steps    = 0;
    int    spec_drafted  = 0;
    int    spec_accepted = 0;
};

class Qwen35Model {
public:
    Qwen35Model() = default;
    ~Qwen35Model();

    // keep_embd_on_gpu: true for small/tied draft (0.8B -> zero-sync GPU lookup!),
    //                   false for large untied target (9B -> saves ~550 MiB VRAM!).
    bool load(const std::string& gguf_path,
              int  max_ctx = 8192,
              bool keep_embd_on_gpu = false,
              bool alloc_rollback   = true);

    void reset_state();

    // Standard forward pass for M tokens (M <= MAX_BATCH).
    // Writes logits into d_logits_out (if non-null) and optionally runs GPU argmax into d_argmax_.
    void forward(const std::vector<int32_t>& tokens,
                 int  pos_start,
                 bool only_last_logits,
                 bool save_replay_trace,
                 bool compute_logits,
                 bool compute_argmax = false);

    // CUDA-Graph accelerated single-token decode (M = 1, greedy)
    int32_t decode_one_graph(int32_t token, int pos, bool use_graph = true);

    // Zero-sync multi-step CUDA-Graph draft loop (for GPU-resident tied 0.8B drafter!):
    // Runs K draft steps starting from `anchor_token` at `pos`, saving exact DeltaNet replay trace!
    void draft_k_tokens(int32_t anchor_token, int pos, int K,
                        std::vector<int32_t>& out_drafts, bool use_graph = true);

    // Advance state by 1 token without computing LM head (when all K drafts accepted!)
    void advance_state_one(int32_t token, int pos);

    // CUDA-Graph accelerated batched verify (M = K + 1 tokens, save_trace=true, computes all M argmaxes!)
    void verify_batch(const std::vector<int32_t>& tokens, int pos_start,
                      std::vector<int32_t>& out_argmax, bool use_graph = true);

    // Exact < 0.2 ms DeltaNet state snapshot & trace replay rollback
    void snapshot_states();
    void restore_and_replay_states(int n_accept);

    // Solo generation (with CUDA Graphs!)
    std::vector<int32_t> generate_solo(const std::vector<int32_t>& prompt_tokens,
                                       const Qwen35GenOptions& opts,
                                       Qwen35GenStats& stats);

    // Lossless Speculative Decoding: Target (this) + Draft (e.g., 0.8B) BOTH in 8 GB VRAM!
    std::vector<int32_t> generate_speculative(Qwen35Model& draft,
                                              const std::vector<int32_t>& prompt_tokens,
                                              const Qwen35GenOptions& opts,
                                              Qwen35GenStats& stats);

    const Qwen35Config&    config()    const { return cfg_; }
    const Qwen35Tokenizer& tokenizer() const { return tok_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int    max_ctx()    const { return max_ctx_; }

private:
    GGUFFile       gguf_;
    Qwen35Config   cfg_;
    Qwen35Tokenizer tok_; // alias to Qwen4Tokenizer (exact same GPT-2 BPE + ChatML!)

    int  max_ctx_          = 8192;
    bool keep_embd_on_gpu_ = false;
    static constexpr int MAX_BATCH     = 8;   // Speculative verify / rollback trace / logits batch
    static constexpr int PREFILL_CHUNK = 512; // Turing FP16 Tensor-Core chunked prefill batch!

    cudaStream_t stream_ = nullptr;

    // Embeddings (either GPU DeviceTensor or Host RAM vector!)
    const GGUFTensorInfo* ti_tok_embd_ = nullptr;
    std::vector<uint8_t>  h_tok_embd_;
    DeviceTensor          d_tok_embd_;

    DeviceTensor output_norm_;
    DeviceTensor output_w_;
    std::vector<Qwen35LayerWeights> layers_;
    std::vector<void*> gpu_allocs_;
    size_t vram_bytes_ = 0;

    // Recurrent & INT8 KV State
    int n_recr_layers_ = 0;
    int n_full_layers_ = 0;
    std::vector<int> layer_to_recr_idx_;
    std::vector<int> layer_to_full_idx_;

    float*  d_gdn_state_      = nullptr; // [n_recr, H_v, 128, 128]
    float*  d_gdn_conv_state_ = nullptr; // [n_recr, 3, conv_dim]
    int8_t* d_k_cache_i8_     = nullptr; // [n_full, max_ctx, H_kv, 256]
    half*   d_k_scale_        = nullptr; // [n_full, max_ctx, H_kv]
    int8_t* d_v_cache_i8_     = nullptr; // [n_full, max_ctx, H_kv, 256]
    half*   d_v_scale_        = nullptr; // [n_full, max_ctx, H_kv]

    // Rollback snapshot + trace buffers (for < 0.2 ms speculative rollback)
    float* d_gdn_state_snap_      = nullptr;
    float* d_gdn_conv_state_snap_ = nullptr;
    float* d_trace_qkv_pre_       = nullptr; // [n_recr, MAX_BATCH, conv_dim]
    float* d_trace_q_             = nullptr; // [n_recr, MAX_BATCH, k_dim]
    float* d_trace_k_             = nullptr; // [n_recr, MAX_BATCH, k_dim]
    float* d_trace_v_             = nullptr; // [n_recr, MAX_BATCH, conv_dim]
    float* d_trace_g_             = nullptr; // [n_recr, MAX_BATCH, H_v]
    float* d_trace_b_             = nullptr; // [n_recr, MAX_BATCH, H_v]

    // Activation scratch buffers
    float*      d_x_         = nullptr; // [MAX_BATCH, D]
    float*      d_h_         = nullptr; // [MAX_BATCH, D]
    float*      d_block_out_ = nullptr; // [MAX_BATCH, D]
    float*      d_qkvz_      = nullptr; // [MAX_BATCH, conv_dim + v_dim]
    float*      d_z_         = nullptr; // [MAX_BATCH, v_dim]
    float*      d_conv_out_  = nullptr; // [MAX_BATCH, conv_dim]
    float*      d_ba_        = nullptr; // [MAX_BATCH, 2 * H_v]
    float*      d_beta_raw_  = nullptr; // [MAX_BATCH, H_v]
    float*      d_alpha_raw_ = nullptr; // [MAX_BATCH, H_v]
    float*      d_gdn_q_     = nullptr; // [MAX_BATCH, k_dim]
    float*      d_gdn_k_     = nullptr; // [MAX_BATCH, k_dim]
    float*      d_gdn_beta_  = nullptr; // [MAX_BATCH, H_v]
    float*      d_gdn_gate_  = nullptr; // [MAX_BATCH, H_v]
    float*      d_gdn_out_   = nullptr; // [MAX_BATCH, v_dim]
    float*      d_attn_qfull_= nullptr; // [MAX_BATCH, 2 * H * HD]
    float*      d_attn_q_    = nullptr; // [MAX_BATCH, H * HD]
    float*      d_attn_gate_ = nullptr; // [MAX_BATCH, H * HD]
    float*      d_attn_k_    = nullptr; // [MAX_BATCH, H_kv * HD]
    float*      d_attn_v_    = nullptr; // [MAX_BATCH, H_kv * HD]
    float*      d_ff_gate_   = nullptr; // [MAX_BATCH, ff_size]
    float*      d_ff_up_     = nullptr; // [MAX_BATCH, ff_size]
    block_q8_1* d_q8_        = nullptr; // [MAX_BATCH, max(D, ff_size, H*HD, v_dim) / 32]
    float*      d_logits_    = nullptr; // [MAX_BATCH, vocab_size]
    int32_t*    d_argmax_    = nullptr; // [MAX_BATCH]
    int32_t*    d_draft_out_ = nullptr; // [MAX_BATCH]
    int32_t*    d_pos_       = nullptr; // [1] device-resident pos for CUDA Graph replay!
    int32_t*    d_tok_in_    = nullptr; // [MAX_BATCH] device-resident token id for GPU embed lookup

    // Pinned host transfer buffers
    float*   h_embd_pin_   = nullptr;
    int32_t* h_argmax_pin_ = nullptr;
    int32_t* h_pos_pin_    = nullptr;
    int32_t* h_tok_pin_    = nullptr;

    // Captured CUDA Graphs (100% zero host-launch overhead!)
    cudaGraphExec_t graph_m1_       = nullptr;
    cudaGraphExec_t graph_verify_   = nullptr;
    int             graph_verify_m_ = 0;
    cudaGraphExec_t graph_draft_    = nullptr;
    int             graph_draft_k_  = 0;

    DeviceTensor upload_tensor(const std::string& name, bool required = true);
    void lookup_embeddings_host(const std::vector<int32_t>& tokens, float* dst);
    void run_layers_body(int M, bool only_last_logits, bool save_trace, bool compute_logits, bool compute_argmax, int trace_slot_offset = 0);
};
