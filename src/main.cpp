#include "qwen35_model.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <iostream>
#include <sstream>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>

static void print_usage(const char* prog) {
    std::printf(
        "qwen35-cuda — Zero-Python All-in-VRAM Turing CUDA + Speculative Engine for Qwen3.5 (9B + 0.8B)\n"
        "Usage: %s --model <target.gguf> [options]\n"
        "Options:\n"
        "  --model <path>       Target GGUF (e.g. Qwen3.5-9B-Q4_K_M.gguf)\n"
        "  --draft <path>       Optional Draft GGUF (e.g. Qwen3.5-0.8B-Q4_K_M.gguf) for 100%% lossless speculative decode!\n"
        "  --prompt <text>      Single prompt completion\n"
        "  --raw                Skip ChatML formatting\n"
        "  --think              Enable <think> reasoning\n"
        "  --chat               Interactive multi-turn CLI chat\n"
        "  --serve <port>       OpenAI-compatible HTTP server (/v1/chat/completions)\n"
        "  --bench              Run full solo RTX 2070 benchmark suite (9B Solo vs 9B+0.8B Speculative + Parity!)\n"
        "  --max-tokens <N>     Max generated tokens (default: 128)\n"
        "  --max-ctx <N>        Max context length (default: 8192)\n"
        "  --draft-k <1..7>     Draft tokens per speculative step (default: 5)\n"
        "  --temp <T>           Sampling temperature (default: 0.0 greedy)\n"
        "  --no-graphs          Disable CUDA Graph capture (for A/B testing)\n",
        prog);
}

static void print_stats(const Qwen35GenStats& st, const char* label) {
    double pf_tps  = st.prefill_ms > 0 ? (1000.0 * st.prompt_tokens / st.prefill_ms) : 0.0;
    double dec_tps = st.decode_ms  > 0 ? (1000.0 * st.gen_tokens    / st.decode_ms)  : 0.0;
    std::printf("\n[%s] Prefill: %d tok in %.1f ms (%.1f tok/s) | Decode: %d tok in %.1f ms (%.2f tok/s)\n",
                label, st.prompt_tokens, st.prefill_ms, pf_tps, st.gen_tokens, st.decode_ms, dec_tps);
    if (st.spec_steps > 0) {
        double mean_acc = 1.0 + (double)st.spec_accepted / (double)st.spec_steps;
        double acc_pct  = st.spec_drafted > 0 ? (100.0 * st.spec_accepted / st.spec_drafted) : 0.0;
        std::printf("[%s] Speculative: %d steps | %d/%d drafts accepted (%.1f%%) | mean %.2f tok/step\n",
                    label, st.spec_steps, st.spec_accepted, st.spec_drafted, acc_pct, mean_acc);
    }
    std::fflush(stdout);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if ((unsigned char)c >= 0x20) out.push_back(c);
    }
    return out;
}

static std::string extract_json_field(const std::string& body, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t p = body.rfind(needle);
    if (p == std::string::npos) return "";
    p = body.find(':', p + needle.size());
    if (p == std::string::npos) return "";
    p = body.find('"', p + 1);
    if (p == std::string::npos) return "";
    p++;
    std::string res;
    while (p < body.size()) {
        if (body[p] == '\\' && p + 1 < body.size()) {
            char nx = body[p + 1];
            if (nx == 'n') res.push_back('\n');
            else if (nx == 't') res.push_back('\t');
            else res.push_back(nx);
            p += 2;
        } else if (body[p] == '"') {
            break;
        } else {
            res.push_back(body[p++]);
        }
    }
    return res;
}

static void run_http_server(Qwen35Model& target, Qwen35Model* draft, int port,
                            const Qwen35GenOptions& base_opts, bool enable_thinking) {
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) < 0 || listen(srv, 8) < 0) {
        std::fprintf(stderr, "[serve] Failed to bind port %d\n", port);
        close(srv);
        return;
    }
    std::printf("[serve] Listening on http://127.0.0.1:%d/v1/chat/completions (%s)\n",
                port, draft ? "Speculative 9B+0.8B" : "Solo");
    std::fflush(stdout);

    while (true) {
        int cli = accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        std::string req;
        char buf[4096];
        ssize_t n = recv(cli, buf, sizeof(buf) - 1, 0);
        if (n > 0) { buf[n] = '\0'; req.assign(buf, (size_t)n); }
        size_t hdr_end = req.find("\r\n\r\n");
        std::string body = (hdr_end != std::string::npos) ? req.substr(hdr_end + 4) : "";
        std::string user_msg = extract_json_field(body, "content");
        if (user_msg.empty()) user_msg = extract_json_field(body, "prompt");

        std::string reply;
        Qwen35GenStats st;
        if (!user_msg.empty()) {
            std::string chat = target.tokenizer().format_chat(user_msg, "", enable_thinking);
            auto ids = target.tokenizer().encode(chat, true);
            Qwen35GenOptions go = base_opts;
            go.stream_stdout = false;
            auto out_ids = (draft && go.temperature <= 1e-5f)
                ? target.generate_speculative(*draft, ids, go, st)
                : target.generate_solo(ids, go, st);
            reply = target.tokenizer().decode(out_ids);
            print_stats(st, "serve");
        }

        std::ostringstream oss;
        oss << "{\"id\":\"qwen35-cuda\",\"object\":\"chat.completion\",\"model\":\"Qwen3.5-9B\","
            << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
            << json_escape(reply) << "\"},\"finish_reason\":\"stop\"}],"
            << "\"usage\":{\"prompt_tokens\":" << st.prompt_tokens
            << ",\"completion_tokens\":" << st.gen_tokens
            << ",\"decode_tok_s\":" << (st.decode_ms > 0 ? 1000.0 * st.gen_tokens / st.decode_ms : 0.0) << "}}";
        std::string json = oss.str();

        std::ostringstream resp;
        resp << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
             << json.size() << "\r\nConnection: close\r\n\r\n" << json;
        std::string rstr = resp.str();
        (void)send(cli, rstr.data(), rstr.size(), 0);
        close(cli);
    }
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string draft_path;
    std::string prompt;
    bool raw_prompt = false;
    bool enable_thinking = false;
    bool chat_mode = false;
    bool bench_mode = false;
    int  serve_port = 0;
    int  max_ctx = 8192;
    Qwen35GenOptions opts;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* nm) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", nm); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model") model_path = need("--model");
        else if (a == "--draft") draft_path = need("--draft");
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--raw") raw_prompt = true;
        else if (a == "--think") enable_thinking = true;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--bench") bench_mode = true;
        else if (a == "--serve") serve_port = std::atoi(need("--serve").c_str());
        else if (a == "--max-tokens") opts.max_tokens = std::atoi(need("--max-tokens").c_str());
        else if (a == "--max-ctx") max_ctx = std::atoi(need("--max-ctx").c_str());
        else if (a == "--draft-k") opts.draft_k = std::atoi(need("--draft-k").c_str());
        else if (a == "--temp") opts.temperature = (float)std::atof(need("--temp").c_str());
        else if (a == "--no-graphs") opts.use_graphs = false;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    Qwen35Model target;
    if (!target.load(model_path, max_ctx, /*keep_embd_on_gpu=*/false, /*alloc_rollback=*/!draft_path.empty())) {
        std::fprintf(stderr, "Failed to load target model.\n");
        return 1;
    }

    Qwen35Model draft;
    bool has_draft = false;
    if (!draft_path.empty()) {
        if (!draft.load(draft_path, max_ctx, /*keep_embd_on_gpu=*/true, /*alloc_rollback=*/true)) {
            std::fprintf(stderr, "Failed to load draft model.\n");
            return 1;
        }
        has_draft = true;
    }

    if (serve_port > 0) {
        run_http_server(target, has_draft ? &draft : nullptr, serve_port, opts, enable_thinking);
        return 0;
    }

    if (bench_mode) {
        struct BenchTask { const char* name; const char* prompt; };
        std::vector<BenchTask> tasks = {
            {"Code-C++17", "Write a concise C++17 implementation of a lock-free SPSC ring buffer with atomic head and tail indices, and explain acquire-release memory ordering."},
            {"Math-ODE",   "Solve the differential equation dy/dx + 2y = e^(-x) step by step using an integrating factor, then verify the solution by substitution."},
            {"Prose-Tech", "Explain in 4 clear paragraphs how speculative decoding achieves exact lossless speedup on memory-bandwidth-bound GPUs."},
        };

        Qwen35GenOptions bo = opts;
        bo.temperature = 0.0f;
        bo.stream_stdout = false;

        // Warmup CUDA graphs first (16 tokens) so clocks are at P0 and graphs are compiled!
        {
            std::string wp = target.tokenizer().format_chat("Hello!", "", false);
            auto wids = target.tokenizer().encode(wp, true);
            Qwen35GenOptions wo = bo;
            wo.max_tokens = 16;
            Qwen35GenStats ws;
            target.generate_solo(wids, wo, ws);
            if (has_draft) {
                draft.generate_solo(wids, wo, ws);
                for (int dk : {2, 3, 4, 5, 6}) {
                    wo.draft_k = dk;
                    target.generate_speculative(draft, wids, wo, ws);
                }
            }
        }

        if (has_draft) {
            std::string bp = target.tokenizer().format_chat(tasks[0].prompt, "", false);
            auto ids = target.tokenizer().encode(bp, true);
            Qwen35GenStats s_d;
            draft.generate_solo(ids, bo, s_d);
            print_stats(s_d, "Draft-0.8B-Solo-Graph");
        }

        for (const auto& t : tasks) {
            std::string bp = target.tokenizer().format_chat(t.prompt, "", false);
            auto ids = target.tokenizer().encode(bp, true);

            std::printf("\n================ %s (%zu prompt tok, max=%d) ================\n",
                        t.name, ids.size(), bo.max_tokens);

            // 1. Target Solo (no graphs)
            bo.use_graphs = false;
            Qwen35GenStats s_ng;
            auto tok_ng = target.generate_solo(ids, bo, s_ng);
            print_stats(s_ng, "Target-9B-Eager");

            // 2. Target Solo (CUDA Graphs!)
            bo.use_graphs = true;
            Qwen35GenStats s_g;
            auto tok_ref = target.generate_solo(ids, bo, s_g);
            print_stats(s_g, "Target-9B-Graph");

            if (has_draft) {
                for (int dk : {2, 3, 4, 5, 6}) {
                    bo.draft_k = dk;
                    Qwen35GenStats s_sp;
                    auto tok_sp = target.generate_speculative(draft, ids, bo, s_sp);
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "Spec-9B+0.8B-K%d", dk);
                    print_stats(s_sp, lbl);
                    int eq = 0;
                    size_t n = std::min(tok_ref.size(), tok_sp.size());
                    for (size_t i = 0; i < n; ++i) if (tok_ref[i] == tok_sp[i]) eq++;
                    std::printf("[%s] Exact Greedy Parity vs 9B Solo: %d / %zu (%s)\n",
                                lbl, eq, tok_ref.size(),
                                (eq == (int)tok_ref.size() && tok_sp.size() == tok_ref.size()) ? "100% BIT-EXACT!" : "near-tie diff");
                }
            }
        }

        // Long-Prompt Turing FP16 Tensor-Core Prefill Benchmark (pp512, pp1024, pp2048)!
        std::printf("\n================ Long-Prompt Turing FP16 Tensor-Core Prefill ================\n");
        std::string seed_para =
            "In modern GPU inference, autoregressive decode is strictly bounded by GDDR6 memory bandwidth "
            "because every generated token must stream all quantized weights from VRAM once, whereas prompt "
            "prefill batches hundreds of input tokens into matrix-matrix multiplications that saturate Turing "
            "FP16 Tensor Cores. Gated DeltaNet replaces 75 percent of quadratic softmax attention layers with "
            "fixed-size recurrent state updates while preserving full gated attention every fourth layer. ";
        auto seed_ids = target.tokenizer().encode(seed_para, false);
        for (int target_len : {512, 1024, 2048}) {
            std::vector<int32_t> long_ids;
            long_ids.reserve(target_len);
            while ((int)long_ids.size() < target_len) {
                for (int32_t id : seed_ids) {
                    if ((int)long_ids.size() >= target_len) break;
                    long_ids.push_back(id);
                }
            }
            Qwen35GenOptions po = bo;
            po.max_tokens = 1;
            po.use_graphs = true;
            Qwen35GenStats ps;
            target.generate_solo(long_ids, po, ps);
            double pf_tps = ps.prefill_ms > 0 ? (1000.0 * ps.prompt_tokens / ps.prefill_ms) : 0.0;
            std::printf("[9B-Prefill-pp%d] %d tok in %.1f ms -> %.1f tok/s\n",
                        target_len, ps.prompt_tokens, ps.prefill_ms, pf_tps);
            if (has_draft) {
                Qwen35GenStats pds;
                draft.generate_solo(long_ids, po, pds);
                double d_tps = pds.prefill_ms > 0 ? (1000.0 * pds.prompt_tokens / pds.prefill_ms) : 0.0;
                std::printf("[0.8B-Prefill-pp%d] %d tok in %.1f ms -> %.1f tok/s\n",
                            target_len, pds.prompt_tokens, pds.prefill_ms, d_tps);
            }
            std::fflush(stdout);
        }
        return 0;
    }

    if (chat_mode) {
        std::printf("\n=== qwen35-cuda interactive chat (%s, type 'exit' to quit) ===\n",
                    has_draft ? "Speculative 9B+0.8B" : "Solo");
        std::string line;
        while (true) {
            std::printf("\nUser> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line) || line == "exit" || line == "quit") break;
            if (line.empty()) continue;
            std::string chat = target.tokenizer().format_chat(line, "", enable_thinking);
            auto ids = target.tokenizer().encode(chat, true);
            std::printf("Qwen3.5> ");
            std::fflush(stdout);
            Qwen35GenStats st;
            if (has_draft && opts.temperature <= 1e-5f) {
                target.generate_speculative(draft, ids, opts, st);
            } else {
                target.generate_solo(ids, opts, st);
            }
            print_stats(st, "chat");
        }
        return 0;
    }

    if (prompt.empty()) {
        prompt = "Explain in 3 crisp bullet points how speculative decoding achieves exact lossless speedup on GPUs.";
    }
    std::string full_prompt = raw_prompt ? prompt : target.tokenizer().format_chat(prompt, "", enable_thinking);
    auto ids = target.tokenizer().encode(full_prompt, true);
    std::printf("\n[prompt] %zu tokens\n--- Output ---\n", ids.size());
    std::fflush(stdout);
    Qwen35GenStats st;
    if (has_draft && opts.temperature <= 1e-5f) {
        target.generate_speculative(draft, ids, opts, st);
    } else {
        target.generate_solo(ids, opts, st);
    }
    print_stats(st, has_draft ? "spec" : "solo");
    return 0;
}
