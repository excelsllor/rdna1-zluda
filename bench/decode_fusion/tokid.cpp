// tokid -- greedy-decode a fixed prompt and print every token id + the top-5 logits,
// optionally dumping the step-0 logit vector.  Used to prove that a weight repack
// (fused mat-vecs) does not change the arithmetic, and -- with GGML_SCHED_DEBUG=2 and
// a log callback that does not filter -- to dump the graph llama.cpp actually runs.
//
// build: see build_tokid.cmd   run: see run-tokid.cmd
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void log_all(enum ggml_log_level /*level*/, const char * text, void * /*ud*/) {
    fputs(text, stderr);
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: tokid <model.gguf> <n_predict> [logits_step0.bin] [prompt]\n");
        return 2;
    }
    const char * model_path  = argv[1];
    const int    n_predict   = atoi(argv[2]);
    const char * logits_out  = argc > 3 ? argv[3] : nullptr;
    const char * prompt      = argc > 4 ? argv[4] : "The quick brown fox jumps over the lazy dog.";

    llama_log_set(log_all, nullptr);
    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 99;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "tokid: failed to load %s\n", model_path);
        return 1;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx          = 2048;
    cparams.n_batch        = 2048;
    cparams.n_ubatch       = 512;
    cparams.n_threads      = 8;
    cparams.n_threads_batch = 8;
    cparams.no_perf        = true;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "tokid: failed to create context\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(prompt, prompt + strlen(prompt));
    int n_tok = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), tokens.data(), (int32_t) tokens.size(), true, false);
    if (n_tok < 0) {
        tokens.resize(-n_tok);
        n_tok = llama_tokenize(vocab, prompt, (int32_t) strlen(prompt), tokens.data(), (int32_t) tokens.size(), true, false);
    }
    if (n_tok <= 0) {
        fprintf(stderr, "tokid: tokenize failed\n");
        return 1;
    }
    tokens.resize(n_tok);

    const int n_vocab = llama_vocab_n_tokens(vocab);

    printf("prompt tokens: %d\n", n_tok);
    fflush(stdout);

    std::vector<llama_token> generated;
    std::vector<float>       logits0;

    // prefill
    if (llama_decode(ctx, llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) != 0) {
        fprintf(stderr, "tokid: prefill failed\n");
        return 1;
    }

    for (int i = 0; i < n_predict; i++) {
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (logits == nullptr) {
            fprintf(stderr, "tokid: no logits at step %d\n", i);
            return 1;
        }
        if (i == 0 && logits_out) {
            logits0.assign(logits, logits + n_vocab);
            FILE * f = fopen(logits_out, "wb");
            if (!f) { fprintf(stderr, "tokid: cannot write %s\n", logits_out); return 1; }
            fwrite(logits0.data(), sizeof(float), logits0.size(), f);
            fclose(f);
        }

        // greedy
        int best = 0;
        for (int v = 1; v < n_vocab; v++) {
            if (logits[v] > logits[best]) {
                best = v;
            }
        }

        // top-5, for a logits-agreement check that does not depend on the argmax alone
        int top[5] = { -1, -1, -1, -1, -1 };
        for (int v = 0; v < n_vocab; v++) {
            for (int k = 0; k < 5; k++) {
                if (top[k] < 0 || logits[v] > logits[top[k]]) {
                    for (int j = 4; j > k; j--) {
                        top[j] = top[j-1];
                    }
                    top[k] = v;
                    break;
                }
            }
        }

        printf("%3d tok %6d  top:", i, best);
        for (int k = 0; k < 5; k++) {
            printf(" %d:%.9g", top[k], logits[top[k]]);
        }
        printf("\n");
        fflush(stdout);

        generated.push_back(best);
        if (best == llama_vocab_eos(vocab)) {
            printf("eos at step %d\n", i);
            break;
        }
        if (llama_decode(ctx, llama_batch_get_one(&best, 1)) != 0) {
            fprintf(stderr, "tokid: decode failed at step %d\n", i);
            return 1;
        }
    }

    printf("tokens:");
    for (llama_token t : generated) {
        printf(" %d", t);
    }
    printf("\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
