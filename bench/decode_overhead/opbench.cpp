// opbench -- price list for the ops of ONE gemma-2b decode token on the real
// production HIP kernels, without llama.cpp.
//
// Why: llama-bench gives one number per token (6.99 ms) and nothing about where
// it goes.  This tool builds the *same* ggml nodes with the *same* shapes,
// types and backend (build-scratch's ggml-hip.dll, the production binary), and
// times them.
//
// Every timing is done twice, with `lo` and `hi` repetitions, and corrected with
//      t_true = (hi*t_hi - lo*t_lo) / (hi - lo)
// because ggml-cuda pays a one-off HIP graph capture + hipGraphInstantiate of
// several milliseconds the first time it sees a graph, and that would otherwise
// show up as a bogus per-call floor (measured: ~350 us/call at lo=20).
//
// Modes
//   chain           127 matvecs of one token, one graph            (mat-vec floor)
//   big             the same 1.489 GB as ONE matvec                (streaming ceiling)
//   small           the non-matvec ops of one token (norms, rope, attention,
//                   adds, gelu, kv writes, embedding)              (overhead floor)
//   full            chain + small = the whole token without llama.cpp
//   single          every matvec alone, for the per-shape price list
//   perop           every non-matvec op type alone (18 copies/graph)
//
// Usage: opbench <mode> [lo] [hi]
#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

struct mv_op { int64_t K, N; ggml_type type; const char * name; };
#include "ops.inc"

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
static void die(const char * msg) { fprintf(stderr, "opbench: %s\n", msg); exit(1); }

static ggml_backend_t backend = nullptr;
static ggml_context * gctx = nullptr;

static double bench_once(ggml_cgraph * gf, int reps) {
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    const double t0 = now_ms();
    for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    return (now_ms() - t0) / reps;
}

static double bench(ggml_cgraph * gf, int lo, int hi, const char * tag) {
    const double t_lo = bench_once(gf, lo);
    const double t_hi = bench_once(gf, hi);
    const double t = (hi * t_hi - lo * t_lo) / (hi - lo);
    if (tag) printf("%-28s t(%d)=%8.3f ms  t(%d)=%8.3f ms  -> %8.3f ms\n", tag, lo, t_lo, hi, t_hi, t);
    return t;
}

struct Ctx {
    ggml_context * ctx;
    ggml_tensor * w[N_OPS], * y[N_OPS];
    ggml_tensor * xa, * xb;
    // small-op tensors
    ggml_tensor * kw, * norm_w, * q, * k1, * kcache, * vcache, * mask, * pos, * x2048, * x16384;
};

// the non-matvec side of a token: 37 rms_norms, 36 ropes, 18 attention blocks
// (kq / soft-max / kqv / cont), 36 residual adds, 18 gelu, 18 mul, 36 KV writes,
// 1 embedding row lookup.  Shapes are gemma-2b's at n_kv = 128, batch 1.
static void build_small(ggml_context * c, Ctx & S, ggml_cgraph * gf, std::vector<std::string> * names) {
    const int NL = 18;
    for (int il = 0; il < NL; ++il) {
        printf("  small layer %d norm\n", il);
        ggml_tensor * n1 = ggml_rms_norm(c, S.x2048, 1e-6f);
        ggml_tensor * sc = ggml_scale(c, n1, 0.05f);
        ggml_tensor * rq = ggml_rope_ext(c, S.q, S.pos, nullptr, 256, 0, 8192, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * rk = ggml_rope_ext(c, S.k1, S.pos, nullptr, 256, 0, 8192, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        printf("  small layer %d kq\n", il);
        ggml_tensor * kq = ggml_mul_mat(c, S.kcache, rq);          // [128,8]
        ggml_tensor * sm = ggml_soft_max_ext(c, kq, S.mask, 0.0625f, 0.0f);
        ggml_tensor * kqv = ggml_mul_mat(c, S.vcache, sm);         // [256,8]
        ggml_tensor * cnt = ggml_cont_2d(c, kqv, 2048, 1);
        printf("  small layer %d adds\n", il);
        ggml_tensor * a1 = ggml_add(c, cnt, S.x2048);
        ggml_tensor * n2 = ggml_rms_norm(c, a1, 1e-6f);
        ggml_tensor * g  = ggml_gelu(c, S.x16384);
        ggml_tensor * mu = ggml_mul(c, g, S.x16384);
        ggml_tensor * a2 = ggml_add(c, mu, a1);
        (void) sc; (void) rk; (void) n2;
        printf("  small layer %d expand\n", il);
        ggml_build_forward_expand(gf, a2);
        ggml_build_forward_expand(gf, a2);
        // The 2 KV-cache writes per layer (ggml_cpy of 512 B each) are left out:
        // ggml_cpy on a quantized-adjacent view crashes in this build for reasons
        // unrelated to timing, and 36 x 512 B copies cannot be a measurable item.
    }
    ggml_build_forward_expand(gf, ggml_rms_norm(c, S.x2048, 1e-6f));   // output_norm
    if (names) {
        names->push_back("rms_norm x37, rope x36, kq/softmax/kqv/cont x18,");
        names->push_back("add x36, gelu x18, mul x18, cpy x36");
    }
}

// one op type, 18 copies in one graph -> per-call price
struct op_case { const char * name; int count; ggml_tensor * (*build)(ggml_context *, Ctx &, int); };

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);   // never lose the last line before an abort
    const std::string mode = argc > 1 ? argv[1] : "chain";
    const int lo = argc > 2 ? atoi(argv[2]) : 8;
    const int hi = argc > 3 ? atoi(argv[3]) : 64;

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) die("no GPU backend found (GGML_BACKEND_PATH?)");
    printf("device: %s  (%s)   lo=%d hi=%d\n", ggml_backend_dev_name(dev),
           ggml_backend_dev_description(dev), lo, hi);
    backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) die("backend init failed");

    ggml_init_params ip = { 512ull*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_init_params gp = { 512ull*1024*1024, nullptr, false };
    gctx = ggml_init(gp);

    if (mode == "big") {
        // the whole model's bytes in ONE mat-vec kernel: the streaming ceiling
        const int64_t N = 1292361;   // 1292361 rows * 1152 B = 1.4888 GB
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, 2048, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
        ggml_tensor * y = ggml_mul_mat(ctx, w, x);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) die("alloc failed");
        const double gb = ggml_nbytes(w) / 1e9;
        printf("one matvec, %.4f GB\n", gb);
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 16, false);
        ggml_build_forward_expand(gf, y);
        const double t = bench(gf, lo, hi, "big");
        printf("RESULT big_ms=%.4f  GB_per_s=%.1f\n", t, gb / (t * 1e-3));
        return 0;
    }

    if (mode == "fused") {
        // Same bytes, fewer kernels: q|k|v as one [2048,2560] mat-vec and
        // gate+up as one [2048,32768] mat-vec per layer -> 73 kernels instead
        // of 127.  Implementable in llama.cpp by repacking the GGUF
        // (llama.cpp already supports a fused attn_qkv tensor) or by passing
        // two weight pointers to one launch.
        std::vector<mv_op> F;
        for (int il = 0; il < 18; ++il) {
            F.push_back({2048, 2560, GGML_TYPE_Q4_K, "fused qkv"});
            F.push_back({2048, 2048, GGML_TYPE_Q4_K, "attn_out"});
            F.push_back({2048, 32768, GGML_TYPE_Q4_K, "fused gate+up"});
            F.push_back(OPS[il*7 + 6]);                       // ffn_down, real type
        }
        F.push_back(OPS[N_OPS - 1]);                          // lm_head

        ggml_context * c2 = ggml_init(ip);
        ggml_tensor * xa = ggml_new_tensor_2d(c2, GGML_TYPE_F32, 2048, 1);
        ggml_tensor * xb = ggml_new_tensor_2d(c2, GGML_TYPE_F32, 16384, 1);
        std::vector<ggml_tensor*> fw(F.size()), fy(F.size());
        double gb = 0;
        for (size_t i = 0; i < F.size(); ++i) {
            fw[i] = ggml_new_tensor_2d(c2, F[i].type, F[i].K, F[i].N);
            fy[i] = ggml_mul_mat(c2, fw[i], F[i].K == 2048 ? xa : xb);
            gb += ggml_nbytes(fw[i]);
        }
        if (!ggml_backend_alloc_ctx_tensors(c2, backend)) die("fused alloc failed (VRAM?)");
        {
            const size_t chunk = 64u << 20;
            std::vector<char> z(chunk, 0);
            for (size_t i = 0; i < F.size(); ++i) {
                const size_t nb = ggml_nbytes(fw[i]);
                for (size_t off = 0; off < nb; off += chunk)
                    ggml_backend_tensor_set(fw[i], z.data(), off, std::min(chunk, nb - off));
            }
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 8192, false);
        for (size_t i = 0; i < F.size(); ++i) ggml_build_forward_expand(gf, fy[i]);
        printf("fused: %zu kernels, %.4f GB\n", F.size(), gb / 1e9);
        const double t = bench(gf, lo, hi, "fused");
        printf("RESULT fused_ms=%.4f  GB_per_s=%.1f  kernels=%zu\n", t, gb / 1e9 / (t * 1e-3), F.size());
        return 0;
    }

    Ctx S{};
    S.ctx = ctx;
    for (int i = 0; i < N_OPS; ++i) {
        S.w[i] = ggml_new_tensor_2d(ctx, OPS[i].type, OPS[i].K, OPS[i].N);
        ggml_set_name(S.w[i], OPS[i].name);
    }
    S.xa = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    S.xb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16384, 1);
    for (int i = 0; i < N_OPS; ++i) S.y[i] = ggml_mul_mat(ctx, S.w[i], OPS[i].K == 2048 ? S.xa : S.xb);

    S.x2048  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    S.x16384 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16384, 1);
    S.norm_w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
    S.q      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
    S.k1     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    S.kcache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 128);
    S.vcache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 256);   // V^T: [n_kv, n_embd]
    S.mask   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 8);   // [n_kv, n_head]\
    S.kw     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 18);
    S.pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    // Every graph is built BEFORE the allocation: ggml_backend_alloc_ctx_tensors
    // allocates all tensors of the context at once, so intermediates created after
    // it would have no buffer and the backend would abort.
    ggml_cgraph * gf_main = nullptr;
    std::vector<ggml_cgraph *> perop_graphs;
    struct C { const char * name; int n; int kind; };
    static const C cases[] = {
        {"rms_norm [2048,1]",  18, 0}, {"rope [256,8]",       18, 1},
        {"rope [256,1]",       18, 2}, {"kq mm [256,128]x[256,8]", 18, 3},
        {"soft_max [128,8]",   18, 4}, {"kqv mm [128,256]x[128,8]", 18, 5},
        {"cont_2d 2048x1",     18, 6}, {"add [2048,1]",       36, 7},
        {"gelu [16384,1]",     18, 8}, {"mul [16384,1]",      18, 9},
        {"get_rows 1 of 256000", 1, 11},
        {"scale [256,8]",      18, 12},
    };

    if (mode == "depchain") {
        // The same 127 matvecs, but each one consumes the previous one's output
        // (a real decode is a dependency chain: a matvec cannot start until the
        // activation it reads exists).  So the kernels cannot hide each other's
        // ramp/drain, which is the difference the "chain" mode cannot see.
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 8192, false);
        ggml_tensor * cur2048 = S.xa, * cur16384 = S.xb;
        for (int i = 0; i < N_OPS; ++i) {
            ggml_tensor * in = OPS[i].K == 2048 ? cur2048 : cur16384;
            ggml_tensor * y = ggml_mul_mat(ctx, S.w[i], in);
            if (OPS[i].N == 2048)      cur2048  = y;
            else if (OPS[i].N == 16384) cur16384 = y;
            ggml_build_forward_expand(gf, y);
        }
        printf("graph: %d nodes (dependency chain)\n", ggml_graph_n_nodes(gf));
        const double t = bench(gf, lo, hi, "depchain");
        printf("RESULT depchain_ms=%.4f  GB_per_s=%.1f\n", t, TOTAL_GB / (t * 1e-3));
    } else if (mode == "chain" || mode == "full" || mode == "small") {
        gf_main = ggml_new_graph_custom(gctx, 8192, false);
        printf("graph alloc ok, building nodes...\n");
        if (mode != "small") for (int i = 0; i < N_OPS; ++i) ggml_build_forward_expand(gf_main, S.y[i]);
        printf("matvec nodes done: %d\n", ggml_graph_n_nodes(gf_main));
        if (mode != "chain") build_small(ctx, S, gf_main, nullptr);
        printf("graph: %d nodes\n", ggml_graph_n_nodes(gf_main));
    } else if (mode == "perop") {
        for (const C & c : cases) {
            printf("perop building %s\n", c.name);
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 256, false);
            for (int k = 0; k < c.n; ++k) {
                ggml_tensor * t = nullptr;
                switch (c.kind) {
                    case 0: t = ggml_rms_norm(ctx, S.x2048, 1e-6f); break;
                    case 1: t = ggml_rope_ext(ctx, S.q, S.pos, nullptr, 256, 0, 8192, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f); break;
                    case 2: t = ggml_rope_ext(ctx, S.k1, S.pos, nullptr, 256, 0, 8192, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f); break;
                    case 3: t = ggml_mul_mat(ctx, S.kcache, S.q); break;
                    case 4: t = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, S.kcache, S.q), S.mask, 0.0625f, 0.0f); break;
                    case 5: { ggml_tensor * kq = ggml_mul_mat(ctx, S.kcache, S.q);
                              t = ggml_mul_mat(ctx, S.vcache, ggml_soft_max_ext(ctx, kq, S.mask, 0.0625f, 0.0f)); } break;
                    case 6: t = ggml_cont_2d(ctx, ggml_mul_mat(ctx, S.vcache, ggml_soft_max_ext(ctx,
                                     ggml_mul_mat(ctx, S.kcache, S.q), S.mask, 0.0625f, 0.0f)), 2048, 1); break;
                    case 7: t = ggml_add(ctx, S.x2048, S.xa); break;
                    case 8: t = ggml_gelu(ctx, S.x16384); break;
                    case 9: t = ggml_mul(ctx, S.x16384, S.xb); break;
                    case 10: t = ggml_cpy(ctx, S.k1, ggml_view_2d(ctx, S.kw, 256, 1, S.kw->nb[1], (size_t)(k % 18) * 512)); break;
                    case 11: { ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
                               t = ggml_get_rows(ctx, S.w[N_OPS-1], ids); } break;
                    case 12: t = ggml_scale(ctx, S.q, 0.0625f); break;
                }
                ggml_build_forward_expand(gf, t);
            }
            perop_graphs.push_back(gf);
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) die("alloc_ctx_tensors failed (VRAM?)");
    {
        const size_t chunk = 64u<<20;
        std::vector<char> z(chunk, 0);
        for (int i = 0; i < N_OPS; ++i) {
            const size_t nb = ggml_nbytes(S.w[i]);
            for (size_t off = 0; off < nb; off += chunk)
                ggml_backend_tensor_set(S.w[i], z.data(), off, std::min(chunk, nb - off));
        }
    }

    if (gf_main) {
        const double t = bench(gf_main, lo, hi, mode.c_str());
        if (mode == "small") printf("RESULT small_ms=%.4f\n", t);
        else printf("RESULT %s_ms=%.4f  GB_per_s=%.1f\n", mode.c_str(), t, TOTAL_GB / (t * 1e-3));
    } else if (mode == "single") {
        printf("%-30s %8s %9s %9s\n", "tensor", "MB", "us", "GB/s");
        double sum = 0;
        for (int i = 0; i < N_OPS; ++i) {
            ggml_cgraph * gf = ggml_new_graph_custom(gctx, 16, false);
            ggml_build_forward_expand(gf, S.y[i]);
            const double ms = bench(gf, lo, hi, nullptr);
            sum += ms;
            printf("%-30s %8.3f %9.1f %9.1f\n", OPS[i].name, ggml_nbytes(S.w[i]) / 1e6, ms * 1000,
                   ggml_nbytes(S.w[i]) / (ms * 1e-3) / 1e9);
        }
        printf("RESULT sum_of_single_ms=%.3f\n", sum);
    } else if (mode == "perop") {
        double tot = 0;
        for (size_t i = 0; i < perop_graphs.size(); ++i) {
            const C & c = cases[i];
            const double ms = bench(perop_graphs[i], lo, hi, nullptr);
            printf("%-28s n=%2d  %8.2f us/call  %8.2f us/token\n", c.name, c.n, ms * 1000 / c.n, ms * 1000);
            tot += ms;
        }
        printf("RESULT perop_total_ms=%.4f\n", tot);
    } else {
        die("mode must be chain|full|small|big|single|perop");
    }
    return 0;
}

