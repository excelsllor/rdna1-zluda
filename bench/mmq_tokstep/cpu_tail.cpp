// ===========================================================================
// cpu_tail.cpp -- tail / bit-exactness proof for the MMQ token step
//                 (GGML_Q4KT_MMQ_TOKSTEP=2/4).
//
// The token step only regroups the *reads* of the LDS tile: within a group the
// tokens are independent accumulators, and each token's own FMA chain is issued
// in exactly the shipped order.  So the claim to prove is the strongest one:
//
//     for every column count M, TSTEP=2 and TSTEP=4 produce the *bit-identical*
//     destination buffer that TSTEP=1 produces -- including the last, partially
//     filled M_TILE tile and the SPLIT (split-K) path.
//
// That matters because the tail is the classic bug here: a token step is only
// safe if the tokens past the end of the batch (the zero-filled tail of the
// M_TILE tile) are neither read out of bounds nor allowed to write anything.
// The check therefore
//   * drives the *real* mmq_block (same header, same staging, same addresses),
//   * for M = 1,2,3,5,8,15,16,17,31,33,129 (not a multiple of 2/4/8/16),
//   * for all three shipped configs and R=1/R=2, with and without split-K,
//   * compares the whole destination buffer with memcmp (bitwise),
//   * and fills a sentinel past the M rows, so any write outside [0,M) fails.
//
// Build (MSVC or clang, no GPU):
//   clang++ -O2 -std=c++17 cpu_tail.cpp -o cpu_tail.exe
//   clang++ -O2 -std=c++17 -DMMQ_Q4KT_DOT=1 cpu_tail.cpp -o cpu_tail_dot1.exe
//   (add -DMMQ_TOKSTEP=n to make a different step the default, unused here)
// Exit 0 iff every comparison is bit-identical and nothing is written past M.
// ===========================================================================
#if !defined(MMQ_HOST_MODEL)
#define MMQ_HOST_MODEL 1
#endif

#include "mmq-q4kt-common.h"   // the tree header, not a copy

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

static std::mt19937 g_rng(20261205u);

static float rnd_half(float a, float b) {
    const float v = a + (b - a) * (float) (g_rng() / 4294967296.0);
    return mmq_h16_to_f32(mmq_f32_to_h16(v));
}

struct q4k_t {
    int N, nkb;
    std::vector<float> d, dmin;
    std::vector<unsigned char> sc, mn, qs;
    q4k_t(int n, int kb) : N(n), nkb(kb) {
        d.resize((size_t) N*nkb); dmin.resize((size_t) N*nkb);
        sc.resize((size_t) N*nkb*8); mn.resize((size_t) N*nkb*8);
        qs.resize((size_t) N*nkb*8*16);
        for (size_t i = 0; i < d.size(); ++i) {
            d[i]    = rnd_half(0.0003f, 0.0015f);
            dmin[i] = rnd_half(0.0002f, 0.0008f);
        }
        for (size_t i = 0; i < sc.size(); ++i) {
            sc[i] = (unsigned char) (g_rng() % 64u);
            mn[i] = (unsigned char) (g_rng() % 64u);
        }
        for (size_t i = 0; i < qs.size(); ++i) qs[i] = (unsigned char) (g_rng() % 256u);
    }
    size_t i3(int r, int kb) const { return ((size_t) r*nkb + kb)*8; }
};

static void pack_sm(const unsigned char * sc, const unsigned char * mn, unsigned char * q) {
    for (int j = 0; j < 4; ++j) {
        q[j]     = (unsigned char) (sc[j] & 0x3f);
        q[j + 4] = (unsigned char) (mn[j] & 0x3f);
    }
    for (int j = 4; j < 8; ++j) {
        q[j + 4] = (unsigned char) ((sc[j] & 0x0f) | ((mn[j] & 0x0f) << 4));
        q[j - 4] = (unsigned char) (q[j - 4] | (((sc[j] >> 4) & 0x03) << 6));
        q[j]     = (unsigned char) (q[j]     | (((mn[j] >> 4) & 0x03) << 6));
    }
}

static void pack_layout(const q4k_t & t, std::vector<unsigned char> & qsT,
                        std::vector<unsigned char> & metaT) {
    qsT.assign((size_t) 8*t.nkb*t.N*16, 0);
    metaT.assign((size_t) t.nkb*t.N*16, 0);
    for (int kb = 0; kb < t.nkb; ++kb) {
        for (int g = 0; g < 8; ++g) {
            for (int row = 0; row < t.N; ++row) {
                const unsigned char * src = &t.qs[(((size_t) row*t.nkb + kb)*8 + g)*16];
                std::memcpy(&qsT[((size_t) (kb*8 + g)*t.N + row)*16], src, 16);
            }
        }
        for (int row = 0; row < t.N; ++row) {
            unsigned char * m = &metaT[((size_t) kb*t.N + row)*16];
            const unsigned short dh = mmq_f32_to_h16(t.d[(size_t) row*t.nkb + kb]);
            const unsigned short mh = mmq_f32_to_h16(t.dmin[(size_t) row*t.nkb + kb]);
            std::memcpy(m + 0, &dh, 2);
            std::memcpy(m + 2, &mh, 2);
            pack_sm(&t.sc[t.i3(row, kb)], &t.mn[t.i3(row, kb)], m + 4);
        }
    }
}

template <int NT, int MT, int KT, int SP>
struct Lds {
    static const size_t bytes = (size_t) MT*KT*2 + (size_t) MT*(KT/32)*4;
    alignas(64) unsigned char buf[(bytes + 63) & ~(size_t) 63];
};

// the real block body, one TSTEP baked in
template <int NT, int MT, int KT, int R, int SP, int TSTEP>
static void run_model(const std::vector<unsigned char> & qsT,
                      const std::vector<unsigned char> & metaT,
                      const float * x, float * out,
                      int N, int nkb, int M, int x_s1, int dst_stride, int ks) {
    static Lds<NT, MT, KT, SP> lds;
    mmq_half * X = (mmq_half *) lds.buf;
    float * S = (float *) (X + MT*KT);

    const int kb_per_split = (nkb + ks - 1) / ks;
    const int bx_n = (N + NT*R - 1) / (NT*R);
    const int by_n = (M + MT - 1) / MT;

    for (int bz = 0; bz < (SP ? ks : 1); ++bz) {
        int kb0, kb1;
        mmq_kb_range(SP, bz, kb_per_split, nkb, 0, kb_per_split, kb0, kb1);
        if (kb0 >= nkb) break;
        for (int by = 0; by < by_n; ++by) {
            for (int bx = 0; bx < bx_n; ++bx) {
                for (int tid = 0; tid < NT; ++tid) {
                    mmq_block<NT, MT, KT, R, SP, MMQ_Q4KT_DOT, TSTEP>(
                        (const mmq_uint4 *) qsT.data(), (const mmq_uint4 *) metaT.data(),
                        x, out, X, S, N, nkb, M, kb0, kb1, x_s1, dst_stride,
                        tid, tid & 31, tid >> 5, bx, by, bz);
                }
            }
        }
    }
}

static int g_checks = 0;
static int g_fail = 0;
static double g_maxd_global = 0.0;

// one (config, M, SPLIT) case: TSTEP 1 vs 2 vs 4, bitwise
template <int NT, int MT, int KT, int R, int SP>
static void case_one(const char * label, int N, int nkb, int M, int ks) {
    q4k_t t(N, nkb);
    std::vector<unsigned char> qsT, metaT;
    pack_layout(t, qsT, metaT);

    const int K = nkb*QK_K;
    const int stride = N;
    // sentinel: the kernel must write exactly the M*N destination floats
    const size_t sent = 64;
    std::vector<float> x((size_t) M*K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = mmq_h16_to_f32(mmq_f32_to_h16(nd(g_rng)));   // exactly what the kernel stages
    }

    std::vector<float> ref, got;
    const int TSTEPV[3] = { 1, 2, 4 };
    std::vector<float> buf((size_t) ks*M*stride + sent);
    for (int i = 0; i < 3; ++i) {
        for (size_t k = 0; k < buf.size(); ++k) {
            buf[k] = -12345.5f;                       // sentinel
        }
        switch (TSTEPV[i]) {
            case 1: run_model<NT, MT, KT, R, SP, 1>(qsT, metaT, x.data(), buf.data(), N, nkb, M, K, stride, ks); break;
            case 2: run_model<NT, MT, KT, R, SP, 2>(qsT, metaT, x.data(), buf.data(), N, nkb, M, K, stride, ks); break;
            default: run_model<NT, MT, KT, R, SP, 4>(qsT, metaT, x.data(), buf.data(), N, nkb, M, K, stride, ks); break;
        }
        // the part of the buffer the kernel is allowed to write
        const size_t used = (SP ? (size_t) ks*M : (size_t) M)*stride;
        bool sent_ok = true;
        for (size_t k = used; k < buf.size(); ++k) {
            if (buf[k] != -12345.5f) { sent_ok = false; break; }
        }
        std::vector<float> v(buf.begin(), buf.begin() + used);
        if (i == 0) {
            ref = v;
            g_checks++;
            if (!sent_ok) {
                printf("  %-28s M=%3d %s : SENTINEL WRITTEN PAST THE END\n",
                       label, M, SP ? "split" : "plain");
                g_fail++;
            }
        } else {
            g_checks++;
            // bitwise compare, and report the max |d| (which must be 0)
            const size_t n = ref.size() < v.size() ? ref.size() : v.size();
            double maxd = 0.0;
            size_t ndiff = 0;
            for (size_t k = 0; k < n; ++k) {
                if (std::memcmp(&ref[k], &v[k], sizeof(float)) != 0) {
                    ++ndiff;
                    maxd = std::max(maxd, (double) std::fabs((double) ref[k] - (double) v[k]));
                }
            }
            g_maxd_global = std::max(g_maxd_global, maxd);
            if (ndiff || !sent_ok) {
                printf("  %-28s M=%3d %s TSTEP=%d : %zu/%zu floats differ, max|d|=%.3e%s\n",
                       label, M, SP ? "split" : "plain", TSTEPV[i], ndiff, n, maxd,
                       sent_ok ? "" : " (sentinel written past the end)");
                g_fail++;
            }
        }
    }
}

// M sweep: everything around the tile boundary 8/16, plus a 2-D tail
template <int NT, int MT, int KT, int R = 1>
static void sweep(const char * label) {
    static const int MS[] = { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 129 };
    for (unsigned i = 0; i < sizeof(MS)/sizeof(MS[0]); ++i) {
        case_one<NT, MT, KT, R, 0>(label, 40, 2, MS[i], 1);
    }
}

int main(void) {
    printf("Q4_K_T MMQ token step -- tail / bit-exactness proof (no GPU)\n");
    printf("MMQ_Q4KT_DOT=%d   comparing TSTEP=1 vs 2 vs 4 with memcmp on the whole\n"
           "destination buffer, M = 1..129 (not a multiple of 2/4/M_TILE)\n", MMQ_Q4KT_DOT);
    printf("============================================================\n");

    // the three shipped configs
    sweep<128, 16, 256>("128/16/256");
    sweep<128, 16, 128>("128/16/128");
    sweep<128,  8, 128>("128/ 8/128");
    // R = 2 (two rows per lane, partial second row set)
    sweep<128, 16, 128, 2>("R=2 128/16/128");

    printf("\nsplit-K (partials + reduce), TSTEP=1 vs 2 vs 4:\n");
    {
        static const int MS[] = { 1, 2, 3, 5, 16, 17, 33, 129 };
        for (unsigned i = 0; i < sizeof(MS)/sizeof(MS[0]); ++i) {
            case_one<128, 16, 128, 1, 1>("split-3", 40, 5, MS[i], 3);
            case_one<128, 16, 128, 1, 1>("split-2", 40, 5, MS[i], 2);
        }
    }

    printf("\n%3d comparisons, %d failed, max|d| over all = %.3e (bit-identical = 0)\n",
           g_checks, g_fail, g_maxd_global);
    printf("%s\n", g_fail == 0 ? "ALL CHECKS PASSED (TSTEP is bit-exact, tail clean)"
                               : "FAILURES PRESENT");
    return g_fail == 0 ? 0 : 1;
}
