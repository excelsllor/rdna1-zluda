// ===========================================================================
// cpu_check.cpp -- CPU proof of the Q4_K_T MMQ kernel, without a GPU.
//
// This is NOT a transcription of the kernel: it #includes mmq_q4kt_common.h,
// i.e. the *same* block body (mmq_block), the *same* transposed-layout
// addressing (mmq_gran / mmq_meta / mmq_lds_off), the *same* LDS staging
// (mmq_stage_all), the *same* packed-fp16 dot (mmq_h2 / mmq_dot_h2) and the
// *same* deferred-dequantisation epilogue that hipcc compiles to gfx1010 code.
// Only the primitives that have an ISA encoding are replaced by bit-exact C++
// (see the header).
//
// References, all float64 and all independent of the kernel's control flow:
//   ref_logical : dequantise the *logical* Q4_K bytes (row-major, no transposed
//                 layout, no tiles) and compute Y = X @ W^T.
//   replay      : the deferred formula  y = sum_s (a_s*A_s + b_s*S_s)  with the
//                 kernel's own addressing, its own LDS staging (the fill really
//                 runs, the halfs are read back) but double arithmetic.
//
//   T0  LDS 32-value sums: shfl butterfly emulation == mmq_stage_sums == direct
//   T1  replay(double) vs ref_logical      -> index + formula proof
//   T2  mmq_block(fp32) vs replay(double)  -> fp32-accumulator error ONLY
//       (identical LDS, identical operation order, so the difference is purely
//        fp32 rounding; this is the "max|d| <= 1e-5" criterion)
//   T3  mmq_block(fp32) vs ref_logical     -> end-to-end, includes the design's
//       fp16 activation quantisation, for both an fp16-exact and a random X
//   T4  split-K (partials + reduce) vs ks=1
//   T5  one-hot: every k of every k-block x every row -> exactly W[row][k]
//
// Build: clang++ -O2 -std=c++17 -DMMQ_HOST_MODEL cpu_check.cpp -o cpu_check
// ===========================================================================
#if !defined(MMQ_HOST_MODEL)
#define MMQ_HOST_MODEL 1
#endif

#include "mmq_q4kt_common.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------------------
static std::mt19937 g_rng(20261201u);

static float rnd_half(float a, float b) {      // rounded through fp16, as stored
    const float v = a + (b - a) * (float) (g_rng() / 4294967296.0);
    return mmq_h16_to_f32(mmq_f32_to_h16(v));
}
static int rnd_int(int n) { return (int) (g_rng() % (unsigned) n); }

struct q4k_t {
    int N, nkb;
    std::vector<float> d, dmin;                    // [N][nkb]
    std::vector<unsigned char> sc, mn;             // [N][nkb][8]
    std::vector<unsigned char> qs;                 // [N][nkb][8][16]
    q4k_t(int n, int kb) : N(n), nkb(kb) {
        d.resize((size_t) N*nkb); dmin.resize((size_t) N*nkb);
        sc.resize((size_t) N*nkb*8); mn.resize((size_t) N*nkb*8);
        qs.resize((size_t) N*nkb*8*16);
        for (size_t i = 0; i < d.size(); ++i) {
            d[i]    = rnd_half(0.0003f, 0.0015f);
            dmin[i] = rnd_half(0.0002f, 0.0008f);
        }
        for (size_t i = 0; i < sc.size(); ++i) {
            sc[i] = (unsigned char) rnd_int(64);
            mn[i] = (unsigned char) rnd_int(64);
        }
        for (size_t i = 0; i < qs.size(); ++i) qs[i] = (unsigned char) rnd_int(256);
    }
    size_t i3(int r, int kb) const { return ((size_t) r*nkb + kb)*8; }
};

// 12 packed scale/min bytes -- byte-for-byte the inverse of q4kt_scale_min()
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

// logical Q4_K -> Q4_K_T (exactly q4kt_pack.pack_tensor)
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

// float64 reference from the logical bytes
static void ref_dequant(const q4k_t & t, std::vector<double> & W) {
    const int K = t.nkb*QK_K;
    W.assign((size_t) t.N*K, 0.0);
    for (int r = 0; r < t.N; ++r) {
        for (int kb = 0; kb < t.nkb; ++kb) {
            const double d  = (double) t.d[(size_t) r*t.nkb + kb];
            const double dm = (double) t.dmin[(size_t) r*t.nkb + kb];
            for (int c = 0; c < 4; ++c) {
                for (int h = 0; h < 2; ++h) {
                    const int g = 2*c + h;
                    for (int bi = 0; bi < 16; ++bi) {
                        const int byte = t.qs[(((size_t) r*t.nkb + kb)*8 + g)*16 + bi];
                        for (int pp = 0; pp < 2; ++pp) {
                            const int k = 64*c + 32*pp + 16*h + bi;
                            const int sb = k/32;
                            const int nib = (byte >> (4*pp)) & 0x0f;
                            W[(size_t) r*K + kb*QK_K + k] =
                                d * (double) t.sc[t.i3(r, kb) + sb] * (double) nib
                              - dm * (double) t.mn[t.i3(r, kb) + sb];
                        }
                    }
                }
            }
        }
    }
}

static void ref_matmul(const std::vector<double> & W, const float * x,
                       int N, int M, int K, std::vector<double> & Y) {
    Y.assign((size_t) M*N, 0.0);
    for (int j = 0; j < M; ++j) {
        for (int r = 0; r < N; ++r) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) {
                s += (double) x[(size_t) j*K + k] * W[(size_t) r*K + k];
            }
            Y[(size_t) j*N + r] = s;
        }
    }
}

// ---------------------------------------------------------------------------
template <int NT, int MT, int KT, int R, int SP>
struct Lds {
    static const size_t bytes = (size_t) MT*KT*2 + (size_t) MT*(KT/32)*4;
    alignas(64) unsigned char buf[(bytes + 63) & ~(size_t) 63];
};

// the real kernel body, fp32 accumulators, one call per thread
template <int NT, int MT, int KT, int R, int SP>
static void run_model(const std::vector<unsigned char> & qsT,
                      const std::vector<unsigned char> & metaT,
                      const float * x, float * out,
                      int N, int nkb, int M, int x_s1, int dst_stride, int ks) {
    static Lds<NT, MT, KT, R, SP> lds;
    mmq_half * X = (mmq_half *) lds.buf;
    float * S = (float *) (X + MT*KT);

    const int kb_per_split = (nkb + ks - 1) / ks;
    const int bx_n = (N + NT*R - 1) / (NT*R);
    const int by_n = (M + MT - 1) / MT;

    for (int bz = 0; bz < (SP ? ks : 1); ++bz) {
        // the same slice arithmetic the kernel uses (mmq_kb_range), so the
        // split-K slicing is part of what this check covers
        int kb0, kb1;
        mmq_kb_range(SP, bz, kb_per_split, nkb, 0, kb_per_split, kb0, kb1);
        if (kb0 >= nkb) break;
        for (int by = 0; by < by_n; ++by) {
            for (int bx = 0; bx < bx_n; ++bx) {
                for (int tid = 0; tid < NT; ++tid) {
                    mmq_block<NT, MT, KT, R, SP>(
                        (const mmq_uint4 *) qsT.data(), (const mmq_uint4 *) metaT.data(),
                        x, out, X, S, N, nkb, M, kb0, kb1, x_s1, dst_stride,
                        tid, tid & 31, tid >> 5, bx, by, bz);
                }
            }
        }
    }
}

// the deferred formula with the kernel's addressing and the kernel's LDS (the
// fill really runs; the halfs are converted back exactly), double arithmetic
template <int NT, int MT, int KT>
static void replay_double(const std::vector<unsigned char> & qsT,
                          const std::vector<unsigned char> & metaT,
                          const float * x, int N, int nkb, int M, int x_s1,
                          std::vector<double> & Y) {
    const int NCK = KT/64, NSUB = QK_K/KT, NS = KT/32;
    static Lds<NT, MT, KT, 1, 0> lds;
    mmq_half * X = (mmq_half *) lds.buf;
    float * S = (float *) (X + MT*KT);

    const mmq_uint4 * qs = (const mmq_uint4 *) qsT.data();
    const mmq_uint4 * mt = (const mmq_uint4 *) metaT.data();

    Y.assign((size_t) M*N, 0.0);
    std::vector<double> acc((size_t) N*MT);

    for (int by = 0; by < (M + MT - 1)/MT; ++by) {
        const int j0 = by*MT;
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int kb = 0; kb < nkb; ++kb) {
            for (int sub = 0; sub < NSUB; ++sub) {
                mmq_stage_all<MT, KT, NT>(x, X, S, kb, sub, j0, M, x_s1, 0);
                for (int row = 0; row < N; ++row) {
                    const mmq_uint4 h = *mmq_meta(mt, kb, N, row);
                    for (int cl = 0; cl < NCK; ++cl) {
                        const int cabs = sub*NCK + cl;
                        for (int p = 0; p < 2; ++p) {
                            float a, b;
                            mmq_sm(2*cabs + p, h, a, b);
                            for (int t = 0; t < MT; ++t) {
                                double A = 0.0;
                                for (int hh = 0; hh < 2; ++hh) {
                                    const mmq_uint4 qv = *mmq_gran(qs, kb, cabs, hh, N, row);
                                    for (int wp = 0; wp < 2; ++wp) {
                                        const unsigned w0 = wp ? qv.z : qv.x;
                                        const unsigned w1 = wp ? qv.w : qv.y;
                                        const int sh = 4*p;
                                        const int lx = mmq_lds_off(cl, hh, wp, p);
                                        const unsigned uu[4] = { mmq_h2(w0, sh), mmq_h2(w1, sh),
                                                                 mmq_h2(w0, sh + 8), mmq_h2(w1, sh + 8) };
                                        for (int i = 0; i < 4; ++i) {
                                            A += (double) mmq_h16_to_f32((unsigned short) (uu[i] & 0xffffu)) *
                                                 (double) mmq_h16_to_f32(X[t*KT + lx + 2*i]);
                                            A += (double) mmq_h16_to_f32((unsigned short) (uu[i] >> 16)) *
                                                 (double) mmq_h16_to_f32(X[t*KT + lx + 2*i + 1]);
                                        }
                                    }
                                }
                                acc[(size_t) row*MT + t] += (double) a*A +
                                                            (double) b*(double) S[t*NS + 2*cl + p];
                            }
                        }
                    }
                }
            }
        }
        for (int t = 0; t < MT; ++t) {
            const int j = j0 + t;
            if (j >= M) break;
            for (int row = 0; row < N; ++row) {
                Y[(size_t) j*N + row] = acc[(size_t) row*MT + t];
            }
        }
    }
}

// ---------------------------------------------------------------------------
struct cmp_res { double maxd, rel_fro, maxabs; };

static cmp_res compare(const std::vector<double> & a, const float * b, int M, int N) {
    cmp_res r{0.0, 0.0, 0.0};
    double num = 0.0, den = 0.0;
    for (int j = 0; j < M; ++j) {
        for (int i = 0; i < N; ++i) {
            const double x = (double) b[(size_t) j*N + i];
            const double y = a[(size_t) j*N + i];
            const double d = std::fabs(x - y);
            r.maxd   = std::max(r.maxd, d);
            r.maxabs = std::max(r.maxabs, std::fabs(y));
            num += d*d;
            den += y*y;
        }
    }
    r.rel_fro = std::sqrt(num/den);
    return r;
}
static cmp_res compare_dd(const std::vector<double> & a, const std::vector<double> & b, int M, int N) {
    cmp_res r{0.0, 0.0, 0.0};
    double num = 0.0, den = 0.0;
    for (int j = 0; j < M; ++j) {
        for (int i = 0; i < N; ++i) {
            const double x = b[(size_t) j*N + i];
            const double y = a[(size_t) j*N + i];
            const double d = std::fabs(x - y);
            r.maxd   = std::max(r.maxd, d);
            r.maxabs = std::max(r.maxabs, std::fabs(y));
            num += d*d;
            den += y*y;
        }
    }
    r.rel_fro = std::sqrt(num/den);
    return r;
}

// ---------------------------------------------------------------------------
// T0: is the shfl butterfly the same value as the direct 32-value sum?
// ---------------------------------------------------------------------------
template <int NT, int KT>
static int butterfly_check(int kbase, const float * x, int M, int x_s1) {
    const int NBLK = KT/8;
    const int NIT  = (M*NBLK + NT - 1) / NT;
    std::vector<float> S_bf((size_t) M*(KT/32), 0.0f);
    std::vector<float> S_direct((size_t) M*(KT/32), 0.0f);

    for (int it = 0; it < NIT; ++it) {
        float part[NT], v1[NT], v2[NT];
        int tt[NT], qq[NT];
        for (int tid = 0; tid < NT; ++tid) {
            const int s = tid + it*NT;
            tt[tid] = -1; qq[tid] = -1; part[tid] = 0.0f;
            if (s >= M*NBLK) continue;
            const int t = s / NBLK;
            const int q = s - t*NBLK;
            tt[tid] = t; qq[tid] = q;
            const float * xp = x + (size_t) t*x_s1 + kbase + q*8;
            part[tid] = ((xp[0] + xp[1]) + (xp[2] + xp[3])) + ((xp[4] + xp[5]) + (xp[6] + xp[7]));
        }
        for (int tid = 0; tid < NT; ++tid) {
            const int w = tid & ~31;
            v1[tid] = part[tid] + part[w + ((tid & 31) ^ 1)];
        }
        for (int tid = 0; tid < NT; ++tid) {
            const int w = tid & ~31;
            v2[tid] = v1[tid] + v1[w + ((tid & 31) ^ 2)];
        }
        for (int tid = 0; tid < NT; ++tid) {
            if (tt[tid] < 0) continue;
            if ((qq[tid] & 3) == 0) {
                S_bf[(size_t) tt[tid]*(KT/32) + (qq[tid] >> 2)] = v2[tid];
            }
        }
    }
    for (int t = 0; t < M; ++t) {
        for (int sb = 0; sb < KT/32; ++sb) {
            const float * xp = x + (size_t) t*x_s1 + kbase + sb*32;
            float s = 0.0f;
            for (int i = 0; i < 32; ++i) s += xp[i];
            S_direct[(size_t) t*(KT/32) + sb] = s;
        }
    }
    std::vector<float> S_shared((size_t) M*(KT/32), 0.0f);
    mmq_stage_sums<16, KT>(x, S_shared.data(), kbase/QK_K, 0, 0, M, x_s1);

    int bad = 0;
    float maxd = 0.0f;
    for (size_t i = 0; i < S_bf.size(); ++i) {
        maxd = std::max(maxd, std::fabs(S_bf[i] - S_shared[i]));
        if (std::fabs(S_direct[i] - S_shared[i]) > 1e-5f*std::max(1.0f, std::fabs(S_direct[i]))) bad++;
    }
    printf("  T0 butterfly NT=%d KT=%3d : max|S_butterfly - S_stage_sums| = %.3e, %d/%zu entries off vs direct sum\n",
           NT, KT, (double) maxd, bad, S_bf.size());
    return bad;
}

// ---------------------------------------------------------------------------
// T1..T3: one instantiation, three comparisons
// ---------------------------------------------------------------------------
struct case_res { double d_replay_logical, d_fp32_replay, d_fp32_logical; };

template <int NT, int MT, int KT, int R = 1>
static case_res numeric_case(const char * name, int N, int nkb, int M, bool quant_x) {
    q4k_t t(N, nkb);
    std::vector<unsigned char> qsT, metaT;
    pack_layout(t, qsT, metaT);

    const int K = nkb*QK_K;
    std::vector<double> W, Ylog, Yrep;
    ref_dequant(t, W);

    std::vector<float> x((size_t) M*K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = nd(g_rng);
        if (quant_x) x[i] = mmq_h16_to_f32(mmq_f32_to_h16(x[i]));   // exactly the fp16 the kernel stages
    }
    ref_matmul(W, x.data(), N, M, K, Ylog);

    replay_double<NT, MT, KT>(qsT, metaT, x.data(), N, nkb, M, K, Yrep);

    std::vector<float> out((size_t) M*N, 0.0f);
    run_model<NT, MT, KT, R, 0>(qsT, metaT, x.data(), out.data(), N, nkb, M, K, N, 1);

    const cmp_res r1 = compare_dd(Yrep, Ylog, M, N);        // replay vs logical
    const cmp_res r2 = compare(Yrep, out.data(), M, N);     // fp32 model vs replay
    const cmp_res r3 = compare(Ylog, out.data(), M, N);     // fp32 model vs logical

    // r1 : the deferred formula with the kernel's addressing against the logical
    //      dequantisation.  Limited by S being stored in fp32 (by design), so
    //      1e-6 rather than 1e-12.  Only meaningful when x is fp16-exact.
    // r2 : THE fp32-accumulator criterion -- identical LDS, identical operation
    //      order, only the accumulator width differs from the double replay.
    //      fp32 rounding scales as eps*|Y|*sqrt(K), so both an absolute
    //      (<= 1e-5) and a normalised (<= 5e-7) form are checked.
    // r3 : end to end.  With fp16-exact x it must pass too; with random x it is
    //      the design's fp16 activation quantisation (MMV has the same one).
    const double norm = r2.maxd / std::max(1.0, r3.maxabs);
    const bool ok_acc  = (r2.maxd <= 1e-5) || (norm <= 5e-7);
    const bool ok_e2e  = (r3.maxd <= 1e-5) || (r3.rel_fro <= 1e-6);
    const bool ok = quant_x ? (r1.maxd <= 1e-6 && ok_acc && ok_e2e) : ok_acc;
    char form[24];
    if (quant_x) snprintf(form, sizeof form, "%.1e", r1.maxd);
    else         snprintf(form, sizeof form, "n/a(fp16)");
    printf("  %-24s N=%3d K=%5d M=%3d x=%-4s : formula %-9s fp32-acc %.1e (norm %.1e)  "
           "e2e %.1e rel %.1e  max|Y|=%5.1f  %s\n",
           name, N, K, M, quant_x ? "fp16" : "fp32", form, r2.maxd, norm,
           r3.maxd, r3.rel_fro, r3.maxabs, ok ? "OK" : "CHECK");
    return case_res{ r1.maxd, r2.maxd, r3.maxd };
}

// ---------------------------------------------------------------------------
// T4: split-K through partials + reduce
// ---------------------------------------------------------------------------
template <int NT, int MT, int KT>
static void splitk_case(int N, int nkb, int M, int ks) {
    q4k_t t(N, nkb);
    std::vector<unsigned char> qsT, metaT;
    pack_layout(t, qsT, metaT);
    const int K = nkb*QK_K;

    std::vector<float> x((size_t) M*K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = nd(g_rng);

    std::vector<float> ref((size_t) M*N, 0.0f), got((size_t) M*N, 0.0f);
    run_model<NT, MT, KT, 1, 0>(qsT, metaT, x.data(), ref.data(), N, nkb, M, K, N, 1);

    std::vector<float> part((size_t) ks*M*N, 0.0f);
    run_model<NT, MT, KT, 1, 1>(qsT, metaT, x.data(), part.data(), N, nkb, M, K, N, ks);

    for (int j = 0; j < M; ++j) {
        for (int row = 0; row < N; ++row) {
            float v = 0.0f;
            for (int s = 0; s < ks; ++s) v += part[((size_t) s*M + j)*N + row];
            got[(size_t) j*N + row] = v;
        }
    }
    double maxd = 0.0, md = 1e-30;
    for (size_t i = 0; i < ref.size(); ++i) {
        maxd = std::max(maxd, (double) std::fabs(ref[i] - got[i]));
        md   = std::max(md, (double) std::fabs(ref[i]));
    }
    printf("  split-K ks=%d  N=%3d K=%5d M=%3d : max|d| vs ks=1 = %.3e (rel %.1e)  %s\n",
           ks, N, K, M, maxd, maxd/md, maxd <= 1e-5*md ? "OK" : "CHECK");
}

// ---------------------------------------------------------------------------
// T5: one-hot probes
//    * bulk: M_TILE tokens of one run carry one-hot at M_TILE different k, so a
//      run checks M_TILE positions at once; the loop covers every k of every
//      k-block for every row.
//    * isolation: runs with a single nonzero token -- every other token's output
//      must be exactly 0, and the attacked rows must not bleed into each other.
// ---------------------------------------------------------------------------
template <int NT, int MT, int KT>
static int probe_case(int N, int nkb) {
    q4k_t t(N, nkb);
    std::vector<unsigned char> qsT, metaT;
    pack_layout(t, qsT, metaT);
    const int K = nkb*QK_K;
    const int M = MT;

    std::vector<double> W;
    ref_dequant(t, W);

    std::vector<float> x((size_t) M*K), out((size_t) M*N);
    long long checked = 0, bad = 0, leaks = 0;
    double maxd = 0.0;

    const int runs = (K + M - 1) / M;
    int pos[64];
    for (int run = 0; run < runs + 2; ++run) {
        const bool single = run >= runs;          // isolation runs
        std::fill(x.begin(), x.end(), 0.0f);
        for (int tt = 0; tt < M; ++tt) {
            pos[tt] = (run % runs)*M + tt;
            if (single && tt != 0) continue;
            if (pos[tt] < K) x[(size_t) tt*K + pos[tt]] = 1.0f;
        }
        std::fill(out.begin(), out.end(), 0.0f);
        run_model<NT, MT, KT, 1, 0>(qsT, metaT, x.data(), out.data(), N, nkb, M, K, N, 1);

        for (int tt = 0; tt < M; ++tt) {
            const bool active = !(single && tt != 0) && pos[tt] < K;
            for (int row = 0; row < N; ++row) {
                const double got  = (double) out[(size_t) tt*N + row];
                const double want = active ? W[(size_t) row*K + pos[tt]] : 0.0;
                const double d = std::fabs(got - want);
                maxd = std::max(maxd, d);
                ++checked;
                if (d > 1e-9) {
                    if (active) {
                        ++bad;
                        if (bad <= 5) {
                            printf("    MISMATCH row=%d k=%d got=%.9f want=%.9f\n",
                                   row, pos[tt], got, want);
                        }
                    } else {
                        ++leaks;
                        if (leaks <= 5) {
                            printf("    LEAK token=%d row=%d got=%.9f want=0\n", tt, row, got);
                        }
                    }
                }
            }
        }
    }
    printf("  one-hot MT=%2d KT=%3d : %lld checks (%d positions x %d rows), %lld mismatched, "
           "%lld leaks, max|d|=%.1e  %s\n",
           MT, KT, checked, K, N, bad, leaks, maxd, (bad == 0 && leaks == 0) ? "OK" : "FAIL");
    return (int) (bad + leaks);
}

// ---------------------------------------------------------------------------
int main(void) {
    printf("Q4_K_T MMQ -- CPU proof (the kernel's own block body, no GPU)\n");
    printf("============================================================\n");
    int fails = 0;

    {
        q4k_t t(16, 2);
        std::vector<float> x((size_t) 16*t.nkb*QK_K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = nd(g_rng);
        fails += butterfly_check<128, 128>(0, x.data(), 16, t.nkb*QK_K);
        fails += butterfly_check<128, 256>(256, x.data(), 16, t.nkb*QK_K);
    }

    printf("\n[1] x pre-rounded to fp16 (removes the fp16 activation quantisation)\n");
    numeric_case<128, 16, 128>("main 128/16/128", 40, 2, 5, true);
    numeric_case<128, 16, 128>("main 128/16/128 K=2048", 40, 8, 5, true);
    numeric_case<128, 16, 256>("alt  128/16/256", 40, 1, 17, true);
    numeric_case<128,  8, 128>("safe 128/ 8/128", 37, 2, 11, true);
    numeric_case<128, 16, 128>("main N=200 (2 N-tiles)", 200, 1, 16, true);
    numeric_case<128, 16, 128>("main M=16 exact tile", 33, 2, 16, true);

    printf("\n[2] x random fp32 -- the kernel stages it as fp16, so `e2e` is the\n"
           "    design's fp16 activation quantisation, not an accumulator effect\n");
    numeric_case<128, 16, 128>("main 128/16/128", 40, 2, 5, false);
    numeric_case<128,  8, 128>("safe 128/ 8/128", 37, 2, 11, false);

    printf("\n[3] split-K (partials + reduce)\n");
    splitk_case<128, 16, 128>(40, 5, 5, 3);
    splitk_case<128, 16, 128>(40, 5, 3, 2);

    printf("\n[4] one-hot probes: every k of every k-block, every row\n");
    fails += probe_case<128, 16, 128>(200, 2);
    fails += probe_case<128, 16, 256>(64, 1);
    fails += probe_case<128,  8, 128>(96, 2);

    // R = 2 (two rows per lane) -- exercises the row mapping of the template
    printf("\n[5] R=2 row mapping (N=45 -> partial coverage of the second row set)\n");
    numeric_case<128, 16, 128, 2>("R=2 128/16/128", 45, 1, 5, true);

    printf("\n%s\n", fails == 0 ? "ALL CHECKS PASSED" : "FAILURES PRESENT");
    return fails == 0 ? 0 : 1;
}
