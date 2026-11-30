// QB-I / 3: cost of metadata unpacking - Q4_K (get_scale_min_k4) vs a flat
//         12-bit packing of pairs sc|(m<<6) (as QB66, 12 B per 256 weights).
//
// Build (MSVC, as in bench/qb):
//   cmd /c '"...vcvars64.bat" >nul && cl /O2 /FAs /Fa:pd_pack.asm pd_pack.cpp /Fe:pd_pack.exe'
// Run: pd_pack.exe   (prints ns per superblock and checksums; asm is counted by qi3_pack_count.py)
//
// Contains:
//   unpack_q4k     - exactly llama.cpp get_scale_min_k4 for j=0..7 (8 groups)
//   unpack_q4k_vec - same Q4_K layout, 4 fields per 32-bit AND (byte-SIMD)
//   unpack_12_pair - QB66: 12-bit field, 16-bit load with shift 0/4
//   unpack_12_3dw  - "clean" 12-bit unpack from 3 dwords
//   mean_q_grp     - Sum(q) over 32 nibbles of one group (price of mean(q))
//   dot4_q4        - reference hot loop: scalar 4-bit dot product over 256 weights

#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

// ---------------------------------------------------------------- Q4_K -------
static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 4] >> 6) << 4);
    }
}

__declspec(noinline) void unpack_q4k(const uint8_t *scales, uint8_t *sc, uint8_t *mn) {
    for (int j = 0; j < 8; ++j) get_scale_min_k4(j, scales, &sc[j], &mn[j]);
}

// ------------------------------------------- Q4_K, byte-SIMD -----------------
// Same Q4_K layout, but 4 fields are handled by one 32-bit AND: exactly what a
// 12-bit packing cannot do (its fields are not byte aligned).
__declspec(noinline) void unpack_q4k_vec(const uint8_t *p, uint8_t *sc, uint8_t *mn) {
    uint32_t a, b, c;
    memcpy(&a, p + 0, 4); memcpy(&b, p + 4, 4); memcpy(&c, p + 8, 4);
    const uint32_t sc_lo = a & 0x3F3F3F3Fu;
    const uint32_t mn_lo = b & 0x3F3F3F3Fu;
    const uint32_t hi6   = (a & 0xC0C0C0C0u) >> 2;
    const uint32_t sc_hi = (c & 0x0F0F0F0Fu) | hi6;
    const uint32_t mn_hi = ((c >> 4) & 0x0F0F0F0Fu) | hi6;
    for (int i = 0; i < 4; ++i) {
        sc[i]     = (uint8_t) ((sc_lo >> (8 * i)) & 0xFFu);
        sc[4 + i] = (uint8_t) ((sc_hi >> (8 * i)) & 0xFFu);
        mn[i]     = (uint8_t) ((mn_lo >> (8 * i)) & 0xFFu);
        mn[4 + i] = (uint8_t) ((mn_hi >> (8 * i)) & 0xFFu);
    }
}

// ---------------------------------------------------- 12 bit, paired (QB66) --
__declspec(noinline) void unpack_12_pair(const uint8_t *p, uint8_t *sc, uint8_t *mn) {
    for (int g = 0; g < 8; ++g) {
        const uint32_t boff = (3u * g) >> 1;
        const uint32_t sh   = (g & 1u) ? 4u : 0u;
        const uint32_t raw  = *(const uint16_t *) (p + boff);
        const uint32_t f    = (raw >> sh) & 0xFFFu;
        sc[g] = (uint8_t) (f & 63u);
        mn[g] = (uint8_t) (f >> 6);
    }
}

// ------------------------------------------- 12 bit, "clean" 3 dwords --------
__declspec(noinline) void unpack_12_3dw(const uint8_t *p, uint8_t *sc, uint8_t *mn) {
    uint32_t w0, w1, w2;
    memcpy(&w0, p + 0, 4); memcpy(&w1, p + 4, 4); memcpy(&w2, p + 8, 4);
    uint32_t v[8];
    v[0] =  w0                       & 0xFFFu;
    v[1] = (w0 >> 12)                & 0xFFFu;
    v[2] = ((w0 >> 24) | (w1 << 8))  & 0xFFFu;
    v[3] = (w1 >>  4)                & 0xFFFu;
    v[4] = (w1 >> 16)                & 0xFFFu;
    v[5] = ((w1 >> 28) | (w2 << 4))  & 0xFFFu;
    v[6] = (w2 >>  8)                & 0xFFFu;
    v[7] = (w2 >> 20)                & 0xFFFu;
    for (int g = 0; g < 8; ++g) { sc[g] = (uint8_t) (v[g] & 63u); mn[g] = (uint8_t) (v[g] >> 6); }
}

// ------------------------------------------- Sum(q) over 32 nibbles ----------
__declspec(noinline) uint32_t mean_q_grp(const uint32_t *q4) {
    uint32_t s = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t lo = q4[i] & 0x0F0F0F0Fu;
        const uint32_t hi = (q4[i] >> 4) & 0x0F0F0F0Fu;
        s += ((lo * 0x01010101u) >> 24) + ((hi * 0x01010101u) >> 24);
    }
    return s;
}

// ------------------------------------------- reference hot loop: dot4 on 256 -
__declspec(noinline) float dot4_q4(const uint8_t *qs /* 128 B */, const float *x /* 256 */) {
    float acc = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const uint32_t b = qs[i];
        acc += (float) (b & 0xF) * x[2 * i] + (float) (b >> 4) * x[2 * i + 1];
    }
    return acc;
}

// ------------------------------------------------------------------ bench ----
static double now_ns(void) {
    static LARGE_INTEGER f = {{0}};
    LARGE_INTEGER t;
    if (f.QuadPart == 0) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return 1e9 * (double) t.QuadPart / (double) f.QuadPart;
}

static uint8_t g_meta[12 * 1024];
static uint8_t g_qs[128 * 1024];
static float   g_x[256];
static uint8_t g_sc[8], g_mn[8];

#define REPS 20000
#define NSB  1024

int main(void) {
    for (int i = 0; i < (int) sizeof(g_meta); ++i) g_meta[i] = (uint8_t) (i * 37 + 11);
    for (int i = 0; i < (int) sizeof(g_qs); ++i)   g_qs[i]   = (uint8_t) (i * 53 + 7);
    for (int i = 0; i < 256; ++i) g_x[i] = 0.001f * i;
    volatile uint32_t sink = 0;
    volatile float fsink = 0.0f;

    const char *names[4] = {"unpack_q4k       (get_scale_min_k4)",
                            "unpack_q4k_vec   (byte-SIMD, same layout)",
                            "unpack_12_pair   (QB66 12-bit, 16-bit load)",
                            "unpack_12_3dw    (clean 12-bit, 3 dwords)"};
    for (int mode = 0; mode < 4; ++mode) {
        double t0 = now_ns();
        uint32_t acc = 0;
        for (int r = 0; r < REPS; ++r) {
            for (int b = 0; b < NSB; ++b) {
                const uint8_t *p = g_meta + 12 * b;
                if (mode == 0)      unpack_q4k(p, g_sc, g_mn);
                else if (mode == 1) unpack_q4k_vec(p, g_sc, g_mn);
                else if (mode == 2) unpack_12_pair(p, g_sc, g_mn);
                else                unpack_12_3dw(p, g_sc, g_mn);
                acc += g_sc[0] + g_mn[7];
            }
        }
        double t1 = now_ns();
        sink += acc;
        printf("%-46s %8.2f ns/superblock (256 w)  acc=%u\n",
               names[mode], (t1 - t0) / ((double) REPS * NSB), acc);
    }

    {
        double t0 = now_ns();
        uint32_t acc = 0;
        for (int r = 0; r < REPS; ++r)
            for (int b = 0; b < NSB; ++b)
                for (int g = 0; g < 8; ++g)
                    acc += mean_q_grp((const uint32_t *) (g_qs + 128 * b + 16 * g));
        double t1 = now_ns();
        sink += acc;
        printf("%-46s %8.2f ns/superblock (8 groups)  acc=%u\n",
               "mean_q_grp x8 (Sum(q), 32 nibbles/group)",
               (t1 - t0) / ((double) REPS * NSB), acc);
    }

    {
        double t0 = now_ns();
        float acc = 0.0f;
        for (int r = 0; r < REPS / 20; ++r)
            for (int b = 0; b < NSB; ++b)
                acc += dot4_q4(g_qs + 128 * b, g_x);
        double t1 = now_ns();
        fsink += acc;
        printf("%-46s %8.2f ns/superblock (256 w), REPS/20\n",
               "dot4_q4 (scalar 4-bit dot product)",
               (t1 - t0) / ((double) (REPS / 20) * NSB));
    }
    printf("sink=%u %f\n", (unsigned) sink, (double) fsink);
    return 0;
}
