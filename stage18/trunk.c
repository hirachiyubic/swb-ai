// TokenNet の本体（pre-LN の Transformer 3 層と最後の LayerNorm）の順方向と逆方向を、CPU で速く計算する。
//
// - 局面ごとの長さのまま計算する（詰め物なし）。x は全局面のトークンを縦に並べた [M][256]、start[S+1] が局面の境目。
// - 行列積は、AMX-BF16 があればタイルで（掛ける 2 つを bf16 に丸め、足し込みは fp32）、なければ AVX-512 の fp32。
//   勾配は PyTorch の fp32 と、AVX-512 では丸め誤差の範囲で、AMX では bf16 の丸めの範囲で一致する（check_trunk.py）。
// - tr_forward が途中の値を取っておき、tr_backward がそれを使う。1 つの tr_t につき、順→逆の組は 1 つずつ。
//
// -DEMU を付けると、AMX の命令を普通の C で真似る（AMX のない機械で、AMX の道の計算が正しいかを確かめるため。遅い）。
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define D 256
#define FF 512
#define NH 8
#define HD 32
#define MAXL 256            // 1 局面のトークンの上限
#define UP(n, m) (((n) + (m) - 1) / (m) * (m))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define V __m512
#define LD _mm512_loadu_ps
#define ST _mm512_storeu_ps
#define SET _mm512_set1_ps
#define ADD _mm512_add_ps
#define MUL _mm512_mul_ps
#define FMA _mm512_fmadd_ps
#define AL __attribute__((aligned(64)))

static int AMX = -1;

#ifdef EMU
static __thread uint8_t TM[8][1024];
static inline void e_load(int t, const void *p, long s) { for (int i = 0; i < 16; i++) memcpy(TM[t] + 64 * i, (const char *)p + s * i, 64); }
static inline void e_store(int t, void *p, long s) { for (int i = 0; i < 16; i++) memcpy((char *)p + s * i, TM[t] + 64 * i, 64); }
static inline float bff(uint16_t x) { uint32_t u = (uint32_t)x << 16; float f; memcpy(&f, &u, 4); return f; }
static void e_dp(int c, int a, int b) {
    float *C = (float *)TM[c]; const uint16_t *A = (void *)TM[a], *B = (void *)TM[b];
    for (int m = 0; m < 16; m++) for (int k = 0; k < 16; k++) for (int n = 0; n < 16; n++)
        C[m * 16 + n] += bff(A[m * 32 + 2 * k]) * bff(B[k * 32 + 2 * n]) + bff(A[m * 32 + 2 * k + 1]) * bff(B[k * 32 + 2 * n + 1]);
}
#define TLOAD(t, p, s) e_load(t, p, s)
#define TSTORE(t, p, s) e_store(t, p, s)
#define TZERO(t) memset(TM[t], 0, 1024)
#define TDP(c, a, b) e_dp(c, a, b)
static void tiles_on(void) {}
static void tiles_off(void) {}
static inline __m256i half_bf(V x) {  // 最も近い偶数への丸め
    __m512i i = _mm512_castps_si512(x), odd = _mm512_and_si512(_mm512_srli_epi32(i, 16), _mm512_set1_epi32(1));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(i, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), odd)), 16));
}
static inline void to_bf(uint16_t *o, V a, V b) { _mm256_storeu_si256((void *)o, half_bf(a)); _mm256_storeu_si256((void *)(o + 16), half_bf(b)); }
#else
#define TLOAD(t, p, s) _tile_loadd(t, p, s)
#define TSTORE(t, p, s) _tile_stored(t, p, s)
#define TZERO(t) _tile_zero(t)
#define TDP(c, a, b) _tile_dpbf16ps(c, a, b)
static void tiles_on(void) {
    struct __attribute__((packed)) { uint8_t pal, start, r[14]; uint16_t colsb[16]; uint8_t rows[16]; } c;
    memset(&c, 0, sizeof c); c.pal = 1;
    for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = 16; }
    _tile_loadconfig(&c);
}
static void tiles_off(void) { _tile_release(); }
__attribute__((target("avx512bf16"))) static inline void to_bf(uint16_t *o, V a, V b) { _mm512_storeu_si512(o, (__m512i)_mm512_cvtne2ps_pbh(b, a)); }
#endif

static void *big(size_t n) {
    const size_t M = 2 << 20;
    void *p = NULL;
    n = UP(n + 1, M);
    if (posix_memalign(&p, M, n)) abort();
    madvise(p, n, MADV_HUGEPAGE);
    return p;
}

// ------------------------------------------------ 小さな計算
static inline V vexp(V x) {  // x <= 0
    x = _mm512_max_ps(x, SET(-87));
    V n = _mm512_roundscale_ps(MUL(x, SET(1.44269504f)), 8);
    V r = _mm512_fnmadd_ps(n, SET(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, SET(-2.12194440e-4f), r);
    V p = FMA(SET(1.9875691500e-4f), r, SET(1.3981999507e-3f));
    p = FMA(p, r, SET(8.3334519073e-3f)); p = FMA(p, r, SET(4.1665795894e-2f)); p = FMA(p, r, SET(1.6666665459e-1f));
    p = FMA(p, r, SET(0.5f)); p = FMA(p, r, SET(1.0f)); p = FMA(p, r, SET(1.0f));
    return _mm512_scalef_ps(p, n);
}
// 正規分布の Φ(x) と φ(x)（Abramowitz & Stegun 26.2.17、誤差 7.5e-8 以下）。gelu = xΦ、その微分 = Φ + xφ
static inline V phi_cdf(V x, V *pdf) {
    V a = _mm512_abs_ps(x), t = _mm512_div_ps(SET(1), FMA(a, SET(0.2316419f), SET(1)));
    V f = MUL(vexp(MUL(MUL(a, a), SET(-0.5f))), SET(0.3989422804f));
    V p = FMA(SET(1.330274429f), t, SET(-1.821255978f));
    p = FMA(p, t, SET(1.781477937f)); p = FMA(p, t, SET(-0.356563782f)); p = FMA(p, t, SET(0.319381530f));
    V q = MUL(MUL(p, t), f);
    *pdf = f;
    return _mm512_mask_sub_ps(q, _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GE_OQ), SET(1), q);
}
// LayerNorm：正規化した値を xh に、w・b を掛けた値を a に。1/σ を返す
static inline float norm_row(const float *x, const float *w, const float *b, float *xh, float *a) {
    V s = _mm512_setzero_ps(), q = s;
    for (int i = 0; i < D; i += 16) s = ADD(s, LD(x + i));
    V m = SET(_mm512_reduce_add_ps(s) / D);
    for (int i = 0; i < D; i += 16) { V d = _mm512_sub_ps(LD(x + i), m); q = FMA(d, d, q); }
    const float r = 1.0f / sqrtf(_mm512_reduce_add_ps(q) / D + 1e-5f);
    for (int i = 0; i < D; i += 16) { V h = MUL(_mm512_sub_ps(LD(x + i), m), SET(r)); if (xh) ST(xh + i, h); ST(a + i, FMA(h, LD(w + i), LD(b + i))); }
    return r;
}
// 逆向き：g = d/da → out += d/dx。gw・gb に w・b の勾配を足す
static inline void norm_back(const float *g, const float *xh, float r, const float *w, float *gw, float *gb, float *out) {
    float t[D] AL;
    V s = _mm512_setzero_ps(), q = s;
    for (int i = 0; i < D; i += 16) {
        V v = LD(g + i), h = LD(xh + i), u = MUL(v, LD(w + i));
        ST(gw + i, FMA(v, h, LD(gw + i))); ST(gb + i, ADD(v, LD(gb + i)));
        _mm512_store_ps(t + i, u); s = ADD(s, u); q = FMA(u, h, q);
    }
    V m = SET(_mm512_reduce_add_ps(s) / D), p = SET(_mm512_reduce_add_ps(q) / D), R = SET(r);
    for (int i = 0; i < D; i += 16) ST(out + i, FMA(R, _mm512_fnmadd_ps(p, LD(xh + i), _mm512_sub_ps(_mm512_load_ps(t + i), m)), LD(out + i)));
}

// ------------------------------------------------ 行列積：C[m×n] = (または +=) A[m×k] B[k×n]
// B は 16 列ずつの板に並べ直す。fp32 は [k][16]、bf16 は 2 行を組にした [k/2][16×2]。A は、AMX のとき bf16 にして幅を 32 の倍数にそろえる。
#define KP(k) UP(k, 32)
static inline size_t bsize(int k, int n) { return (size_t)KP(k) * UP(n, 16) * (AMX ? 2 : 4); }
static inline size_t asize(int m, int k) { return (size_t)UP(m, 16) * KP(k) * (AMX ? 2 : 4); }

static inline void transpose16(__m512i *r) {
    __m512i t[16], u[16];
    for (int i = 0; i < 16; i += 2) { t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]); t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]); }
    for (int i = 0; i < 16; i += 4) {
        u[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]); u[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
        u[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]); u[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }
    for (int i = 0; i < 4; i++) {
        __m512i a = _mm512_shuffle_i32x4(u[i], u[i + 4], 0x88), b = _mm512_shuffle_i32x4(u[i], u[i + 4], 0xdd);
        __m512i c = _mm512_shuffle_i32x4(u[i + 8], u[i + 12], 0x88), d = _mm512_shuffle_i32x4(u[i + 8], u[i + 12], 0xdd);
        r[i] = _mm512_shuffle_i32x4(a, c, 0x88); r[i + 8] = _mm512_shuffle_i32x4(a, c, 0xdd);
        r[i + 4] = _mm512_shuffle_i32x4(b, d, 0x88); r[i + 12] = _mm512_shuffle_i32x4(b, d, 0xdd);
    }
}
static inline __mmask16 msk(int n) { return n >= 16 ? 0xffff : n <= 0 ? 0 : (__mmask16)((1 << n) - 1); }
#define LM(n, p) _mm512_maskz_loadu_ps(msk(n), p)

// B = src（行 k・列 n、行の間隔 ld）
static void pack_b(const float *src, int k, int n, long ld, void *out) {
    if (!AMX) {
        float *o = out;
        for (int j = 0; j < n; j += 16) for (int i = 0; i < k; i++, o += 16) _mm512_store_ps(o, LM(n - j, src + i * ld + j));
        return;
    }
    const __m512i ix = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8, 23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    uint16_t *o = out;
    for (int j = 0; j < n; j += 16) for (int i = 0; i < KP(k); i += 2, o += 32) {
        uint16_t t[32] AL;
        to_bf(t, i < k ? LM(n - j, src + i * ld + j) : _mm512_setzero_ps(), i + 1 < k ? LM(n - j, src + (i + 1) * ld + j) : _mm512_setzero_ps());
        _mm512_store_si512(o, _mm512_permutexvar_epi16(ix, _mm512_load_si512(t)));
    }
}
// B = src の転置（src は行 n・列 k）
static void pack_bt(const float *src, int k, int n, long ld, void *out) {
    for (int j = 0; j < n; j += 16) {
        if (!AMX) {
            float *o = (float *)out + (long)j * KP(k);
            o = (float *)out + (long)j * k;
            for (int i = 0; i < k; i += 16) {
                __m512i r[16];
                for (int q = 0; q < 16; q++) r[q] = j + q < n ? _mm512_castps_si512(LM(k - i, src + (j + q) * ld + i)) : _mm512_setzero_si512();
                transpose16(r);
                for (int q = 0; q < MIN(16, k - i); q++) _mm512_store_si512(o + (i + q) * 16, r[q]);
            }
        } else {
            uint16_t *o = (uint16_t *)out + (long)j * KP(k);
            for (int i = 0; i < KP(k); i += 32) {
                __m512i r[16];
                for (int q = 0; q < 16; q++) {
                    if (j + q >= n) { r[q] = _mm512_setzero_si512(); continue; }
                    uint16_t t[32] AL;
                    const float *s = src + (j + q) * ld + i;
                    to_bf(t, LM(k - i, s), LM(k - i - 16, s + 16)); r[q] = _mm512_load_si512(t);
                }
                transpose16(r);
                for (int q = 0; q < 16; q++) _mm512_store_si512(o + i * 16 + q * 32, r[q]);
            }
        }
    }
}
typedef struct { const void *p; long ld; } a_t;
static a_t make_a(const float *src, int m, int k, long ld, void *buf) {
    if (!AMX) return (a_t){src, ld};
    uint16_t *o = buf; const int kp = KP(k);
    for (int i = 0; i < m; i++, o += kp) for (int j = 0; j < kp; j += 32) to_bf(o + j, LM(k - j, src + i * ld + j), LM(k - j - 16, src + i * ld + j + 16));
    const int z = UP(m, 16) - m;
    if (z) memset(o, 0, (size_t)z * kp * 2);
    return (a_t){buf, kp};
}
// A = src の転置（src は行 k・列 m）。buf は 2 倍の大きさ（fp32 の転置を置く）
static a_t make_at(const float *src, int m, int k, long ld, float *tmp, void *buf) {
    const int kp = UP(k, 16);
    for (int j = 0; j < k; j += 16) for (int i = 0; i < m; i += 16) {
        __m512i r[16];
        for (int q = 0; q < 16; q++) r[q] = j + q < k ? _mm512_castps_si512(LM(m - i, src + (j + q) * ld + i)) : _mm512_setzero_si512();
        transpose16(r);
        for (int q = 0; q < MIN(16, m - i); q++) _mm512_store_si512(tmp + (long)(i + q) * kp + j, r[q]);
    }
    return make_a(tmp, m, k, kp, buf);
}

static inline __attribute__((always_inline)) void ker(const int R, int k, const float *a, long la, const float *b0, const float *b1, float *c, long lc, int add, __mmask16 m0, __mmask16 m1) {
    V s[R], t[R];
    for (int r = 0; r < R; r++) s[r] = t[r] = _mm512_setzero_ps();
    for (int i = 0; i < k; i++) {
        V x = _mm512_load_ps(b0 + i * 16), y = _mm512_load_ps(b1 + i * 16);
#pragma GCC unroll 12
        for (int r = 0; r < R; r++) { V v = SET(a[r * la + i]); s[r] = FMA(v, x, s[r]); t[r] = FMA(v, y, t[r]); }
    }
#pragma GCC unroll 12
    for (int r = 0; r < R; r++) {
        float *o = c + r * lc;
        if (add) { s[r] = ADD(s[r], _mm512_maskz_loadu_ps(m0, o)); t[r] = ADD(t[r], _mm512_maskz_loadu_ps(m1, o + 16)); }
        _mm512_mask_storeu_ps(o, m0, s[r]); _mm512_mask_storeu_ps(o + 16, m1, t[r]);
    }
}
static void ker_any(int R, int k, const float *a, long la, const float *b0, const float *b1, float *c, long lc, int add, __mmask16 m0, __mmask16 m1) {
    switch (R) {
#define K1(n) case n: ker(n, k, a, la, b0, b1, c, lc, add, m0, m1); break;
        K1(1) K1(2) K1(3) K1(4) K1(5) K1(6) K1(7) K1(8) K1(9) K1(10) K1(11) K1(12)
    }
}
static void mm(int m, int n, int k, a_t A, const void *B, float *C, long lc, int add) {
    if (!AMX) {
        const float *a = A.p, *b = B;
        for (int k0 = 0; k0 < k; k0 += 256) {
            const int kk = MIN(256, k - k0), ad = add || k0;
            for (int j = 0; j < n; j += 32) {
                const float *b0 = b + (long)j * k + k0 * 16, *b1 = j + 16 < n ? b0 + 16L * k : b0;
                for (int i = 0; i < m;) {
                    int R = MIN(12, m - i);
                    if (m - i > 12 && m - i < 18) R = (m - i + 1) / 2;
                    ker_any(R, kk, a + i * A.ld + k0, A.ld, b0, b1, C + i * lc + j, lc, ad, msk(n - j), msk(n - j - 16));
                    i += R;
                }
            }
        }
        return;
    }
    const uint16_t *a = A.p, *b = B;
    const int kp = KP(k);
    const long as = A.ld * 2;
    float t[4][256] AL;
    for (int j = 0; j < n; j += 32) {
        const uint16_t *b0 = b + (long)j * kp, *b1 = b0 + 16L * kp;
        const int two = j + 16 < n;
        for (int i = 0; i < m; i += 32) {
            const int low = i + 16 < m;
            const uint16_t *a0 = a + i * A.ld, *a1 = a0 + 16 * A.ld;
            TZERO(0); TZERO(1); TZERO(2); TZERO(3);
            for (int q = 0; q < kp; q += 32) {
                TLOAD(4, a0 + q, as); TLOAD(6, b0 + q * 16, 64); TDP(0, 4, 6);
                if (two) { TLOAD(7, b1 + q * 16, 64); TDP(1, 4, 7); }
                if (low) { TLOAD(5, a1 + q, as); TDP(2, 5, 6); if (two) TDP(3, 5, 7); }
            }
            float *c = C + i * lc + j;
            if (!add && m - i >= 32 && n - j >= 32) { TSTORE(0, c, lc * 4); TSTORE(1, c + 16, lc * 4); TSTORE(2, c + 16 * lc, lc * 4); TSTORE(3, c + 16 * lc + 16, lc * 4); continue; }
            TSTORE(0, t[0], 64); if (two) TSTORE(1, t[1], 64);
            if (low) { TSTORE(2, t[2], 64); if (two) TSTORE(3, t[3], 64); }
            for (int r = 0; r < MIN(32, m - i); r++) for (int q = 0; q < 1 + two; q++) {
                V v = _mm512_load_ps(t[(r >= 16) * 2 + q] + (r & 15) * 16);
                const __mmask16 k1 = msk(n - j - q * 16); float *o = c + r * lc + q * 16;
                if (add) v = ADD(v, _mm512_maskz_loadu_ps(k1, o));
                _mm512_mask_storeu_ps(o, k1, v);
            }
        }
    }
}

// ------------------------------------------------ 重みと途中の値
#define NP 12
enum { N1W, N1B, QW, QB, OW, OB, N2W, N2B, UW, UB, DW, DB };
static const int SZ[NP] = {D, D, 3 * D * D, 3 * D, D *D, D, D, D, FF *D, FF, D *FF, D};
typedef struct { float *xh, *r, *qkv, *y, *xh2, *r2, *u; float **p; } keep_t;   // 1 層分。p は局面ごとの注意の重み [8][L][UP(L,16)]
typedef struct {
    int nl, M, S, cap, scap; long pcap;
    const int *start;
    int *own;
    const float **w;         // [nl*12 + 2]
    void **pf, **pb;         // 並べ直した重み（順・逆）、層ごとに q o u d
    keep_t *k;
    float *xf, *rf, *pbuf; long *po; float **pp;
    int nthr; float **g; long np; int *cut, ncut;
    double t[2];
} tr_t;

static int amx_on(void) {
#ifdef EMU
    return !getenv("NO_AMX");
#else
    __builtin_cpu_init();
    return !getenv("NO_AMX") && __builtin_cpu_supports("amx-tile") && __builtin_cpu_supports("amx-bf16") && __builtin_cpu_supports("avx512bf16") && !syscall(SYS_arch_prctl, 0x1023, 18);
#endif
}
int tr_amx(void) { return AMX == 1; }
tr_t *tr_new(int nl) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512dq")) return NULL;
    if (AMX < 0) AMX = amx_on();
    tr_t *t = calloc(1, sizeof *t);
    t->nl = nl; t->w = calloc(nl * NP + 2, sizeof *t->w); t->k = calloc(nl, sizeof *t->k);
    t->pf = calloc(nl * 4, sizeof(void *)); t->pb = calloc(nl * 4, sizeof(void *));
    for (int l = 0; l < nl; l++) for (int i = 0; i < 4; i++) { t->pf[l * 4 + i] = big(3 * D * D * 4); t->pb[l * 4 + i] = big(3 * D * D * 4); }
    t->np = 2 * D; for (int l = 0; l < nl; l++) for (int i = 0; i < NP; i++) t->np += SZ[i];
    return t;
}
void tr_free(tr_t *t) {
    for (int l = 0; l < t->nl; l++) {
        keep_t *k = t->k + l;
        for (int i = 0; i < 4; i++) { free(t->pf[l * 4 + i]); free(t->pb[l * 4 + i]); }
        free(k->xh); free(k->r); free(k->qkv); free(k->y); free(k->xh2); free(k->r2); free(k->u);
        if (t->pp) free(t->pp[l]);
    }
    for (int i = 0; i < t->nthr; i++) free(t->g[i]);
    free(t->pf); free(t->pb); free(t->k); free(t->pp); free(t->g); free(t->w); free(t->xf); free(t->rf); free(t->cut); free(t->po); free(t);
}
long tr_nparam(const tr_t *t) { return t->np; }

typedef struct { float *a, *c, *h; void *A, *B; float *T; int cap; } wk_t;   // スレッドごとの作業場所
static __thread wk_t W;
static void room(int m) {
    m = UP(m, 32) + 32;
    if (W.cap >= m) return;
    if (W.a) { free(W.a); free(W.c); free(W.h); free(W.A); free(W.B); free(W.T); }
    W.cap = m;
    W.a = big((size_t)m * FF * 4); W.c = big((size_t)m * 3 * D * 4); W.h = big((size_t)m * FF * 4);
    W.A = big((size_t)m * 3 * D * 4); W.B = big((size_t)m * 3 * D * 4); W.T = big((size_t)m * 3 * D * 4 + 3 * D * UP(m, 32) * 4L);
}
#define TASK 384            // 1 つのかたまりのトークンの数

static void plan(tr_t *t) {
    if (t->scap < t->S) { free(t->cut); free(t->po); t->scap = 2 * t->S; t->cut = malloc((t->scap + 1) * sizeof(int)); t->po = malloc((t->scap + 1) * sizeof(long)); }
    t->ncut = 0; t->cut[0] = 0; t->po[0] = 0;
    for (int s = 0, c = 0; s < t->S; s++) {
        const int L = t->start[s + 1] - t->start[s];
        t->po[s + 1] = t->po[s] + (long)NH * L * UP(L, 16);
        c += L;
        if (c >= TASK || s == t->S - 1) { t->cut[++t->ncut] = s + 1; c = 0; }
    }
}
static void softmax(const float *s, int L, float *p) {  // s を 1/√32 倍してから
    V mx = SET(-1e30f), sum = _mm512_setzero_ps();
    for (int j = 0; j < L; j += 16) mx = _mm512_mask_max_ps(mx, msk(L - j), mx, LD(s + j));
    V top = SET(_mm512_reduce_max_ps(mx));
    for (int j = 0; j < L; j += 16) { V v = _mm512_maskz_mov_ps(msk(L - j), vexp(MUL(_mm512_sub_ps(LD(s + j), top), SET(0.176776695f)))); sum = ADD(sum, v); ST(p + j, v); }
    V iv = SET(1.0f / _mm512_reduce_add_ps(sum));
    for (int j = 0; j < L; j += 16) ST(p + j, MUL(LD(p + j), iv));
}
// 1 局面の注意。q は [L][3D]、y は [L][D]。P を渡せば重みを取っておく
static void attend(const float *q, int L, float *y, float *P) {
    const int L16 = UP(L, 16);
    float *tmp = W.T;
    for (int h = 0; h < NH; h++) {
        const float *Q = q + h * HD, *K = Q + D, *U = K + D;
        float *p = P ? P + (long)h * L * L16 : tmp;
        pack_bt(K, HD, L, 3 * D, W.B);
        mm(L, L, HD, make_a(Q, L, HD, 3 * D, W.A), W.B, p, L16, 0);
        for (int i = 0; i < L; i++) softmax(p + i * L16, L, p + i * L16);
        pack_b(U, L, HD, 3 * D, W.B);
        mm(L, HD, L, make_a(p, L, L, L16, W.A), W.B, y + h * HD, D, 0);
    }
}
static void attend_back(const float *q, int L, const float *gy, const float *P, float *gq) {
    const int L16 = UP(L, 16);
    float *ds = W.T, *tr = ds + (long)L16 * L16;
    for (int h = 0; h < NH; h++) {
        const float *Q = q + h * HD, *K = Q + D, *U = K + D, *g = gy + h * HD, *p = P + (long)h * L * L16;
        float *gQ = gq + h * HD, *gK = gQ + D, *gU = gK + D;
        pack_b(g, L, HD, D, W.B);                                             // dV = Pᵀ dY
        mm(L, HD, L, make_at(p, L, L, L16, tr, W.A), W.B, gU, 3 * D, 0);
        pack_bt(U, HD, L, 3 * D, W.B);                                        // dP = dY Vᵀ
        mm(L, L, HD, make_a(g, L, HD, D, W.A), W.B, ds, L16, 0);
        for (int i = 0; i < L; i++) {                                         // dS = P(dP - ΣP dP)/√32
            V s = _mm512_setzero_ps(); float *d = ds + i * L16; const float *pi = p + i * L16;
            for (int j = 0; j < L; j += 16) s = _mm512_mask3_fmadd_ps(LD(d + j), LD(pi + j), s, msk(L - j));
            V m = SET(_mm512_reduce_add_ps(s));
            for (int j = 0; j < L; j += 16) ST(d + j, MUL(MUL(LD(pi + j), _mm512_sub_ps(LD(d + j), m)), SET(0.176776695f)));
        }
        pack_b(K, L, HD, 3 * D, W.B);                                         // dQ = dS K
        mm(L, HD, L, make_a(ds, L, L, L16, W.A), W.B, gQ, 3 * D, 0);
        pack_b(Q, L, HD, 3 * D, W.B);                                         // dK = dSᵀ Q
        mm(L, HD, L, make_at(ds, L, L, L16, tr, W.A), W.B, gK, 3 * D, 0);
    }
}
static inline void add_bias(float *c, int m, int n, const float *b) { for (int i = 0; i < m; i++) for (int k = 0; k < n; k += 16) ST(c + (long)i * n + k, ADD(LD(c + (long)i * n + k), LD(b + k))); }
static inline void sum_rows(const float *c, int m, int n, float *b) { for (int i = 0; i < m; i++) for (int k = 0; k < n; k += 16) ST(b + k, ADD(LD(b + k), LD(c + (long)i * n + k))); }
static inline void add_to(float *x, const float *c, long n) { for (long i = 0; i < n; i += 16) ST(x + i, ADD(LD(x + i), LD(c + i))); }

static void fwd_task(tr_t *t, float *x, int s0, int s1, int keep) {
    const int *st = t->start, a0 = st[s0], m = st[s1] - a0;
    room(m);
    x += (long)a0 * D;
    for (int l = 0; l < t->nl; l++) {
        const float **w = t->w + l * NP; keep_t *k = t->k + l; void **pf = t->pf + l * 4;
        float *qkv = keep ? k->qkv + (long)a0 * 3 * D : W.c, *y = keep ? k->y + (long)a0 * D : W.h, *u = keep ? k->u + (long)a0 * FF : W.c;
        for (int i = 0; i < m; i++) { float r = norm_row(x + (long)i * D, w[N1W], w[N1B], keep ? k->xh + (long)(a0 + i) * D : NULL, W.a + (long)i * D); if (keep) k->r[a0 + i] = r; }
        mm(m, 3 * D, D, make_a(W.a, m, D, D, W.A), pf[0], qkv, 3 * D, 0); add_bias(qkv, m, 3 * D, w[QB]);
        for (int s = s0; s < s1; s++) attend(qkv + (long)(st[s] - a0) * 3 * D, st[s + 1] - st[s], y + (long)(st[s] - a0) * D, keep ? t->pp[l] + t->po[s] : NULL);
        mm(m, D, D, make_a(y, m, D, D, W.A), pf[1], W.a, D, 0); add_bias(W.a, m, D, w[OB]); add_to(x, W.a, (long)m * D);
        for (int i = 0; i < m; i++) { float r = norm_row(x + (long)i * D, w[N2W], w[N2B], keep ? k->xh2 + (long)(a0 + i) * D : NULL, W.a + (long)i * D); if (keep) k->r2[a0 + i] = r; }
        mm(m, FF, D, make_a(W.a, m, D, D, W.A), pf[2], u, FF, 0); add_bias(u, m, FF, w[UB]);
        for (long i = 0; i < (long)m * FF; i += 16) { V v = LD(u + i), f; ST(W.h + i, MUL(v, phi_cdf(v, &f))); }
        mm(m, D, FF, make_a(W.h, m, FF, FF, W.A), pf[3], W.a, D, 0); add_bias(W.a, m, D, w[DB]); add_to(x, W.a, (long)m * D);
    }
    const float **w = t->w + t->nl * NP;
    for (int i = 0; i < m; i++) { float r = norm_row(x + (long)i * D, w[0], w[1], keep ? t->xf + (long)(a0 + i) * D : NULL, x + (long)i * D); if (keep) t->rf[a0 + i] = r; }
}
// 重みの勾配 G[out×in] += dCᵀ A
static void grad_w(const float *dc, const float *a, int m, int out, int in, float *G) {
    pack_b(a, m, in, in, W.B);
    mm(out, in, m, make_at(dc, out, m, out, W.T, W.A), W.B, G, in, 1);
}
static void bwd_task(tr_t *t, float *g, int s0, int s1, float *G) {  // g：入りは d/d出力、出は d/d入力
    const int *st = t->start, a0 = st[s0], m = st[s1] - a0;
    room(m);
    g += (long)a0 * D;
    float *gw[NP], *q = G + t->np - 2 * D;
    const float **w = t->w + t->nl * NP;
    for (int i = 0; i < m; i++) {
        float *r = g + (long)i * D, o[D] AL = {0};
        norm_back(r, t->xf + (long)(a0 + i) * D, t->rf[a0 + i], w[0], q, q + D, o); memcpy(r, o, sizeof o);
    }
    for (int l = t->nl - 1; l >= 0; l--) {
        w = t->w + l * NP; keep_t *k = t->k + l; void **pb = t->pb + l * 4;
        q -= 0; for (int i = 0; i < NP; i++) gw[i] = NULL;
        long at = 0; for (int j = 0; j < l; j++) for (int i = 0; i < NP; i++) at += SZ[i];
        for (int i = 0; i < NP; i++) { gw[i] = G + at; at += SZ[i]; }
        // 後半：x + Down(gelu(Up(norm x)))
        const float *u = k->u + (long)a0 * FF, *y = k->y + (long)a0 * D, *qkv = k->qkv + (long)a0 * 3 * D;
        mm(m, FF, D, make_a(g, m, D, D, W.A), pb[3], W.c, FF, 0);
        for (long i = 0; i < (long)m * FF; i += 16) { V v = LD(u + i), f, c = phi_cdf(v, &f); ST(W.h + i, MUL(v, c)); ST(W.c + i, MUL(LD(W.c + i), FMA(v, f, c))); }
        grad_w(g, W.h, m, D, FF, gw[DW]); sum_rows(g, m, D, gw[DB]);
        for (int i = 0; i < m; i++) for (int j = 0; j < D; j += 16) ST(W.a + (long)i * D + j, FMA(LD(k->xh2 + (long)(a0 + i) * D + j), LD(w[N2W] + j), LD(w[N2B] + j)));
        grad_w(W.c, W.a, m, FF, D, gw[UW]); sum_rows(W.c, m, FF, gw[UB]);
        mm(m, D, FF, make_a(W.c, m, FF, FF, W.A), pb[2], W.a, D, 0);
        for (int i = 0; i < m; i++) norm_back(W.a + (long)i * D, k->xh2 + (long)(a0 + i) * D, k->r2[a0 + i], w[N2W], gw[N2W], gw[N2B], g + (long)i * D);
        // 前半：x + Out(注意(norm x))
        grad_w(g, y, m, D, D, gw[OW]); sum_rows(g, m, D, gw[OB]);
        mm(m, D, D, make_a(g, m, D, D, W.A), pb[1], W.a, D, 0);
        for (int s = s0; s < s1; s++) attend_back(qkv + (long)(st[s] - a0) * 3 * D, st[s + 1] - st[s], W.a + (long)(st[s] - a0) * D, t->pp[l] + t->po[s], W.c + (long)(st[s] - a0) * 3 * D);
        for (int i = 0; i < m; i++) for (int j = 0; j < D; j += 16) ST(W.a + (long)i * D + j, FMA(LD(k->xh + (long)(a0 + i) * D + j), LD(w[N1W] + j), LD(w[N1B] + j)));
        grad_w(W.c, W.a, m, 3 * D, D, gw[QW]); sum_rows(W.c, m, 3 * D, gw[QB]);
        mm(m, D, 3 * D, make_a(W.c, m, 3 * D, 3 * D, W.A), pb[0], W.a, D, 0);
        for (int i = 0; i < m; i++) norm_back(W.a + (long)i * D, k->xh + (long)(a0 + i) * D, k->r[a0 + i], w[N1W], gw[N1W], gw[N1B], g + (long)i * D);
    }
}

// 重みを読み直す。w は層ごとに n1.w n1.b qkv.w qkv.b out.w out.b n2.w n2.b up.w up.b down.w down.b、最後に norm.w norm.b
void tr_weights(tr_t *t, const float **w, int back) {
    memcpy(t->w, w, (t->nl * NP + 2) * sizeof *w);
#pragma omp parallel for collapse(2) schedule(dynamic)
    for (int l = 0; l < t->nl; l++) for (int i = 0; i < 4; i++) {
        static const int id[4] = {QW, OW, UW, DW}, out[4] = {3 * D, D, FF, D}, in[4] = {D, D, D, FF};
        const float *s = w[l * NP + id[i]];
        pack_bt(s, in[i], out[i], in[i], t->pf[l * 4 + i]);
        if (back) pack_b(s, out[i], in[i], in[i], t->pb[l * 4 + i]);
    }
}
// x[M×256] をその場で書き換える
int tr_forward(tr_t *t, float *x, const int *start, int S, int keep) {
    const int M = start[S];
    for (int s = 0; s < S; s++) if (start[s + 1] - start[s] > MAXL || start[s + 1] <= start[s]) return 1;
    t->M = M; t->S = S; t->start = start;
    plan(t);
    if (keep) {
        if (t->cap < M) {
            t->cap = M + M / 4;
            const long c = t->cap;
            for (int l = 0; l < t->nl; l++) {
                keep_t *k = t->k + l;
                free(k->xh); free(k->r); free(k->qkv); free(k->y); free(k->xh2); free(k->r2); free(k->u);
                k->xh = big(c * D * 4); k->r = big(c * 4); k->qkv = big(c * 3 * D * 4); k->y = big(c * D * 4); k->xh2 = big(c * D * 4); k->r2 = big(c * 4); k->u = big(c * FF * 4);
            }
            free(t->xf); free(t->rf); t->xf = big(c * D * 4); t->rf = big(c * 4);
        }
        if (!t->pp) t->pp = calloc(t->nl, sizeof *t->pp);
        if (t->pcap < t->po[S]) { t->pcap = t->po[S] * 5 / 4; for (int l = 0; l < t->nl; l++) { free(t->pp[l]); t->pp[l] = big(t->pcap * 4); } }
    }
#pragma omp parallel
    {
        const unsigned cs = _mm_getcsr(); _mm_setcsr(cs | 0x8040);
        if (AMX) tiles_on();
#pragma omp for schedule(dynamic)
        for (int c = 0; c < t->ncut; c++) fwd_task(t, x, t->cut[c], t->cut[c + 1], keep);
        if (AMX) tiles_off();
        _mm_setcsr(cs);
    }
    return 0;
}
// g[M×256]：d損失/d出力 → d損失/d入力（その場で）。grad[np] に、重みの勾配を tr_weights と同じ順で書く
void tr_backward(tr_t *t, float *g, float *grad) {
    const int n = omp_get_max_threads();
    if (t->nthr < n) { t->g = realloc(t->g, n * sizeof *t->g); for (int i = t->nthr; i < n; i++) t->g[i] = big(t->np * 4); t->nthr = n; }
#pragma omp parallel num_threads(n)
    {
        const int me = omp_get_thread_num(), nt = omp_get_num_threads();
        const unsigned cs = _mm_getcsr(); _mm_setcsr(cs | 0x8040);
        memset(t->g[me], 0, t->np * 4);
        if (AMX) tiles_on();
#pragma omp for schedule(dynamic)
        for (int c = 0; c < t->ncut; c++) bwd_task(t, g, t->cut[c], t->cut[c + 1], t->g[me]);
        if (AMX) tiles_off();
#pragma omp for schedule(static)
        for (long b = 0; b < (t->np + 4095) / 4096; b++) {
            const long lo = b * 4096, hi = MIN(t->np, lo + 4096);
            memcpy(grad + lo, t->g[0] + lo, (hi - lo) * 4);
            for (int i = 1; i < nt; i++) for (long j = lo; j < hi; j++) grad[j] += t->g[i][j];
        }
        _mm_setcsr(cs);
    }
}
