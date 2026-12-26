// 2 層の網（入力 → H1 → H2、どちらも ReLU）の順伝播と微分を、AMX-BF16 とキャッシュの大きさに合わせてまとめて計算する。
//
// - 局面を 256 個ずつの塊に分け、1 つのスレッドが 1 つの塊を最後の層まで続けて計算する（途中の値が L2 から出ない）。
// - 行列は 1KB のタイルに並べて持つ。A: 16 行 × 32 列、B: 32 行を 2 行ずつ組にした 16 組 × 16 列、C: fp32 の 16 × 16。
// - 重みの勾配は、出力を L2 に入る大きさに区切り、全部の局面を足し終えてから 1 回だけ書く。
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define UP(n, m) (((n) + (m) - 1) / (m))
#define T 1024          // 1 タイルの大きさ
#define CH 256          // 塊の局面の数
#define D 32            // カードの表の幅
#define KT 16           // 掛け算を続ける長さ（タイル）。B の 2 列分が L1 に入る
#define NB 32           // 出力の区切り（タイル）
#define GH 16           // 勾配の区切り（行のタイル）
typedef struct __attribute__((packed)) { uint8_t pal, start, r[14]; uint16_t colsb[16]; uint8_t rows[16]; } cfg_t;

typedef struct {
    long S;                                        // 局面の数
    const int64_t *idx;                            // 使う行（NULL = 先頭から）
    long nu; const uint8_t *u8[2]; long uld[2], un[2];  // 0〜255 の入力（列の数は 32 の倍数）
    const float *tab; const int16_t *tok; long tw, ns, k, nb; const long *bl;  // カードの表引き（tab = NULL で無し）
    long back;                                     // 1 = 結果を idx の行へ戻す（idx を計算の順番としてだけ使う）
} in_t;

// 行（列の組）の間隔。L2 は 128KB ごとに同じ場所を使うので、16 タイルの奇数倍にそろえて、続く 16 行が別々の場所に散るようにする
long st(long n) { n = UP(n, 16); return (n | 1) * 16; }

int amx_init(void) { return (int)syscall(SYS_arch_prctl, 0x1023, 18); }

// 0 に近すぎる数（計算が 100 倍ほど遅い）を 0 とみなす。スレッドごとの設定なので、全部のスレッドで呼ぶ
void flush_tiny(void) {
#pragma omp parallel
    _mm_setcsr(_mm_getcsr() | 0x8040);
}

static void tiles_on(void) {
    cfg_t c; memset(&c, 0, sizeof c); c.pal = 1;
    for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = 16; }
    _tile_loadconfig(&c);
}

// 2MB ページの場所を取る（4KB ページだと、番地の変換と L2 の当たり外れで掛け算が遅くなる）
void *huge(size_t n) {
    const size_t M = 2 << 20;
    n = UP(n, M) * M;
    uint8_t *p = mmap(NULL, n + M, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) abort();
    p = (uint8_t *)(UP((uintptr_t)p, M) * M);
    madvise(p, n, MADV_HUGEPAGE);
    return p;
}

// スレッドごとの作業場所。使い回す（毎回取り直すと、ページの割り当てで遅くなる）
static uint8_t *scratch(int which, size_t n) {
    static __thread struct { uint8_t *p; size_t n; } s[8];
    if (s[which].n < n) { s[which].p = huge(n); s[which].n = n; }  // 大きさは数回で決まるので、前の場所は返さない
    return s[which].p;
}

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

static inline __m512i bf2(const float *p) { return (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(p + 16), _mm512_loadu_ps(p)); }
static inline __m512i pair(const uint16_t *a, const uint16_t *b) {  // 2 行を 1 組に
    return _mm512_or_si512(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *)a)), _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i *)b)), 16));
}
static inline __m256i bf1(const float *p) { return (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(p)); }

// 重み W[H×K]（行の間隔 ld、H と K は 16・32 の倍数）を B の形に。fwd: 出力 = H の向き、bwd: 出力 = K の向き。[列の組][掛ける向き] の順
void pack_fwd(const float *W, long ld, long H, long K, long k_at, long k_all, uint8_t *out) {
#pragma omp parallel for schedule(static)
    for (long h = 0; h < H / 16; h++)
        for (long k = 0; k < K / 32; k++) {
            __m512i r[16];
            for (int i = 0; i < 16; i++) r[i] = bf2(W + (h * 16 + i) * ld + k * 32);
            transpose16(r);
            uint8_t *o = out + (h * k_all + k_at + k) * T;
            for (int i = 0; i < 16; i++) _mm512_store_si512(o + 64 * i, r[i]);
        }
}
void pack_bwd(const float *W, long ld, long H, long K, uint8_t *out) {
#pragma omp parallel for schedule(static)
    for (long k = 0; k < K / 16; k++)
        for (long h = 0; h < H / 32; h++) {
            uint8_t *o = out + (k * st(H / 32) + h) * T;
            for (int i = 0; i < 16; i++) {
                const float *p = W + (h * 32 + 2 * i) * ld + k * 16;
                _mm512_store_si512(o + 64 * i, _mm512_or_si512(_mm512_cvtepu16_epi32(bf1(p)), _mm512_slli_epi32(_mm512_cvtepu16_epi32(bf1(p + ld)), 16)));
            }
        }
}

// C[nm×nn] = A[nm×nk] B[nk×nn]（数はタイル、nm と nn は偶数）。as・bs = 次の行（列の組）までのタイルの数
// how: 0 = 全部、1 = 行 2 つごとに Z[i][k]、2 = 列 2 つごとに Z[k][j] が 0 の k を飛ばす（中身が全部 0）、3 = Z[i][j] が 0 の出力を計算しない。zs = Z の行の間隔
static void gemm(const uint8_t *A, long as, const uint8_t *B, long bs, long nm, long nn, long nk, float *C, int how, const uint8_t *Z, long zs) {
    static __thread int16_t list[64][1026];
    int16_t at[64];
    long nl = how == 1 ? nm / 2 : how == 2 ? nn / 2 : 1;
    if (nk > 1024 || nl > 64) abort();
    for (long l = 0; l < nl; l++) {
        long z = 0;
        for (long k = 0; k < nk; k++) { list[l][z] = k; z += how == 1 ? Z[l * zs + k] : how == 2 ? Z[k * zs + l] : 1; }
        list[l][z] = 32767; at[l] = 0;
    }
    for (long k0 = 0; k0 < nk; k0 += KT) {
        long k1 = MIN(nk, k0 + KT);
        for (long j = 0; j < nn; j += 2) {
            const uint8_t *b0 = B + j * bs * T, *b1 = b0 + bs * T;
            for (long i = 0; i < nm; i += 2) {
                if (how == 3 && !Z[i / 2 * zs + j / 2]) continue;
                const uint8_t *a0 = A + i * as * T, *a1 = a0 + as * T;
                float *c0 = C + (i * nn + j) * 256, *c1 = c0 + 256, *c2 = c0 + nn * 256, *c3 = c2 + 256;
                long l = how == 1 ? i / 2 : how == 2 ? j / 2 : 0;
                const int16_t *p = list[l] + at[l];
                if (k0) { if (*p >= k1) continue; _tile_loadd(0, c0, 64); _tile_loadd(1, c1, 64); _tile_loadd(2, c2, 64); _tile_loadd(3, c3, 64); }
                else { _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3); }
                for (; *p < k1; p++) {
                    long k = *p;
                    _tile_loadd(6, b0 + k * T, 64); _tile_loadd(4, a0 + k * T, 64); _tile_dpbf16ps(0, 4, 6);
                    _tile_loadd(7, b1 + k * T, 64); _tile_dpbf16ps(1, 4, 7);
                    _tile_loadd(5, a1 + k * T, 64); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
                }
                _tile_stored(0, c0, 64); _tile_stored(1, c1, 64); _tile_stored(2, c2, 64); _tile_stored(3, c3, 64);
            }
        }
        for (long l = 0; l < nl; l++) while (list[l][at[l]] < k1) at[l]++;
    }
}

// 塊の局面の数。少ないときは、全部のスレッドに仕事が行き渡るように小さく分ける
static long chunk(long S) { long c = UP(S, 2 * omp_get_max_threads()); return c >= CH ? CH : c <= 32 ? 32 : UP(c, 32) * 32; }

// 32 行 × K 列（bf16、行の間隔 ld 列）から、A の形（行 = 局面）、B の形（掛ける向き = 局面）、A の転置の形（行 = 列、掛ける向き = 局面）を作る
static void to_a(const uint16_t *X, long ld, long nk, uint8_t *A, long as) {
    for (int g = 0; g < 2; g++)
        for (int i = 0; i < 16; i++)
            for (long k = 0; k < nk; k++) _mm512_store_si512(A + (g * as + k) * T + 64 * i, _mm512_load_si512(X + (g * 16 + i) * ld + 32 * k));
}
static void to_b(const uint16_t *X, long ld, long K, uint8_t *B, long bs) {
    for (long c = 0; c < K / 16; c++)
        for (int i = 0; i < 16; i++) _mm512_stream_si512((__m512i *)(B + c * bs * T + 64 * i), pair(X + 2 * i * ld + c * 16, X + (2 * i + 1) * ld + c * 16));
}
static void to_at(const uint16_t *X, long ld, long K, uint8_t *A, long as) {
    for (long c = 0; c < K / 16; c++) {
        __m512i r[16];
        for (int i = 0; i < 16; i++) r[i] = pair(X + 2 * i * ld + c * 16, X + (2 * i + 1) * ld + c * 16);
        transpose16(r);
        for (int i = 0; i < 16; i++) _mm512_stream_si512((__m512i *)(A + c * as * T + 64 * i), r[i]);
    }
}

long in_cols(const in_t *q) { long K = 0; for (long s = 0; s < q->nu; s++) K += q->un[s]; return K + (q->tab ? (q->nb + q->k) * D : 0); }

// z[32 列ごと] = 0 でない値があるか。空の枠（番号 0）は表の 0 行目を引いて 0 にする（その分はバイアスに足してある）
static void in_row(const in_t *q, long i, uint16_t *o, uint8_t *z) {
    long r = q->idx ? q->idx[i] : i;
    const __m512 c = _mm512_set1_ps(1.0f / 255);
    for (long s = 0; s < q->nu; s++) {
        const uint8_t *u = q->u8[s] + r * q->uld[s];
        for (long k = 0; k < q->un[s]; k += 32, o += 32) {
            *z++ |= !_mm256_testz_si256(_mm256_loadu_si256((const __m256i *)(u + k)), _mm256_loadu_si256((const __m256i *)(u + k)));
            __m512 a = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(u + k)))), b = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(u + k + 16))));
            _mm512_store_si512(o, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(b, c), _mm512_mul_ps(a, c)));
        }
    }
    if (!q->tab) return;
    const int16_t *t = q->tok + r * q->tw, *b = t + q->ns;
    for (long j = 0; j < q->nb; j++, o += D) {
        __m512 s0 = _mm512_setzero_ps(), s1 = s0, f = _mm512_set1_ps(0.25f);
        for (long e = 0; e < q->bl[j]; e++) { const float *p = q->tab + (long)b[e] * D; s0 = _mm512_add_ps(s0, _mm512_loadu_ps(p)); s1 = _mm512_add_ps(s1, _mm512_loadu_ps(p + 16)); }
        _mm512_store_si512(o, (__m512i)_mm512_cvtne2ps_pbh(_mm512_mul_ps(s1, f), _mm512_mul_ps(s0, f)));
        b += q->bl[j]; *z++ = 1;
    }
    const __m512 e0 = _mm512_loadu_ps(q->tab), e1 = _mm512_loadu_ps(q->tab + 16);
    for (long j = 0; j < q->k; j++, o += D, z++) {
        const float *p = q->tab + (long)t[j] * D;
        if (t[j]) { *z = 1; _mm512_store_si512(o, (__m512i)_mm512_cvtne2ps_pbh(_mm512_sub_ps(_mm512_loadu_ps(p + 16), e1), _mm512_sub_ps(_mm512_loadu_ps(p), e0))); }
        else _mm512_store_si512(o, _mm512_setzero_si512());
    }
}

// 局面を「中身のある最後の枠」の順に並べる（空の枠が同じタイルに集まり、飛ばせる所が増える）。idx = 使う行（NULL = 全部）
void order(const int16_t *tok, long tw, long ns, long S, const int64_t *idx, int64_t *out) {
    int16_t *key = (int16_t *)scratch(5, S * 2);
#pragma omp parallel for schedule(static)
    for (long i = 0; i < S; i++) {
        const int16_t *t = tok + (idx ? idx[i] : i) * tw; long k = ns;
        while (k && !t[k - 1]) k--;
        key[i] = k;
    }
    long at[1025] = {0};
    if (ns > 1023) abort();
    for (long i = 0; i < S; i++) at[key[i] + 1]++;
    for (long k = 0; k <= ns; k++) at[k + 1] += at[k];
    for (long i = 0; i < S; i++) out[at[key[i]]++] = idx ? idx[i] : i;
}

// 順伝播。out[S×H2] に H2 の値。学習のとき（XB あり）は、微分で使う入力と H1 を B の形で、H1 > 0 の印を m1 に残す
void mlp_fwd(const in_t *q, long H1, long H2, const uint8_t *W1, const float *b1, const uint8_t *W2, const float *b2,
             float *out, uint8_t *XB, uint8_t *HB, uint16_t *m1, uint8_t *Z0) {
    long S = q->S, K = in_cols(q), nk = K / 32, n1 = H1 / 16, n2 = H2 / 16, sb = UP(S, 32), ks = st(nk), l1 = st(H1 / 32), ss = st(sb), ch = chunk(S);
#pragma omp parallel
    {
        tiles_on();
        uint8_t *A = scratch(0, CH / 16 * ks * T), *A1 = scratch(1, CH / 16 * l1 * T);
        uint16_t *X = (uint16_t *)scratch(2, 32 * MIN(1L << 20, (K > H1 ? K : H1)) * 2);
        float *C = (float *)scratch(3, CH * (long)(H1 > H2 ? H1 : H2) * 4);
#pragma omp for schedule(dynamic, 1)
        for (long c = 0; c < UP(S, ch); c++) {
            long s0 = c * ch, n = MIN(ch, S - s0), g = UP(n, 32), nm = g * 2;
            uint8_t zz[CH / 32 * 1024], *Z = Z0 ? Z0 + s0 / 32 * nk : zz;
            memset(Z, 0, g * nk);
            for (long i = 0; i < g; i++) {
                for (int r = 0; r < 32; r++)
                    if (i * 32 + r < n) in_row(q, s0 + i * 32 + r, X + r * K, Z + i * nk); else memset(X + r * K, 0, K * 2);
                to_a(X, K, nk, A + i * 2 * ks * T, ks);
                if (XB) to_b(X, K, K, XB + (s0 / 32 + i) * T, ss);
            }
            for (long j = 0; j < n1; j += NB) {   // 出力を L2 に入る大きさに区切る
                long nn = MIN(NB, n1 - j);
                gemm(A, ks, W1 + j * ks * T, ks, nm, nn, nk, C, 1, Z, nk);
                for (long i = 0; i < n; i++) {
                    uint8_t *a = A1 + (i / 16) * l1 * T + 64 * (i % 16);
                    for (long t = 0; t < nn; t += 2) {
                        __m512 y[2];
                        for (int e = 0; e < 2; e++) {
                            y[e] = _mm512_add_ps(_mm512_load_ps(C + ((i / 16) * nn + t + e) * 256 + 16 * (i % 16)), _mm512_loadu_ps(b1 + (j + t + e) * 16));
                            __mmask16 m = _mm512_cmp_ps_mask(y[e], _mm512_setzero_ps(), _CMP_GT_OQ);
                            y[e] = _mm512_maskz_mov_ps(m, y[e]);
                            if (m1) m1[(s0 + i) * n1 + j + t + e] = m;
                        }
                        _mm512_store_si512(a + ((j + t) / 2) * T, (__m512i)_mm512_cvtne2ps_pbh(y[1], y[0]));
                    }
                }
            }
            for (long i = n; i < nm * 16; i++)
                for (long t = 0; t < H1 / 32; t++) memset(A1 + ((i / 16) * l1 + t) * T + 64 * (i % 16), 0, 64);
            if (HB)
                for (long i = 0; i < g; i++) {
                    for (int r = 0; r < 32; r++)
                        for (long t = 0; t < H1 / 32; t++)
                            _mm512_store_si512(X + r * H1 + 32 * t, i * 32 + r < n ? _mm512_load_si512(A1 + ((i * 2 + r / 16) * l1 + t) * T + 64 * (r % 16)) : _mm512_setzero_si512());
                    to_b(X, H1, H1, HB + (s0 / 32 + i) * T, ss);
                }
            gemm(A1, l1, W2, l1, nm, n2, H1 / 32, C, 0, NULL, 0);
            for (long i = 0; i < n; i++)
                for (long t = 0; t < n2; t++)
                    _mm512_storeu_ps(out + (q->back ? q->idx[s0 + i] : s0 + i) * H2 + t * 16, _mm512_max_ps(_mm512_setzero_ps(), _mm512_add_ps(_mm512_load_ps(C + ((i / 16) * n2 + t) * 256 + 16 * (i % 16)), _mm512_loadu_ps(b2 + t * 16))));
        }
        _mm_sfence(); _tile_release();
    }
}

// 勾配 G[H×K] = Σ局面 d x。DT = A の転置の形の d、XB = B の形の x。G は列の区切りごとに別の行列へ書く
static void grad(const uint8_t *DT, const uint8_t *XB, long sb, long H, long K, long ng, float *const *G, const long *gld, const long *gn, const uint8_t *Z) {
    long nh = H / 16, nc = K / 16, hb = UP(nh, GH), cb = UP(nc, NB);
#pragma omp for schedule(dynamic, 1) collapse(2)
    for (long a = 0; a < hb; a++)
        for (long b = 0; b < cb; b++) {
            float *C = (float *)scratch(4, GH * NB * T);
            long ss = st(sb);
            long h0 = a * GH, nm = MIN(GH, nh - h0), c0 = b * NB, nn = MIN(NB, nc - c0);
            gemm(DT + h0 * ss * T, ss, XB + c0 * ss * T, ss, nm, nn, sb, C, Z ? 2 : 0, Z ? Z + c0 / 2 : NULL, nc / 2);
            for (long i = 0; i < nm; i++)
                for (int r = 0; r < 16; r++) {
                    long s = 0, at = 0;
                    for (long t = 0; t < nn; t++) {
                        long col = (c0 + t) * 16;
                        while (col >= at + gn[s]) at += gn[s++];
                        _mm512_storeu_ps(G[s] + ((h0 + i) * 16 + r) * gld[s] + col - at, _mm512_load_ps(C + (i * nn + t) * 256 + 16 * r));
                    }
                }
        }
}

// 微分。d2[S×H2] = 損失を H2 の値で微分したもの、h2 = そのときの値。W1b は入力の後ろ E 列（カードの表）だけ
void mlp_bwd(const in_t *q, long H1, long H2, const float *d2, const float *h2, const uint16_t *m1, const uint8_t *W2b, const uint8_t *W1b, long E,
             const uint8_t *XB, const uint8_t *HB, uint8_t *DT1, uint8_t *DT2, long ng, float *const *G1, const long *gld, const long *gn, float *G2,
             float *gb1, float *gb2, float *gtab, long rows, const uint8_t *Z) {
    long S = q->S, K = in_cols(q), n1 = H1 / 16, sb = UP(S, 32), ne = E / 16, l1 = st(H1 / 32), l2 = st(H2 / 32), ss = st(sb), ch = chunk(S);
    int nt = omp_get_max_threads();
    long w = H1 + H2 + (W1b ? rows * D : 0);
    static float *sum; static size_t sum_n;
    if (sum_n < (size_t)nt * w) { free(sum); sum_n = nt * w; sum = aligned_alloc(64, UP(sum_n * 4, 64) * 64); }
#pragma omp parallel num_threads(nt)
    {
        tiles_on();
        float *s1 = sum + omp_get_thread_num() * w, *s2 = s1 + H1, *st = s2 + H2;
        memset(s1, 0, w * 4);
        uint8_t *A = scratch(0, CH / 16 * l2 * T), *A1 = scratch(1, CH / 16 * l1 * T);
        uint16_t *X = (uint16_t *)scratch(2, 32 * H1 * 2);
        float *C = (float *)scratch(3, CH * (H1 > E ? H1 : E) * 4);
#pragma omp for schedule(dynamic, 1)
        for (long c = 0; c < UP(S, ch); c++) {
            long s0 = c * ch, n = MIN(ch, S - s0), g = UP(n, 32), nm = g * 2;
            for (long i = 0; i < g; i++) {
                for (int r = 0; r < 32; r++) {
                    uint16_t *o = X + r * H2;
                    if (i * 32 + r >= n) { memset(o, 0, H2 * 2); continue; }
                    const float *d = d2 + (s0 + i * 32 + r) * H2, *h = h2 + (s0 + i * 32 + r) * H2;
                    for (long t = 0; t < H2; t += 32) {
                        __m512 y[2];
                        for (int e = 0; e < 2; e++) {
                            y[e] = _mm512_maskz_loadu_ps(_mm512_cmp_ps_mask(_mm512_loadu_ps(h + t + 16 * e), _mm512_setzero_ps(), _CMP_GT_OQ), d + t + 16 * e);
                            _mm512_storeu_ps(s2 + t + 16 * e, _mm512_add_ps(_mm512_loadu_ps(s2 + t + 16 * e), y[e]));
                        }
                        _mm512_store_si512(o + t, (__m512i)_mm512_cvtne2ps_pbh(y[1], y[0]));
                    }
                }
                to_a(X, H2, H2 / 32, A + i * 2 * l2 * T, l2);
                to_at(X, H2, H2, DT2 + (s0 / 32 + i) * T, ss);
            }
            for (long j = 0; j < n1; j += NB) {
                long nn = MIN(NB, n1 - j);
                gemm(A, l2, W2b + j * l2 * T, l2, nm, nn, H2 / 32, C, 0, NULL, 0);
                for (long i = 0; i < n; i++) {
                    uint8_t *a = A1 + (i / 16) * l1 * T + 64 * (i % 16);
                    for (long t = 0; t < nn; t += 2) {
                        __m512 y[2];
                        for (int e = 0; e < 2; e++) {
                            float *p = s1 + (j + t + e) * 16;
                            y[e] = _mm512_maskz_load_ps(m1[(s0 + i) * n1 + j + t + e], C + ((i / 16) * nn + t + e) * 256 + 16 * (i % 16));
                            _mm512_storeu_ps(p, _mm512_add_ps(_mm512_loadu_ps(p), y[e]));
                        }
                        _mm512_store_si512(a + ((j + t) / 2) * T, (__m512i)_mm512_cvtne2ps_pbh(y[1], y[0]));
                    }
                }
            }
            for (long i = n; i < nm * 16; i++)
                for (long t = 0; t < H1 / 32; t++) memset(A1 + ((i / 16) * l1 + t) * T + 64 * (i % 16), 0, 64);
            for (long i = 0; i < g; i++) {
                for (int r = 0; r < 32; r++)
                    for (long t = 0; t < H1 / 32; t++)
                        _mm512_store_si512(X + r * H1 + 32 * t, i * 32 + r < n ? _mm512_load_si512(A1 + ((i * 2 + r / 16) * l1 + t) * T + 64 * (r % 16)) : _mm512_setzero_si512());
                to_at(X, H1, H1, DT1 + (s0 / 32 + i) * T, ss);
            }
            if (!W1b) continue;
            for (long j = 0; j < ne; j += NB) {   // カードの表の行へ配る（列の組 2 つ = 1 枠）
                long nn = MIN(NB, ne - j);
                gemm(A1, l1, W1b + j * l1 * T, l1, nm, nn, H1 / 32, C, 3, Z + s0 / 32 * (K / 32) + (K / 32 - ne / 2) + j / 2, K / 32);
                for (long i = 0; i < n; i++) {
                    const int16_t *t = q->tok + (q->idx ? q->idx[s0 + i] : s0 + i) * q->tw;
                    for (long e = 0; e < nn; e += 2) {
                        long f = (j + e) / 2;
                        const float *p = C + ((i / 16) * nn + e) * 256 + 16 * (i % 16);
                        __m512 y0 = _mm512_load_ps(p), y1 = _mm512_load_ps(p + 256);
                        const int16_t *b; long m;
                        if (f >= q->nb && !t[f - q->nb]) continue;
                        if (f < q->nb) {
                            b = t + q->ns; for (long z = 0; z < f; z++) b += q->bl[z];
                            m = q->bl[f]; y0 = _mm512_mul_ps(y0, _mm512_set1_ps(0.25f)); y1 = _mm512_mul_ps(y1, _mm512_set1_ps(0.25f));
                        } else {
                            b = t + f - q->nb; m = 1;
                            _mm512_storeu_ps(st, _mm512_sub_ps(_mm512_loadu_ps(st), y0)); _mm512_storeu_ps(st + 16, _mm512_sub_ps(_mm512_loadu_ps(st + 16), y1));
                        }
                        for (long z = 0; z < m; z++) {
                            float *o = st + (long)b[z] * D;
                            _mm512_storeu_ps(o, _mm512_add_ps(_mm512_loadu_ps(o), y0)); _mm512_storeu_ps(o + 16, _mm512_add_ps(_mm512_loadu_ps(o + 16), y1));
                        }
                    }
                }
            }
        }
        _mm_sfence();
#pragma omp barrier
        long one = H1;
        grad(DT2, HB, sb, H2, H1, 1, &G2, &one, &one, NULL);
        grad(DT1, XB, sb, H1, K, ng, G1, gld, gn, Z);
#pragma omp for schedule(static)
        for (long i = 0; i < w; i++) {
            float v = 0; for (int z = 0; z < nt; z++) v += sum[z * w + i];
            if (i < H1) gb1[i] = v; else if (i < H1 + H2) gb2[i - H1] = v; else gtab[i - H1 - H2] = v;
        }
        _tile_release();
    }
}

// 1 層だけの掛け算 out[S×O] = x[S×H] W^T（W は pack_fwd の形、O は 32 の倍数）
void lin_fwd(long S, long H, long O, const float *x, const uint8_t *W, float *out) {
    long lh = st(H / 32), no = O / 16;
#pragma omp parallel
    {
        tiles_on();
        uint8_t *A = scratch(0, CH / 16 * lh * T);
        float *C = (float *)scratch(3, CH * O * 4);
#pragma omp for schedule(dynamic, 1)
        for (long c = 0; c < UP(S, CH); c++) {
            long s0 = c * CH, n = MIN(CH, S - s0), nm = UP(n, 32) * 2;
            for (long i = 0; i < nm * 16; i++)
                for (long t = 0; t < H / 32; t++)
                    _mm512_store_si512(A + (i / 16 * lh + t) * T + 64 * (i % 16), i < n ? bf2(x + (s0 + i) * H + t * 32) : _mm512_setzero_si512());
            gemm(A, lh, W, lh, nm, no, H / 32, C, 0, NULL, 0);
            for (long i = 0; i < n; i++)
                for (long t = 0; t < no; t++) _mm512_storeu_ps(out + (s0 + i) * O + t * 16, _mm512_load_ps(C + (i / 16 * no + t) * 256 + 16 * (i % 16)));
        }
        _tile_release();
    }
}

// その微分。d[S×O] から dx[S×H] = d W（Wb は pack_bwd の形）と G[O×H] = d^T x。XB・DT は作業場所
void lin_bwd(long S, long H, long O, const float *x, const float *d, const uint8_t *Wb, uint8_t *XB, uint8_t *DT, float *G, float *dx) {
    long lo = st(O / 32), sb = UP(S, 32), ss = st(sb), nh = H / 16;
#pragma omp parallel
    {
        tiles_on();
        uint8_t *A = scratch(0, CH / 16 * lo * T);
        uint16_t *X = (uint16_t *)scratch(2, 32 * (H > O ? H : O) * 2);
        float *C = (float *)scratch(3, CH * H * 4);
#pragma omp for schedule(dynamic, 1)
        for (long c = 0; c < UP(S, CH); c++) {
            long s0 = c * CH, n = MIN(CH, S - s0), g = UP(n, 32);
            for (long i = 0; i < g; i++) {
                long r0 = s0 + i * 32;
                for (int r = 0; r < 32; r++)
                    for (long t = 0; t < H; t += 32) _mm512_store_si512(X + r * H + t, r0 + r < S ? bf2(x + (r0 + r) * H + t) : _mm512_setzero_si512());
                to_b(X, H, H, XB + r0 / 32 * T, ss);
                for (int r = 0; r < 32; r++)
                    for (long t = 0; t < O; t += 32) _mm512_store_si512(X + r * O + t, r0 + r < S ? bf2(d + (r0 + r) * O + t) : _mm512_setzero_si512());
                to_a(X, O, O / 32, A + i * 2 * lo * T, lo);
                to_at(X, O, O, DT + r0 / 32 * T, ss);
            }
            for (long j = 0; j < nh; j += NB) {
                long nn = MIN(NB, nh - j);
                gemm(A, lo, Wb + j * lo * T, lo, g * 2, nn, O / 32, C, 0, NULL, 0);
                for (long i = 0; i < n; i++)
                    for (long t = 0; t < nn; t++) _mm512_storeu_ps(dx + (s0 + i) * H + (j + t) * 16, _mm512_load_ps(C + (i / 16 * nn + t) * 256 + 16 * (i % 16)));
            }
        }
        _mm_sfence();
#pragma omp barrier
        grad(DT, XB, sb, O, H, 1, &G, &H, &H, NULL);
        _tile_release();
    }
}

// 0 でない値がある最後の列 + 1
long last_col(const uint8_t *x, long ld, long S, long K) {
    long top = 0;
#pragma omp parallel for schedule(static) reduction(max : top)
    for (long i = 0; i < S; i++) {
        long k = K;
        while (k > top && !x[i * ld + k - 1]) k--;
        if (k > top) top = k;
    }
    return top ? top : 1;
}

// 打てる手（mask）の中から、確率 softmax(logits) で 1 手選ぶ。act = 選んだ手、logp = その対数確率。u = 0〜1 の乱数（局面ごとに 1 つ）
void pick(long S, long A, const float *logits, const uint8_t *mask, const float *u, int64_t *act, float *logp) {
#pragma omp parallel for schedule(static)
    for (long i = 0; i < S; i++) {
        const float *l = logits + i * A; const uint8_t *m = mask + i * A;
        float top = -INFINITY; double sum = 0, p[1024];
        for (long a = 0; a < A; a++) if (m[a] && l[a] > top) top = l[a];
        for (long a = 0; a < A; a++) sum += p[a] = m[a] ? exp((double)(l[a] - top)) : 0;
        double left = u[i] * sum; long c = -1;
        for (long a = 0; a < A; a++) if (m[a]) { if (p[a] > 0) c = a; left -= p[a]; if (left < 0) break; }
        act[i] = c; logp[i] = (float)((double)l[c] - top - log(sum));
    }
}
