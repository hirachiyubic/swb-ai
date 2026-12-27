// 3 層 Transformer（tokennet.py、幅 256・8 ヘッド・FF 512）の形勢判断だけを、CPU で速く計算する。
//
// - 計算の使い回し：カード 1 枚・カード種類ごとの要約のトークンは、中身が同じなら計算結果が同じなので、
//   トークンと 1 層目の Q・K・V を表に取っておく（探索の局面では 99% 以上が前に出たトークン）。
//   2 層目からは、全部のトークンが互いに混ざって局面ごとに変わるので、毎回計算する。
// - 行列積は AMX-BF16（なければ AVX-512 の fp32）。足し込みの本線・正規化・最後の層は fp32。
// - 局面ごとの長さのまま計算し、詰め物をしない。
//
// - 方策（手の点数）も要るときは ft_policy。合法手 1 つを 1 トークンにして足す。重みは export_fast.py --policy で書き出したもの。
//
// ft_value は swb_teacher_set_value_fn にそのまま渡せる形：int fn(void *ctx, const uint8_t *obs, int n, float *out)
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define D 256
#define FF 512
#define NL 3
#define NH 8
#define ROWS 4097
#define OBS 1792
#define PHI 11
#define NG 266
#define NSLOT 68
#define NA 112
#define MAXT 512            // 1 局面のトークンの上限（1 + 68 + 要約 + 合法手 112）
#define UP(n, m) (((n) + (m) - 1) / (m) * (m))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define V __m512
#define LD _mm512_loadu_ps
#define SET _mm512_set1_ps
#define FMA _mm512_fmadd_ps

typedef struct { int o, n, st, c; } slot_t;
typedef struct { int own, o, n, st, nby, by[2], new; } zone_t;
static const slot_t SL[7] = {{92, 9, 10, 0}, {182, 9, 2, 0}, {200, 6, 12, 0}, {272, 10, 16, 0}, {432, 10, 8, 0}, {512, 8, 6, 0}, {560, 16, 6, 2}};
static const zone_t ZN[15] = {
    {0, 92, 9, 10}, {0, 1552, 40, 2}, {0, 880, 32, 4, 2, {2, 3}, 1}, {0, 1152, 32, 3, 1, {2}}, {0, 1344, 8, 3, 1, {2}},
    {0, 1392, 8, 3, 1, {2}}, {0, 1440, 8, 4, 1, {2}}, {0, 1504, 8, 3, 1, {2}},
    {1, 182, 9, 2}, {1, 1008, 32, 4, 2, {2, 3}, 1}, {1, 1248, 32, 3, 1, {2}}, {1, 1368, 8, 3, 1, {2}},
    {1, 1416, 8, 3, 1, {2}}, {1, 1472, 8, 4, 1, {2}}, {1, 1528, 8, 3, 1, {2}}};

typedef struct { const float *n1w, *n1b, *qw, *qb, *ow, *ob, *n2w, *n2b, *uw, *ub, *dw, *db; void *q, *o, *u, *d; } block_t;
typedef struct { float x[D]; uint16_t qkv[3 * D]; } tok_t;     // 取っておくトークン：1 層目に入る値と、1 層目の Q・K・V
typedef struct { uint64_t a, b; int32_t at; int32_t used; } ent_t;
typedef struct { float *x, *c, *h; uint16_t *qkv, *y, *a; int cap; } work_t;
typedef struct { int stamp[2 * ROWS], at[2 * ROWS], cur; } group_t;
// 作業場所：1 回の呼び出しが 1 つ借りる。同時に呼ばれたら、その数だけ作る（使い回しの表もそれぞれが持つ）
typedef struct {
    pthread_mutex_t mu;
    tok_t *tok; ent_t *ent; int ntok;
    group_t g; work_t wk;
    long states, tokens, miss, calls, clears, ns;
    int32_t *ids; int *start, *cut; int idcap, stcap, cutcap;
    const uint8_t *obs; float *out;
    float *raw;              // 方策のとき：取っておくトークンの、混ぜる前の値（合法手が指すカードに使う）
    const uint8_t *mask; float *logits; int *acts;   // 合法手（n×112）、点数の書き先、局面ごとの合法手トークンの数
    int actcap;
    atomic_int next; int nchunk;
} slot_mem;
#define NSLOTS 64
typedef struct ft {
    float *w;
    const float *table, *g1w, *g1b, *g2w, *g2b, *sw[7], *sb[7], *place, *side, *zw[15], *m0w, *m0b, *m1w, *m1b, *nw, *nb, *v1w, *v1b, *v2w, *v2b;
    const float *act, *aw, *ab, *srcw, *dstw, *hw, *hb, *m2w, *m2b, *pqw, *pqb, *pkw, *pkb;   // 方策。act が NULL なら入っていない
    void *g2p;
    block_t b[NL];
    int16_t gcol[NG];
    float *gt;               // [列][値][D]：全体トークンの 1 段目を、列ごとに計算しておいた表
    int cap, mask, step;     // 表に持つトークンの上限、表の大きさ - 1、一度に計算するトークンの数
    slot_mem sl[NSLOTS];
    // 手伝いのスレッド。同時に手伝うのは 1 つの呼び出しだけ
    int nthr; pthread_t *th; atomic_int gen, left, stop; pthread_mutex_t pool, wm; pthread_cond_t wc; slot_mem *job;
} ft_t;

static int AMX = -1;

static void *big(size_t n) {
    const size_t M = 2 << 20;
    void *p = NULL;
    n = UP(n, M);
    if (posix_memalign(&p, M, n)) abort();
    madvise(p, n, MADV_HUGEPAGE);
    return p;
}

// ------------------------------------------------ 小さな計算
static inline V vexp(V x) {  // x <= 0 を想定（注意の重み用）
    x = _mm512_max_ps(x, SET(-80));
    V n = _mm512_roundscale_ps(_mm512_mul_ps(x, SET(1.44269504f)), 8);
    V r = _mm512_fnmadd_ps(n, SET(0.693147181f), x);
    V p = FMA(SET(0.00826f), r, SET(0.0418f));
    p = FMA(p, r, SET(0.16666f)); p = FMA(p, r, SET(0.499995f)); p = FMA(p, r, SET(1.0f)); p = FMA(p, r, SET(1.0f));
    return _mm512_scalef_ps(p, n);
}
#include "gelu_poly.h"
static inline V vgelu(V x) {  // x/2 + 偶関数。|x| が大きい所は ReLU と同じ
    V t = _mm512_min_ps(_mm512_mul_ps(x, x), SET(GELU_T));
    V p = SET(GP[GELU_N - 1]);
    for (int i = GELU_N - 2; i >= 0; i--) p = FMA(p, t, SET(GP[i]));
    V y = FMA(p, t, _mm512_mul_ps(x, SET(0.5f)));
    __mmask16 far = _mm512_cmp_ps_mask(_mm512_abs_ps(x), SET(GELU_X), _CMP_GE_OQ);
    return _mm512_mask_max_ps(y, far, x, _mm512_setzero_ps());
}
#ifdef NO_BF16   // bf16 の命令がない CPU（Ice Lake など）向け。最も近い偶数への丸めを整数で行う
#define cvt2(b, a) join_bf(a, b)
static inline __m256i half_bf(V x) {
    __m512i i = _mm512_castps_si512(x), odd = _mm512_and_si512(_mm512_srli_epi32(i, 16), _mm512_set1_epi32(1));
    return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(i, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), odd)), 16));
}
static inline __m512i join_bf(V a, V b) { return _mm512_inserti64x4(_mm512_castsi256_si512(half_bf(a)), half_bf(b), 1); }
#else
#define cvt2(b, a) (__m512i)_mm512_cvtne2ps_pbh(b, a)
#endif
static inline void to_bf(uint16_t *o, V a, V b) { _mm512_storeu_si512(o, cvt2(b, a)); }

static inline void norm_row(const float *x, const float *w, const float *b, float *o) {  // LayerNorm
    V s = _mm512_setzero_ps(), q = s;
    for (int i = 0; i < D; i += 16) s = _mm512_add_ps(s, LD(x + i));
    V m = SET(_mm512_reduce_add_ps(s) / D);
    for (int i = 0; i < D; i += 16) { V d = _mm512_sub_ps(LD(x + i), m); q = FMA(d, d, q); }
    V r = SET(1.0f / sqrtf(_mm512_reduce_add_ps(q) / D + 1e-5f));
    for (int i = 0; i < D; i += 16) _mm512_storeu_ps(o + i, FMA(_mm512_mul_ps(_mm512_sub_ps(LD(x + i), m), r), LD(w + i), LD(b + i)));
}
// y = W x + b（fp32、1 行ずつ。取っておく分と最後の層だけで使う）
static void lin1(const float *W, const float *b, int out, int in, const float *x, float *y) {
    for (int i = 0; i < out; i += 4) {
        V s[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        int n = MIN(4, out - i);
        for (int k = 0; k < in; k += 16) { V v = LD(x + k); for (int r = 0; r < n; r++) s[r] = FMA(LD(W + (long)(i + r) * in + k), v, s[r]); }
        for (int r = 0; r < n; r++) y[i + r] = _mm512_reduce_add_ps(s[r]) + b[i + r];
    }
}

// ------------------------------------------------ 行列積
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
static void tiles_on(void) {
    struct __attribute__((packed)) { uint8_t pal, start, r[14]; uint16_t colsb[16]; uint8_t rows[16]; } c;
    memset(&c, 0, sizeof c); c.pal = 1;
    for (int i = 0; i < 8; i++) { c.colsb[i] = 64; c.rows[i] = 16; }
    _tile_loadconfig(&c);
}
// 重み W[out×in] を掛ける形に並べる。AMX：16 出力 × 32 入力のタイル。AVX-512：16 出力ずつの fp32
static void *pack(const float *W, int out, int in) {
    if (!AMX) {
        float *p = big((size_t)out * in * 4);
        for (int j = 0; j < out; j += 16) for (int k = 0; k < in; k++) for (int i = 0; i < 16; i++) p[(long)j * in + k * 16 + i] = W[(long)(j + i) * in + k];
        return p;
    }
    uint8_t *p = big((size_t)out * in * 2);
    for (int j = 0; j < out; j += 16)
        for (int k = 0; k < in; k += 32) {
            __m512i r[16];
            for (int i = 0; i < 16; i++) { const float *s = W + (long)(j + i) * in + k; r[i] = cvt2(LD(s + 16), LD(s)); }
            transpose16(r);
            for (int i = 0; i < 16; i++) _mm512_store_si512(p + ((size_t)j * in + k * 16) * 2 + i * 64, r[i]);
        }
    return p;
}
// C[32×out] = A[32×in] W。A は bf16（行の間隔 in）か、AVX-512 では fp32
static void mul32(const void *A, const void *W, int out, int in, float *C) {
    if (!AMX) {
        const float *a = A, *w = W;
        for (int j = 0; j < out; j += 16)
            for (int i = 0; i < 32; i += 8) {
                V s[8]; for (int r = 0; r < 8; r++) s[r] = _mm512_setzero_ps();
                const float *b = w + (long)j * in;
                for (int k = 0; k < in; k++) { V v = LD(b + k * 16); for (int r = 0; r < 8; r++) s[r] = FMA(SET(a[(i + r) * in + k]), v, s[r]); }
                for (int r = 0; r < 8; r++) _mm512_storeu_ps(C + (i + r) * out + j, s[r]);
            }
        return;
    }
    const uint8_t *a = A, *w = W;
    const long as = in * 2, cs = out * 4;
    for (int j = 0; j < out; j += 32) {
        const uint8_t *b0 = w + (size_t)j * in * 2, *b1 = b0 + in * 32;
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int k = 0; k < in; k += 32) {
            _tile_loadd(6, b0 + k * 32, 64); _tile_loadd(4, a + k * 2, as); _tile_dpbf16ps(0, 4, 6);
            _tile_loadd(7, b1 + k * 32, 64); _tile_dpbf16ps(1, 4, 7);
            _tile_loadd(5, a + 16 * as + k * 2, as); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7);
        }
        _tile_stored(0, C + j, cs); _tile_stored(1, C + j + 16, cs); _tile_stored(2, C + 16 * out + j, cs); _tile_stored(3, C + 16 * out + j + 16, cs);
    }
}

// ------------------------------------------------ トークンを作る（使い回しの表）
static inline void add_phi(float *y, const float *W, int in, int at, int v) {  // y += W[:, at:at+11] φ(v)
    if (!v) return;
    float f[PHI] = {v / 255.0f, MIN(v, 10) / 10.0f, MIN(v, 20) / 20.0f};
    for (int i = 0; i < 8; i++) f[3 + i] = v >> i & 1;
    for (int k = 0; k < PHI; k++) if (f[k] != 0) for (int i = 0; i < D; i++) y[i] += W[(long)i * in + at + k] * f[k];
}
static inline uint64_t mix64(uint64_t x) { x ^= x >> 32; x *= 0xd6e8feb86659fd93ull; x ^= x >> 32; x *= 0xd6e8feb86659fd93ull; return x ^ x >> 32; }

static void finish_tok(const ft_t *f, float *raw, const float *mw, const float *mb, tok_t *t) {
    float h[D], q[3 * D];
    for (int i = 0; i < D; i += 16) _mm512_storeu_ps(raw + i, vgelu(LD(raw + i)));
    lin1(mw, mb, D, D, raw, t->x);
    norm_row(t->x, f->b[0].n1w, f->b[0].n1b, h);
    lin1(f->b[0].qw, f->b[0].qb, 3 * D, D, h, q);
    for (int i = 0; i < 3 * D; i += 32) to_bf(t->qkv + i, LD(q + i), LD(q + i + 16));
}
// 表を引く。なければ場所を作って *isnew = 1
static int find(const ft_t *f, slot_mem *m, uint64_t a, uint64_t b, int *isnew) {
    int i = (int)(mix64(a ^ b * 0x9e3779b97f4a7c15ull) & f->mask);
    for (;; i = (i + 1) & f->mask) {
        ent_t *e = m->ent + i;
        if (!e->used) { e->used = 1; e->a = a; e->b = b; e->at = m->ntok++; *isnew = 1; m->miss++; return e->at; }
        if (e->a == a && e->b == b) { *isnew = 0; return e->at; }
    }
}


// 局面 1 つのトークン番号を ids に。返り値は数（全体トークンは含まない）
static int tokenize(const ft_t *f, slot_mem *m, const uint8_t *o, int32_t *ids, int *slots) {
    int n = 0, slot = 0, isnew;
    if (slots) for (int i = 0; i < NSLOT; i++) slots[i] = -1;
    for (int s = 0; s < 7; s++)
        for (int j = 0; j < SL[s].n; j++, slot++) {
            const int st = SL[s].st, c = SL[s].c;
            const uint8_t *r = o + SL[s].o + j * st;
            uint64_t k[2] = {0, 0};
            memcpy(k, r, st);
            if (!(k[0] | k[1])) continue;
            // 16 バイトの枠は上の桁まで使うので、枠の番号は混ぜて入れる（場の 16 バイトがそのまま a・b に残る）
            uint64_t a = k[0] ^ mix64(slot + 1), b = k[1] ^ mix64(slot + 1001);
            int id = find(f, m, a, b, &isnew);
            if (isnew) {
                float raw[D];
                int cid = MIN(r[c] + 256 * r[c + 1], ROWS - 1);
                const float *t = f->table + (long)cid * D, *p = f->place + (long)slot * D;
                for (int i = 0; i < D; i++) raw[i] = t[i] + p[i];
                if (st > 2) {
                    const int in = (st - 2) * PHI;
                    for (int i = 0; i < D; i++) raw[i] += f->sb[s][i];
                    for (int q = 0, at = 0; q < st; q++) if (q != c && q != c + 1) { add_phi(raw, f->sw[s], in, at, r[q]); at += PHI; }
                }
                if (m->raw) memcpy(m->raw + (long)id * D, raw, sizeof raw);
                finish_tok(f, raw, f->m0w, f->m0b, m->tok + id);
            }
            if (slots) slots[slot] = id;
            ids[n++] = id;
        }
    // カード種類ごとの要約：同じ持ち主・同じ番号の札を 1 つに
    group_t *G = &m->g;
    if (++G->cur == INT32_MAX) { memset(G, 0, sizeof *G); G->cur = 1; }
    struct { int own, cid; uint64_t h, h2; } g[MAXT];
    struct { short g, z; uint8_t v[2], j; uint64_t w; } e[320];
    int ng = 0, ne = 0;
    for (int z = 0; z < 15; z++) {
        const zone_t *q = ZN + z;
        const uint8_t *r = o + q->o;
        for (int j = 0; j < q->n; j++, r += q->st) {
            int cid = r[0] + 256 * r[1];
            if (!cid) continue;
            cid = MIN(cid, ROWS - 1);
            int key = q->own * ROWS + cid;
            if (G->stamp[key] != G->cur) { G->stamp[key] = G->cur; G->at[key] = ng; g[ng].own = q->own; g[ng].cid = cid; g[ng].h = g[ng].h2 = 0; ng++; }
            int at = G->at[key];
            int v0 = q->nby > 0 ? r[q->by[0]] : 0, v1 = q->nby > 1 ? r[q->by[1]] : 0, jn = q->new ? (j < 2) + (j < 5) + (j < 10) : 0;
            uint64_t w = mix64((uint64_t)(z + 1) << 32 | jn << 16 | v0 << 8 | v1);
            g[at].h += w; g[at].h2 += mix64(w + 0x9e3779b97f4a7c15ull);  // 足し算なので、並び順によらない
            e[ne].g = at; e[ne].z = z; e[ne].v[0] = v0; e[ne].v[1] = v1; e[ne].j = jn; e[ne].w = w; ne++;
        }
    }
    for (int i = 0; i < ng; i++) {
        uint64_t a = g[i].h ^ mix64((uint64_t)(g[i].own + 2) << 40 | g[i].cid), b = g[i].h2;
        int id = find(f, m, a, b, &isnew);
        if (isnew) {
            float raw[D];
            const float *t = f->table + (long)g[i].cid * D, *s = f->side + g[i].own * D;
            for (int k = 0; k < D; k++) raw[k] = t[k] + s[k];
            // 足す順番を中身だけで決める（fp32 の足し算は順番で最後の桁が変わり、どの局面で先に作ったかで答えが揺れるため）
            int od[320], nx = 0;
            for (int x = 0; x < ne; x++) if (e[x].g == i) {
                int p = nx++;
                for (; p && e[od[p - 1]].w > e[x].w; p--) od[p] = od[p - 1];
                od[p] = x;
            }
            for (int y0 = 0; y0 < nx; y0++) {
                const int x = od[y0];
                const zone_t *q = ZN + e[x].z;
                const float *W = f->zw[e[x].z];
                const int in = 1 + q->nby * PHI + 3 * q->new;
                for (int k = 0; k < D; k++) raw[k] += W[(long)k * in];
                for (int y = 0; y < q->nby; y++) add_phi(raw, W, in, 1 + y * PHI, e[x].v[y]);
                for (int y = 3 - e[x].j; q->new && y < 3; y++) for (int k = 0; k < D; k++) raw[k] += W[(long)k * in + in - 3 + y];
            }
            finish_tok(f, raw, f->m1w, f->m1b, m->tok + id);
        }
        ids[n++] = id;
    }
    return n;
}

// 行動 → 指すカードの枠（元と先）。-1 = なし
static void act_refs(int a, int *s, int *t) {
    *s = *t = -1;
    if (a >= 1 && a < 10) *s = a - 1;
    else if (a >= 10 && a < 40) { *s = 24 + (a - 10) / 6; if ((a - 10) % 6) *t = 24 + 4 + (a - 10) % 6; }
    else if (a >= 40 && a < 45) *s = 24 + a - 40;
    else if (a >= 45 && a < 61) *s = 52 + a - 45;
    else if (a >= 79 && a < 106) *s = (a - 79) / 3;
    else if (a >= 106 && a < 111) *s = 24 + a - 106;
}
// 同じ結果になる手（同じ札が手札に 2 枚あるときの後ろの札）は点数を付けない
static int same_card(const uint8_t *o, int i) {
    const uint8_t *h = o + 92 + 10 * i;
    if (!(h[0] | h[1])) return 0;
    for (int j = 0; j < i; j++) if (!memcmp(o + 92 + 10 * j, h, 10)) return 1;
    return 0;
}
// 合法手のトークン番号を ids に足す。返り値は数。順は行動番号の順
static int tokenize_acts(const ft_t *f, slot_mem *m, const uint8_t *o, const uint8_t *mask, const int *slots, int32_t *ids) {
    int n = 0, isnew, dup[9];
    for (int i = 0; i < 9; i++) dup[i] = same_card(o, i);
    for (int a = 0; a < NA; a++) {
        if (!mask[a]) continue;
        int s, t;
        act_refs(a, &s, &t);
        if (s >= 0 && s < 9 && dup[s]) continue;
        const int is = s < 0 ? -1 : slots[s], it = t < 0 ? -1 : slots[t], b0 = o[656 + 2 * a], b1 = o[657 + 2 * a];
        const int on = a >= 10 && a < 40, face = on && (a - 10) % 6 == 0, lead = face ? o[9] : 0;
        const uint64_t key = (uint64_t)a << 56 | (uint64_t)b0 << 48 | (uint64_t)b1 << 40 | (uint64_t)lead << 32;
        int id = find(f, m, key | 1, (uint64_t)(is + 1) << 32 | (uint32_t)(it + 1), &isnew);
        if (isnew) {
            float raw[D], y[D];
            for (int i = 0; i < D; i++) raw[i] = f->act[(long)a * D + i] + f->ab[i] + f->hb[i];
            add_phi(raw, f->aw, 2 * PHI, 0, b0); add_phi(raw, f->aw, 2 * PHI, PHI, b1);
            static const float zero[D];
            if (is >= 0) { lin1(f->srcw, zero, D, D, m->raw + (long)is * D, y); for (int i = 0; i < D; i++) raw[i] += y[i]; }
            if (it >= 0) { lin1(f->dstw, zero, D, D, m->raw + (long)it * D, y); for (int i = 0; i < D; i++) raw[i] += y[i]; }
            if (on) {  // 攻撃の結果：倒せるか・生き残るか・差・相手リーダーを倒せるか・残り体力
                const uint8_t *me = o + 272 + 16 * ((a - 10) / 6), *op = o + 272 + 16 * (4 + (a - 10) % 6);
                float h[6] = {0, 0, 0, 0, 0, 1};
                if (face) { h[3] = me[2] >= lead; h[4] = (lead > me[2] ? lead - me[2] : 0) / 20.0f; }
                else { float d = (me[2] - op[3]) / 5.0f; h[0] = me[2] >= op[3]; h[1] = me[3] > op[2]; h[2] = d > 2 ? 2 : d < -2 ? -2 : d; }
                for (int k = 0; k < 6; k++) for (int i = 0; i < D; i++) raw[i] += f->hw[i * 6 + k] * h[k];
            }
            finish_tok(f, raw, f->m2w, f->m2b, m->tok + id);
        }
        ids[n++] = id;
    }
    return n;
}

// ------------------------------------------------ Transformer 本体（スレッドごと）
static void room(work_t *k, int M) {
    M = UP(M, 32) + 32;
    if (k->cap >= M) return;
    if (k->x) { free(k->x); free(k->c); free(k->h); free(k->qkv); free(k->y); free(k->a); }
    k->cap = M;
    k->x = big((size_t)M * D * 4); k->c = big(32 * 3 * D * 4 + 4096); k->h = big(32 * FF * 4);
    k->qkv = big((size_t)M * 3 * D * 2); k->y = big((size_t)M * D * 4); k->a = big(32 * FF * 4);
    memset(k->x, 0, (size_t)M * D * 4); memset(k->qkv, 0, (size_t)M * 3 * D * 2); memset(k->y, 0, (size_t)M * D * 4);
}
// 正規化して掛ける形に
static inline void norm_a(const float *x, const float *w, const float *b, void *a, int i) {
    if (!AMX) { norm_row(x, w, b, (float *)a + i * D); return; }
    float t[D] __attribute__((aligned(64)));
    norm_row(x, w, b, t);
    for (int k = 0; k < D; k += 32) to_bf((uint16_t *)a + i * D + k, LD(t + k), LD(t + k + 16));
}

// 1 局面・1 ヘッドずつの注意。qkv は bf16 [L][3D]、y は掛ける形 [L][D]
static void attend(const uint16_t *qkv, int L, void *y) {
    const int L16 = UP(L, 16), L32 = UP(L, 32);
    static __thread uint8_t kb[MAXT * 64 + 64] __attribute__((aligned(64))), vb[2 * MAXT * 64 + 64] __attribute__((aligned(64)));
    static __thread float s[MAXT * 16] __attribute__((aligned(64)));
    static __thread uint16_t w[16 * MAXT] __attribute__((aligned(64)));
    const V sc = SET(0.176776695f);
    for (int h = 0; h < NH; h++) {
        const uint16_t *Q = qkv + h * 32, *K = Q + D, *U = K + D;
        if (AMX) {
            for (int j = 0; j < L; j += 16) {  // K の転置
                __m512i r[16];
                for (int i = 0; i < 16; i++) r[i] = j + i < L ? _mm512_loadu_si512(K + (long)(j + i) * 3 * D) : _mm512_setzero_si512();
                transpose16(r);
                for (int i = 0; i < 16; i++) _mm512_store_si512(kb + j * 64 + i * 64, r[i]);
            }
            for (int j = 0; j < L32; j += 2) {  // V を 2 行ずつ組に
                __m512i a = j < L ? _mm512_loadu_si512(U + (long)j * 3 * D) : _mm512_setzero_si512(), b = j + 1 < L ? _mm512_loadu_si512(U + (long)(j + 1) * 3 * D) : _mm512_setzero_si512();
                static const uint16_t lo[32] = {0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47};
                static const uint16_t hi[32] = {16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55, 24, 56, 25, 57, 26, 58, 27, 59, 28, 60, 29, 61, 30, 62, 31, 63};
                uint8_t *o = vb + (j / 32) * 2048 + (j % 32 / 2) * 64;
                _mm512_store_si512(o, _mm512_permutex2var_epi16(a, _mm512_loadu_si512(lo), b));
                _mm512_store_si512(o + 1024, _mm512_permutex2var_epi16(a, _mm512_loadu_si512(hi), b));
            }
        }
        for (int i = 0; i < L; i += 16) {
            const int m = MIN(16, L - i);
            if (AMX) {
                _tile_loadd(4, Q + (long)i * 3 * D, 3 * D * 2);
                for (int j = 0; j < L; j += 32) {
                    _tile_zero(0); _tile_loadd(6, kb + j * 64, 64); _tile_dpbf16ps(0, 4, 6); _tile_stored(0, s + j, MAXT * 4);
                    if (j + 16 < L) { _tile_zero(1); _tile_loadd(7, kb + j * 64 + 1024, 64); _tile_dpbf16ps(1, 4, 7); _tile_stored(1, s + j + 16, MAXT * 4); }
                }
            } else {
                for (int r = 0; r < m; r++) for (int j = 0; j < L; j++) {
                    const uint16_t *a = Q + (long)(i + r) * 3 * D, *b = K + (long)j * 3 * D;
                    V t = _mm512_setzero_ps();
                    for (int k = 0; k < 32; k += 16) t = FMA(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((void *)(a + k))), 16)), _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((void *)(b + k))), 16)), t);
                    s[r * MAXT + j] = _mm512_reduce_add_ps(t);
                }
            }
            for (int r = 0; r < m; r++) {  // softmax
                float *p = s + r * MAXT;
                const __mmask16 last = (__mmask16)(0xffff >> (L16 - L));
                V mx = SET(-1e30f), sum = _mm512_setzero_ps();
                for (int j = 0; j < L16; j += 16) mx = _mm512_mask_max_ps(mx, j + 16 < L16 ? 0xffff : last, mx, LD(p + j));
                V top = SET(_mm512_reduce_max_ps(mx));
                for (int j = 0; j < L16; j += 16) {
                    V t = _mm512_maskz_mov_ps(j + 16 < L16 ? 0xffff : last, vexp(_mm512_mul_ps(_mm512_sub_ps(LD(p + j), top), sc)));
                    sum = _mm512_add_ps(sum, t); _mm512_store_ps(p + j, t);
                }
                V iv = SET(1.0f / _mm512_reduce_add_ps(sum));
                if (AMX) for (int j = 0; j < L32; j += 32) to_bf(w + r * L32 + j, _mm512_mul_ps(LD(p + j), iv), j + 16 < L16 ? _mm512_mul_ps(LD(p + j + 16), iv) : _mm512_setzero_ps());
                else {
                    V a = _mm512_setzero_ps(), b = a;
                    for (int j = 0; j < L; j++) {
                        const uint16_t *u = U + (long)j * 3 * D; V t = _mm512_mul_ps(SET(p[j]), iv);
                        a = FMA(t, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((void *)u)), 16)), a);
                        b = FMA(t, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((void *)(u + 16))), 16)), b);
                    }
                    _mm512_storeu_ps((float *)y + (long)(i + r) * D + h * 32, a); _mm512_storeu_ps((float *)y + (long)(i + r) * D + h * 32 + 16, b);
                }
            }
            if (AMX) {
                float o[2][256] __attribute__((aligned(64)));
                _tile_zero(0); _tile_zero(1);
                for (int j = 0; j < L; j += 32) {
                    _tile_loadd(5, w + j, L32 * 2);
                    _tile_loadd(6, vb + j * 64, 64); _tile_dpbf16ps(0, 5, 6);
                    _tile_loadd(7, vb + j * 64 + 1024, 64); _tile_dpbf16ps(1, 5, 7);
                }
                _tile_stored(0, o[0], 64); _tile_stored(1, o[1], 64);
                for (int r = 0; r < m; r++) to_bf((uint16_t *)y + (long)(i + r) * D + h * 32, _mm512_load_ps(o[0] + r * 16), _mm512_load_ps(o[1] + r * 16));
            }
        }
    }
}

static void run_chunk(const ft_t *f, const slot_mem *sm, work_t *wk, int s0, int s1) {
    // このかたまりの局面のトークンを並べる。各局面の先頭が全体トークン
    int M = 0, S = s1 - s0, *st = sm->start;
    for (int s = s0; s < s1; s++) M += 1 + st[s + 1] - st[s];
    room(wk, M);
    float *x = wk->x, *c = wk->c; uint16_t *qkv = wk->qkv; void *a = wk->a; const long yw = AMX ? 2 : 4;
    int pos[S + 1]; pos[0] = 0;
    for (int s = 0; s < S; s++) pos[s + 1] = pos[s] + 1 + st[s0 + s + 1] - st[s0 + s];
    // 全体トークン：0 でない列だけ表から足す → GELU → 2 段目
    float *g = wk->h;
    for (int t0 = 0; t0 < S; t0 += 32) {
        const int m = MIN(32, S - t0);
        for (int i = 0; i < m; i++) {
            const uint8_t *o = sm->obs + (long)(s0 + t0 + i) * OBS;
            V y[16];
            for (int k = 0; k < 16; k++) y[k] = LD(f->g1b + k * 16);
            for (int q = 0; q < NG; q++) {
                int v = o[f->gcol[q]];
                if (!v) continue;
                const float *t = f->gt + ((long)q * 256 + v) * D;
                for (int k = 0; k < 16; k++) y[k] = _mm512_add_ps(y[k], _mm512_load_ps(t + k * 16));
            }
            for (int k = 0; k < 16; k += 2) {
                V p = vgelu(y[k]), q = vgelu(y[k + 1]);
                if (AMX) to_bf((uint16_t *)a + i * D + k * 16, p, q); else { _mm512_storeu_ps((float *)a + i * D + k * 16, p); _mm512_storeu_ps((float *)a + i * D + k * 16 + 16, q); }
            }
        }
        mul32(a, f->g2p, D, D, g);
        for (int i = 0; i < m; i++) {
            float *t = x + (long)pos[t0 + i] * D;
            for (int k = 0; k < D; k += 16) _mm512_storeu_ps(t + k, _mm512_add_ps(LD(g + i * D + k), LD(f->g2b + k)));
            norm_a(t, f->b[0].n1w, f->b[0].n1b, a, i);
        }
        mul32(a, f->b[0].q, 3 * D, D, c);
        for (int i = 0; i < m; i++) {
            uint16_t *q = qkv + (long)pos[t0 + i] * 3 * D;
            for (int k = 0; k < 3 * D; k += 32) to_bf(q + k, _mm512_add_ps(LD(c + i * 3 * D + k), LD(f->b[0].qb + k)), _mm512_add_ps(LD(c + i * 3 * D + k + 16), LD(f->b[0].qb + k + 16)));
        }
    }
    // カードと要約：表から写す
    for (int s = 0; s < S; s++) {
        const int32_t *id = sm->ids + st[s0 + s];
        const int n = st[s0 + s + 1] - st[s0 + s];
        for (int i = 0; i < n; i++) {
            const tok_t *t = sm->tok + id[i];
            if (i + 4 < n) for (int k = 0; k < (int)sizeof(tok_t); k += 256) _mm_prefetch((const char *)(sm->tok + id[i + 4]) + k, _MM_HINT_T0);
            memcpy(x + (long)(pos[s] + 1 + i) * D, t->x, sizeof t->x);
            memcpy(qkv + (long)(pos[s] + 1 + i) * 3 * D, t->qkv, sizeof t->qkv);
        }
    }
    for (int l = 0; l < NL; l++) {
        const block_t *b = f->b + l;
        if (l) for (int i = 0; i < M; i += 32) {
            const int m = MIN(32, M - i);
            for (int r = 0; r < m; r++) norm_a(x + (long)(i + r) * D, b->n1w, b->n1b, a, r);
            mul32(a, b->q, 3 * D, D, c);
            for (int r = 0; r < m; r++) for (int k = 0; k < 3 * D; k += 32)
                to_bf(qkv + (long)(i + r) * 3 * D + k, _mm512_add_ps(LD(c + r * 3 * D + k), LD(b->qb + k)), _mm512_add_ps(LD(c + r * 3 * D + k + 16), LD(b->qb + k + 16)));
        }
        for (int s = 0; s < S; s++) attend(qkv + (long)pos[s] * 3 * D, pos[s + 1] - pos[s], (uint8_t *)wk->y + (long)pos[s] * D * yw);
        for (int i = 0; i < M; i += 32) {
            const int m = MIN(32, M - i);
            mul32((uint8_t *)wk->y + (long)i * D * yw, b->o, D, D, c);
            for (int r = 0; r < m; r++) {
                float *t = x + (long)(i + r) * D;
                for (int k = 0; k < D; k += 16) _mm512_storeu_ps(t + k, _mm512_add_ps(LD(t + k), _mm512_add_ps(LD(c + r * D + k), LD(b->ob + k))));
                norm_a(t, b->n2w, b->n2b, a, r);
            }
            mul32(a, b->u, FF, D, c);
            for (int r = 0; r < m; r++) for (int k = 0; k < FF; k += 32) {
                V p = vgelu(_mm512_add_ps(LD(c + r * FF + k), LD(b->ub + k))), q = vgelu(_mm512_add_ps(LD(c + r * FF + k + 16), LD(b->ub + k + 16)));
                if (AMX) to_bf((uint16_t *)a + r * FF + k, p, q); else { _mm512_storeu_ps((float *)a + r * FF + k, p); _mm512_storeu_ps((float *)a + r * FF + k + 16, q); }
            }
            mul32(a, b->d, D, FF, c);
            for (int r = 0; r < m; r++) {
                float *t = x + (long)(i + r) * D;
                for (int k = 0; k < D; k += 16) _mm512_storeu_ps(t + k, _mm512_add_ps(LD(t + k), _mm512_add_ps(LD(c + r * D + k), LD(b->db + k))));
            }
        }
    }
    // 価値：全体トークンと平均 → 256 → 1（fp32）
    for (int s = 0; s < S; s++) {
        float h[2 * D] __attribute__((aligned(64))), t[D] __attribute__((aligned(64))), z[D] __attribute__((aligned(64))), v;
        memset(h + D, 0, D * 4);
        const int L = pos[s + 1] - pos[s];
        for (int i = 0; i < L; i++) {
            norm_row(x + (long)(pos[s] + i) * D, f->nw, f->nb, t);
            if (!i) memcpy(h, t, sizeof t);
            for (int k = 0; k < D; k += 16) _mm512_store_ps(h + D + k, _mm512_add_ps(_mm512_load_ps(h + D + k), _mm512_load_ps(t + k)));
        }
        for (int k = 0; k < D; k++) h[D + k] /= L;
        lin1(f->v1w, f->v1b, D, 2 * D, h, z);
        for (int k = 0; k < D; k += 16) _mm512_store_ps(z + k, vgelu(_mm512_load_ps(z + k)));
        lin1(f->v2w, f->v2b, 1, D, z, &v);
        sm->out[s0 + s] = tanhf(v);
        if (!sm->logits) continue;
        // 方策：全体トークンを問い、合法手トークンを鍵にした内積
        const uint8_t *o = sm->obs + (long)(s0 + s) * OBS, *mk = sm->mask + (long)(s0 + s) * NA;
        float *lg = sm->logits + (long)(s0 + s) * NA, qv[D] __attribute__((aligned(64))), kv[D] __attribute__((aligned(64)));
        lin1(f->pqw, f->pqb, D, D, h, qv);
        int at = L - sm->acts[s0 + s];
        for (int a = 0; a < NA; a++) {
            lg[a] = -1e9f;
            int sl, tg;
            act_refs(a, &sl, &tg);
            if (!mk[a] || (sl >= 0 && sl < 9 && same_card(o, sl))) continue;
            norm_row(x + (long)(pos[s] + at++) * D, f->nw, f->nb, t);
            lin1(f->pkw, f->pkb, D, D, t, kv);
            V u = _mm512_setzero_ps();
            for (int k = 0; k < D; k += 16) u = FMA(_mm512_load_ps(qv + k), _mm512_load_ps(kv + k), u);
            lg[a] = _mm512_reduce_add_ps(u) / 16;
        }
    }
}

// ------------------------------------------------ スレッド
static void work(const ft_t *f, slot_mem *m, work_t *wk) {
    unsigned cs = _mm_getcsr();
    _mm_setcsr(cs | 0x8040);  // 0 に近すぎる数は 0 とみなす（計算が 100 倍ほど遅くなるため）
    if (AMX) tiles_on();
    for (int i; (i = atomic_fetch_add(&m->next, 1)) < m->nchunk;) run_chunk(f, m, wk, m->cut[i], m->cut[i + 1]);
    if (AMX) _tile_release();
    _mm_setcsr(cs);
}
static void drop_work(work_t *k) { free(k->x); free(k->c); free(k->h); free(k->qkv); free(k->y); free(k->a); memset(k, 0, sizeof *k); }
static void *loop(void *p) {
    ft_t *f = p;
    work_t wk = {0};
    int seen = 0;
    for (;;) {
        for (int i = 0; atomic_load(&f->gen) == seen && i < 2000; i++) _mm_pause();
        if (atomic_load(&f->gen) == seen) {
            pthread_mutex_lock(&f->wm);
            while (atomic_load(&f->gen) == seen) pthread_cond_wait(&f->wc, &f->wm);
            pthread_mutex_unlock(&f->wm);
        }
        seen = atomic_load(&f->gen);
        if (atomic_load(&f->stop)) { drop_work(&wk); return NULL; }
        work(f, f->job, &wk);
        atomic_fetch_sub(&f->left, 1);
    }
}

static slot_mem *borrow(ft_t *f) {
    int i = 0;
    for (; i < NSLOTS; i++) if (!pthread_mutex_trylock(&f->sl[i].mu)) break;
    if (i == NSLOTS) pthread_mutex_lock(&f->sl[i = 0].mu);
    slot_mem *m = f->sl + i;
    if (!m->tok) { m->tok = big((size_t)f->cap * sizeof(tok_t)); m->ent = calloc(f->mask + 1, sizeof(ent_t)); if (!m->ent) abort(); }
    return m;
}
static void *grow(void *p, int *cap, long need, size_t each) {
    if (*cap >= need) return p;
    free(p);
    *cap = (int)(2 * need);
    p = malloc((size_t)*cap * each);
    if (!p) abort();
    return p;
}

// 1 局面 = obs の 1,792 バイト。返り値 0 = 成功。複数のスレッドから同時に呼んでよい
static int run(ft_t *f, const uint8_t *obs, const uint8_t *mask, int n, float *out, float *logits) {
    if (!f || n < 0 || n > 1 << 20) return 1;
    if (!n) return 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    slot_mem *q = borrow(f);
    q->calls++;
    if (f->act && !q->raw) q->raw = big((size_t)f->cap * D * 4);
    for (int s = 0; s < n;) {
        const int most = MIN(n - s, 1024);
        q->start = grow(q->start, &q->stcap, most + 1, sizeof(int));
        q->cut = grow(q->cut, &q->cutcap, most + 1, sizeof(int));
        q->ids = grow(q->ids, &q->idcap, (long)most * MAXT, sizeof(int32_t));
        // 表があふれそうなら空にする。1 回で使う局面は、表に必ず収まる数に区切る
        if (q->ntok > f->cap / 2) { memset(q->ent, 0, (size_t)(f->mask + 1) * sizeof(ent_t)); q->ntok = 0; q->clears++; }
        int m = 0, at = 0;
        if (logits) q->acts = grow(q->acts, &q->actcap, most, sizeof(int));
        for (; m < most && q->ntok + MAXT < f->cap; m++) {
            int slots[NSLOT];
            const uint8_t *o = obs + (long)(s + m) * OBS;
            q->start[m] = at;
            at += tokenize(f, q, o, q->ids + at, logits ? slots : NULL);
            if (logits) at += q->acts[m] = tokenize_acts(f, q, o, mask + (long)(s + m) * NA, slots, q->ids + at);
        }
        q->start[m] = at;
        q->obs = obs + (long)s * OBS; q->out = out + s; q->mask = logits ? mask + (long)s * NA : NULL; q->logits = logits ? logits + (long)s * NA : NULL;
        // トークンの数がそろうように区切る
        const int help = f->nthr > 1 && !pthread_mutex_trylock(&f->pool);
        int want = f->step, k = 0, c = 0;
        if (help) { want = MIN(want, (at + m) / (2 * f->nthr)); if (want < 128) want = 128; }
        q->cut[0] = 0;
        for (int i = 0; i < m; i++) { c += 1 + q->start[i + 1] - q->start[i]; if (c >= want || i == m - 1) { q->cut[++k] = i + 1; c = 0; } }
        q->nchunk = k; atomic_store(&q->next, 0);
        if (help && k > 1) {
            f->job = q;
            atomic_store(&f->left, f->nthr - 1);
            pthread_mutex_lock(&f->wm); atomic_fetch_add(&f->gen, 1); pthread_cond_broadcast(&f->wc); pthread_mutex_unlock(&f->wm);
            work(f, q, &q->wk);
            for (int i = 0; atomic_load(&f->left); i++) if (i < 20000) _mm_pause(); else sched_yield();
        } else work(f, q, &q->wk);
        if (help) pthread_mutex_unlock(&f->pool);
        q->states += m; q->tokens += at; s += m;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    q->ns += (t1.tv_sec - t0.tv_sec) * 1000000000L + t1.tv_nsec - t0.tv_nsec;
    pthread_mutex_unlock(&q->mu);
    return 0;
}

int ft_value(void *ctx, const uint8_t *obs, int n, float *out) { return run(ctx, obs, NULL, n, out, NULL); }
// 形勢判断と手の点数。mask と logits は n×112。打てない手と、同じ札の重複は -1e9。方策の重みが入っていなければ 1 を返す
int ft_policy(void *ctx, const uint8_t *obs, const uint8_t *mask, int n, float *out, float *logits) {
    ft_t *f = ctx;
    return !f || !f->act || !mask || !logits ? 1 : run(f, obs, mask, n, out, logits);
}

// ------------------------------------------------ 読み込み
static int check_layout(const int32_t *l, long n, ft_t *f) {
    long at = 0;
    if (l[at++] != NG) return 0;
    for (int i = 0; i < NG; i++) f->gcol[i] = l[at++];
    for (int i = 0; i < 7; i++, at += 4) if (l[at] != SL[i].o || l[at + 1] != SL[i].n || l[at + 2] != SL[i].st || l[at + 3] != SL[i].c) return 0;
    for (int i = 0; i < 15; i++) {
        const zone_t *z = ZN + i;
        if (l[at] != z->own || l[at + 1] != z->o || l[at + 2] != z->n || l[at + 3] != z->st || l[at + 4] != z->nby) return 0;
        at += 5;
        for (int k = 0; k < z->nby; k++) if (l[at++] != z->by[k]) return 0;
        if (l[at++] != z->new) return 0;
    }
    return at == n;
}

// threads = 1 回の呼び出しを分担するスレッドの数。呼ぶ側が複数のスレッドから呼ぶなら 1 にする。失敗すると NULL
void *ft_load(const char *path, int threads) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512dq") ) return NULL;
#ifdef NO_BF16
    AMX = 0;
#else
    if (!__builtin_cpu_supports("avx512bf16")) return NULL;
    if (AMX < 0) AMX = !getenv("NO_AMX") && __builtin_cpu_supports("amx-tile") && __builtin_cpu_supports("amx-bf16") && !syscall(SYS_arch_prctl, 0x1023, 18);
#endif
    FILE *fp = fopen(path, "rb");
    char mg[8]; int64_t n[2];
    if (!fp) return NULL;
    if (fread(mg, 1, 8, fp) != 8 || memcmp(mg, "SWBTKN01", 8) || fread(n, 8, 2, fp) != 2 || n[0] < 1 || n[0] > 4096 || n[1] < 1 || n[1] > 1 << 26) { fclose(fp); return NULL; }
    ft_t *f = calloc(1, sizeof *f);
    int32_t lay[4096];
    f->w = big((size_t)n[1] * 4 + 64);
    int ok = fread(lay, 4, n[0], fp) == (size_t)n[0] && fread(f->w, 4, n[1], fp) == (size_t)n[1] && check_layout(lay, n[0], f);
    fclose(fp);
    if (!ok) { free(f->w); free(f); return NULL; }
    const float *p = f->w;
#define TAKE(v, k) (v) = p; p += (k)
    TAKE(f->table, ROWS * D); TAKE(f->g1w, D * NG * PHI); TAKE(f->g1b, D); TAKE(f->g2w, D * D); TAKE(f->g2b, D);
    for (int i = 0; i < 7; i++) { TAKE(f->sw[i], D * (SL[i].st - 2) * PHI); TAKE(f->sb[i], D); }
    TAKE(f->place, NSLOT * D); TAKE(f->side, 2 * D);
    for (int i = 0; i < 15; i++) { TAKE(f->zw[i], D * (1 + ZN[i].nby * PHI + 3 * ZN[i].new)); }
    TAKE(f->m0w, D * D); TAKE(f->m0b, D); TAKE(f->m1w, D * D); TAKE(f->m1b, D);
    for (int l = 0; l < NL; l++) {
        block_t *b = f->b + l;
        TAKE(b->n1w, D); TAKE(b->n1b, D); TAKE(b->qw, 3 * D * D); TAKE(b->qb, 3 * D); TAKE(b->ow, D * D); TAKE(b->ob, D);
        TAKE(b->n2w, D); TAKE(b->n2b, D); TAKE(b->uw, FF * D); TAKE(b->ub, FF); TAKE(b->dw, D * FF); TAKE(b->db, D);
        b->q = pack(b->qw, 3 * D, D); b->o = pack(b->ow, D, D); b->u = pack(b->uw, FF, D); b->d = pack(b->dw, D, FF);
    }
    TAKE(f->nw, D); TAKE(f->nb, D); TAKE(f->v1w, D * 2 * D); TAKE(f->v1b, D); TAKE(f->v2w, D); TAKE(f->v2b, 1);
    if (p - f->w != n[1]) {
        TAKE(f->act, NA * D); TAKE(f->aw, D * 2 * PHI); TAKE(f->ab, D); TAKE(f->srcw, D * D); TAKE(f->dstw, D * D); TAKE(f->hw, D * 6); TAKE(f->hb, D);
        TAKE(f->m2w, D * D); TAKE(f->m2b, D); TAKE(f->pqw, D * D); TAKE(f->pqb, D); TAKE(f->pkw, D * D); TAKE(f->pkb, D);
    }
    if (p - f->w != n[1]) { fprintf(stderr, "fasttoken: 重みの数が合いません %ld %ld\n", (long)(p - f->w), (long)n[1]); return NULL; }
    f->g2p = pack(f->g2w, D, D);
    f->gt = big((size_t)NG * 256 * D * 4);
    memset(f->gt, 0, (size_t)NG * 256 * D * 4);
    for (int q = 0; q < NG; q++) {
        float col[PHI][D];
        for (int k = 0; k < PHI; k++) for (int i = 0; i < D; i++) col[k][i] = f->g1w[(long)i * NG * PHI + q * PHI + k];
        for (int v = 1; v < 256; v++) {
            float *y = f->gt + ((long)q * 256 + v) * D, c[PHI] = {v / 255.0f, MIN(v, 10) / 10.0f, MIN(v, 20) / 20.0f};
            for (int i = 0; i < 8; i++) c[3 + i] = v >> i & 1;
            for (int k = 0; k < PHI; k++) for (int i = 0; i < D; i++) y[i] += col[k][i] * c[k];
        }
    }
    f->cap = 1 << 15; f->mask = (1 << 17) - 1;
    for (int i = 0; i < NSLOTS; i++) pthread_mutex_init(&f->sl[i].mu, NULL);
    f->step = 512;
    f->nthr = threads < 1 ? 1 : threads > 64 ? 64 : threads;
    pthread_mutex_init(&f->pool, NULL); pthread_mutex_init(&f->wm, NULL); pthread_cond_init(&f->wc, NULL);
    f->th = calloc(f->nthr, sizeof *f->th);
    for (int i = 1; i < f->nthr; i++) pthread_create(f->th + i, NULL, loop, f);
    return f;
}

void ft_free(void *ctx) {
    ft_t *f = ctx;
    if (!f) return;
    atomic_store(&f->stop, 1);
    pthread_mutex_lock(&f->wm); atomic_fetch_add(&f->gen, 1); pthread_cond_broadcast(&f->wc); pthread_mutex_unlock(&f->wm);
    for (int i = 1; i < f->nthr; i++) pthread_join(f->th[i], NULL);
    for (int l = 0; l < NL; l++) { free(f->b[l].q); free(f->b[l].o); free(f->b[l].u); free(f->b[l].d); }
    free(f->g2p); free(f->gt); free(f->th);
    for (int i = 0; i < NSLOTS; i++) { slot_mem *m = f->sl + i; free(m->tok); free(m->ent); free(m->ids); free(m->start); free(m->cut); free(m->raw); free(m->acts); drop_work(&m->wk); }
    free(f->w); free(f);
}

int ft_amx(void) { return AMX == 1; }
// {局面, 使ったトークン, 新しく計算したトークン, 呼び出し, 表を空にした回数, かかった時間（ナノ秒）}
void ft_stats(void *ctx, int64_t *o) {
    ft_t *f = ctx;
    memset(o, 0, 6 * sizeof *o);
    for (int i = 0; i < NSLOTS; i++) { slot_mem *m = f->sl + i; o[0] += m->states; o[1] += m->tokens; o[2] += m->miss; o[3] += m->calls; o[4] += m->clears; o[5] += m->ns; }
}
