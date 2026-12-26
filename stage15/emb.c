// カードの表引きと、その微分（PyTorch の微分は 1 スレッドなので、4 スレッドで分ける）
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#define D 32
// 出力 1 行 = [まとめて足す欄 nb 個（/4）, 枠 k 個] × 32。tok 1 行 = [枠 ns 個, 欄の中身]
void emb_fwd(const float *restrict T, const int16_t *tok, long tw, long N, long ns, long k, long nb, const long *bl, float *restrict out, long ow) {
#pragma omp parallel for schedule(static)
    for (long i = 0; i < N; i++) {
        const int16_t *t = tok + i * tw, *b = t + ns;
        float *o = out + i * ow;
        for (long j = 0; j < nb; j++, o += D) {
            float s[D] = {0};
            for (long q = 0; q < bl[j]; q++) { const float *e = T + (long)b[q] * D; for (int d = 0; d < D; d++) s[d] += e[d]; }
            for (int d = 0; d < D; d++) o[d] = s[d] * 0.25f;
            b += bl[j];
        }
        for (long j = 0; j < k; j++, o += D) memcpy(o, T + (long)t[j] * D, D * sizeof(float));
    }
}
void emb_bwd(const float *g, long gw, const int16_t *tok, long tw, long N, long ns, long k, long nb, const long *bl, float *G, long rows) {
    int nt = omp_get_max_threads();
    float *all = calloc((size_t)nt * rows * D, sizeof(float));
#pragma omp parallel num_threads(nt)
    {
        float *restrict L = all + (long)omp_get_thread_num() * rows * D;
#pragma omp for schedule(static)
        for (long i = 0; i < N; i++) {
            const int16_t *t = tok + i * tw, *b = t + ns;
            const float *restrict o = g + i * gw;
            for (long j = 0; j < nb; j++, o += D) {
                for (long q = 0; q < bl[j]; q++) { float *e = L + (long)b[q] * D; for (int d = 0; d < D; d++) e[d] += o[d] * 0.25f; }
                b += bl[j];
            }
            for (long j = 0; j < k; j++, o += D) { float *e = L + (long)t[j] * D; for (int d = 0; d < D; d++) e[d] += o[d]; }
        }
#pragma omp for schedule(static)
        for (long r = 0; r < rows; r++)
            for (int d = 0; d < D; d++) { float s = 0; for (int q = 0; q < nt; q++) s += all[((long)q * rows + r) * D + d]; G[r * D + d] = s; }
    }
    free(all);
}
