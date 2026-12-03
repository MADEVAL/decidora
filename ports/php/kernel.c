/*
 * Optional C accelerator for the Decidora PHP port.
 *
 * Runs the whole ELECTRA encoder on flat float buffers and calls CBLAS sgemm
 * through a runtime-loaded OpenBLAS. PHP keeps the tokenizer and the typed
 * heads; it sends token ids, positions and block ids and reads back the
 * hidden states.
 *
 * Build (any C compiler works, zig bundles one):
 *   zig cc -O3 -shared -o kernel.dll kernel.c                 (Windows)
 *   zig cc -O3 -shared -fPIC -ldl -o libdecidora_kernel.so kernel.c
 *
 * Supports the q4, int8 and f32 bundle layouts of release/decidora-13.8m-*.
 * Without a CBLAS library the kernel still works with a scalar matmul.
 * Arithmetic mirrors Decidora/src/decidora/numpy_runtime.py.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE td_lib;
static td_lib td_openlib(const char *p) { return LoadLibraryA(p); }
static void *td_sym(td_lib l, const char *n) { return (void *)GetProcAddress(l, n); }
#else
#include <dlfcn.h>
typedef void *td_lib;
static td_lib td_openlib(const char *p) { return dlopen(p, RTLD_NOW | RTLD_LOCAL); }
static void *td_sym(td_lib l, const char *n) { return dlsym(l, n); }
#endif

#ifdef _WIN32
#define TD_API __declspec(dllexport)
#else
#define TD_API __attribute__((visibility("default")))
#endif

typedef long long bint64;
typedef void (*td_sgemm64)(int, int, int, bint64, bint64, bint64, float,
                           const float *, bint64, const float *, bint64, float, float *, bint64);
typedef void (*td_sgemm32)(int, int, int, int, int, int, float,
                           const float *, int, const float *, int, float, float *, int);

enum { TD_F32 = 0, TD_Q4 = 1, TD_INT8 = 2 };

/* GELU is tabulated once; linear interpolation over [-8, 8] is accurate to ~1e-6. */
#define TD_GELU_N 4096
#define TD_GELU_LO (-8.0f)
#define TD_GELU_HI 8.0f
#define TD_GELU_SCALE (TD_GELU_N / (TD_GELU_HI - TD_GELU_LO))

typedef struct {
    char *name;
    int dtype, rows, cols;
    size_t offset, scale_offset;
    float *w;
} TDTensor;

typedef struct {
    float *qkv_w, *qkv_b;
    float *o_w, *o_b, *ln1_w, *ln1_b;
    float *fc_w, *fc_b, *fc2_w, *fc2_b, *ln2_w, *ln2_b;
} TDBlock;

typedef struct TDModel {
    uint8_t *bin;
    size_t bin_len;
    TDTensor *t;
    int nt, cap;
    int d, layers, heads, emb, ffn, separate;
    float ln_eps;
    int ready;
    float *word_w, *state_pos, *question_pos, *pos_w, *type0;
    float *eln_w, *eln_b, *proj_w, *proj_b;
    float *gelu;
    TDBlock *blocks;
    td_lib blas;
    td_sgemm64 f64;
    td_sgemm32 f32;
    int have_blas;
    char err[256];
} TDModel;

static void td_fail(TDModel *m, const char *msg)
{
    snprintf(m->err, sizeof m->err, "%s", msg);
}

static TDTensor *td_find(TDModel *m, const char *name)
{
    for (int i = 0; i < m->nt; i++)
        if (!strcmp(m->t[i].name, name)) return &m->t[i];
    return NULL;
}

static float td_bf16(uint16_t bits)
{
    uint32_t u = (uint32_t)bits << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Dequantize one row of any dtype into dst[cols]. */
static void td_row(const TDModel *m, const TDTensor *t, int r, float *dst)
{
    if (t->dtype == TD_Q4) {
        int nb = t->cols / 32;
        size_t data = t->offset + (size_t)r * (size_t)nb * 16;
        size_t sc = t->scale_offset + (size_t)r * (size_t)nb * 2;
        int o = 0;
        for (int b = 0; b < nb; b++) {
            uint16_t bits;
            memcpy(&bits, m->bin + sc + (size_t)b * 2, 2);
            float s = td_bf16(bits);
            const uint8_t *bytes = m->bin + data + (size_t)b * 16;
            for (int k = 0; k < 16; k++) dst[o++] = (float)((int)(bytes[k] & 15) - 8) * s;
            for (int k = 0; k < 16; k++) dst[o++] = (float)((int)(bytes[k] >> 4) - 8) * s;
        }
    } else if (t->dtype == TD_INT8) {
        const int8_t *q = (const int8_t *)(m->bin + t->offset + (size_t)r * (size_t)t->cols);
        float s;
        memcpy(&s, m->bin + t->scale_offset + (size_t)r * 4, 4);
        for (int i = 0; i < t->cols; i++) dst[i] = (float)q[i] * s;
    } else {
        memcpy(dst, m->bin + t->offset + (size_t)r * (size_t)t->cols * 4, (size_t)t->cols * 4);
    }
}

/* y[M,N] = x[M,K] @ W[N,K]^T + b */
static void td_gemm(TDModel *m, const float *x, int M, int K, const float *W, int N,
                    const float *b, float *y)
{
    if (m->have_blas) {
        float beta = 0.0f;
        if (b != NULL) {
            for (int i = 0; i < M; i++) memcpy(y + (size_t)i * N, b, (size_t)N * 4);
            beta = 1.0f;
        }
        if (m->f64 != NULL) {
            m->f64(101, 111, 112, M, N, K, 1.0f, x, K, W, K, beta, y, N);
        } else {
            m->f32(101, 111, 112, M, N, K, 1.0f, x, K, W, K, beta, y, N);
        }
        return;
    }
    for (int i = 0; i < M; i++) {
        const float *xr = x + (size_t)i * K;
        float *yr = y + (size_t)i * N;
        for (int n = 0; n < N; n++) {
            const float *wr = W + (size_t)n * K;
            float s = b != NULL ? b[n] : 0.0f;
            for (int k = 0; k < K; k++) s += xr[k] * wr[k];
            yr[n] = s;
        }
    }
}

/* C = alpha * A @ B^T (transB=1) or A @ B (transB=0), row-major, explicit leading dims. */
static void td_sgemm(TDModel *m, int M, int N, int K, float alpha, const float *A, int lda,
                     const float *B, int ldb, int transB, float *C, int ldc)
{
    int tb = transB ? 112 : 111;
    if (m->f64 != NULL) {
        m->f64(101, 111, tb, M, N, K, alpha, A, lda, B, ldb, 0.0f, C, ldc);
    } else {
        m->f32(101, 111, tb, M, N, K, alpha, A, lda, B, ldb, 0.0f, C, ldc);
    }
}

static void td_layernorm(const float *x, int rows, int n, const float *w, const float *b,
                         float eps, float *y)
{
    for (int r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * n;
        float *yr = y + (size_t)r * n;
        double sum = 0.0, sumsq = 0.0;
        for (int i = 0; i < n; i++) {
            double v = xr[i];
            sum += v;
            sumsq += v * v;
        }
        float mean = (float)(sum / n);
        double var = sumsq / n - (double)mean * mean;
        if (var < 0.0) var = 0.0;
        float inv = (float)(1.0 / sqrt(var + eps));
        for (int i = 0; i < n; i++) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

/* erff identical to the PHP engine's Abramowitz-Stegun 7.1.26 polynomial. */
static double td_erf(double x)
{
    double s = x < 0 ? -1.0 : 1.0;
    double a = fabs(x);
    double t = 1.0 / (1.0 + 0.3275911 * a);
    double y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
        - 0.284496736) * t + 0.254829592) * t) * exp(-a * a);
    return s * y;
}

static void td_gelu_inplace(float *x, int n, const float *lut)
{
    for (int i = 0; i < n; i++) {
        float v = x[i];
        if (v <= TD_GELU_LO) {
            x[i] = 0.0f;
        } else if (v >= TD_GELU_HI) {
            x[i] = v;
        } else {
            float f = (v - TD_GELU_LO) * TD_GELU_SCALE;
            int idx = (int)f;
            float frac = f - (float)idx;
            x[i] = lut[idx] + (lut[idx + 1] - lut[idx]) * frac;
        }
    }
}

static float *td_gelu_table(void)
{
    float *t = (float *)malloc((TD_GELU_N + 1) * sizeof(float));
    if (t == NULL) return NULL;
    for (int i = 0; i <= TD_GELU_N; i++) {
        double v = TD_GELU_LO + (double)i * (TD_GELU_HI - TD_GELU_LO) / TD_GELU_N;
        t[i] = (float)(0.5 * v * (1.0 + td_erf(v * 0.70710678118654752440)));
    }
    return t;
}

/*
 * Decidora block mask: a token sees its own block and, for question blocks, the
 * whole state block. State tokens see only the state.
 */
static void td_mask(const int32_t *blk, int T, uint8_t *out)
{
    for (int i = 0; i < T; i++) {
        int any = 0;
        for (int j = 0; j < T; j++) {
            int v = blk[i] == blk[j] || (blk[i] != 0 && blk[j] == 0);
            out[(size_t)i * T + j] = (uint8_t)(v ? 1 : 0);
            any |= v;
        }
        if (!any) out[(size_t)i * T + i] = 1;
    }
}

/*
 * Attention over T tokens, heads * dh == d, rows of q/k/v are strided by `stride`
 * (fused q|k|v layout uses 3*d). out is T*d.
 *
 * With CBLAS the two per-head products run in sgemm (strided leading dimensions), so
 * only the masked softmax stays scalar. Without it a plain scalar loop is used.
 */
static void td_attention(TDModel *m, const float *q, const float *k, const float *v, int T, int stride,
                         int heads, int dh, float scale, const uint8_t *mask,
                         float *out, float *scores, float *probs)
{
    if (!m->have_blas) {
        for (int h = 0; h < heads; h++) {
            int off = h * dh;
            for (int i = 0; i < T; i++) {
                const float *qp = q + (size_t)i * stride + off;
                const uint8_t *mrow = mask + (size_t)i * T;
                float mx = -INFINITY;
                for (int j = 0; j < T; j++) {
                    if (!mrow[j]) {
                        scores[j] = -INFINITY;
                        continue;
                    }
                    const float *kp = k + (size_t)j * stride + off;
                    float s = 0.0f;
                    for (int t = 0; t < dh; t++) s += qp[t] * kp[t];
                    s *= scale;
                    scores[j] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (int j = 0; j < T; j++) {
                    float e = scores[j] == -INFINITY ? 0.0f : expf(scores[j] - mx);
                    probs[j] = e;
                    sum += e;
                }
                float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                float *orow = out + (size_t)i * (size_t)(heads * dh) + off;
                for (int t = 0; t < dh; t++) orow[t] = 0.0f;
                for (int j = 0; j < T; j++) {
                    float p = probs[j] * inv;
                    if (p == 0.0f) continue;
                    const float *vp = v + (size_t)j * stride + off;
                    for (int t = 0; t < dh; t++) orow[t] += p * vp[t];
                }
            }
        }
        return;
    }
    /* full score matrix for one head at a time, row-major T x T */
    for (int h = 0; h < heads; h++) {
        int off = h * dh;
        td_sgemm(m, T, T, dh, scale, q + off, stride, k + off, stride, 1, scores, T);
        for (int i = 0; i < T; i++) {
            float *row = scores + (size_t)i * T;
            const uint8_t *mrow = mask + (size_t)i * T;
            float mx = -INFINITY;
            for (int j = 0; j < T; j++) {
                if (!mrow[j]) {
                    row[j] = -INFINITY;
                } else if (row[j] > mx) {
                    mx = row[j];
                }
            }
            float sum = 0.0f;
            for (int j = 0; j < T; j++) {
                float e = row[j] == -INFINITY ? 0.0f : expf(row[j] - mx);
                row[j] = e;
                sum += e;
            }
            float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
            for (int j = 0; j < T; j++) row[j] *= inv;
        }
        td_sgemm(m, T, dh, T, 1.0f, scores, T, v + off, stride, 0, out + off, heads * dh);
    }
}

/* ------------------------------------------------------------------ API */

TD_API void *td_create(const uint8_t *bin, size_t len)
{
    TDModel *m = (TDModel *)calloc(1, sizeof(TDModel));
    if (m == NULL) return NULL;
    m->bin = (uint8_t *)malloc(len ? len : 1);
    if (m->bin == NULL) {
        free(m);
        return NULL;
    }
    memcpy(m->bin, bin, len);
    m->bin_len = len;
    return m;
}

TD_API void td_destroy(void *h)
{
    TDModel *m = (TDModel *)h;
    if (m == NULL) return;
    for (int i = 0; i < m->nt; i++) {
        free(m->t[i].name);
        free(m->t[i].w);
    }
    free(m->t);
    if (m->blocks != NULL) {
        for (int l = 0; l < m->layers; l++) {
            free(m->blocks[l].qkv_w);
            free(m->blocks[l].qkv_b);
            free(m->blocks[l].o_w);
            free(m->blocks[l].o_b);
            free(m->blocks[l].ln1_w);
            free(m->blocks[l].ln1_b);
            free(m->blocks[l].fc_w);
            free(m->blocks[l].fc_b);
            free(m->blocks[l].fc2_w);
            free(m->blocks[l].fc2_b);
            free(m->blocks[l].ln2_w);
            free(m->blocks[l].ln2_b);
        }
        free(m->blocks);
    }
    free(m->word_w);
    free(m->state_pos);
    free(m->question_pos);
    free(m->pos_w);
    free(m->type0);
    free(m->eln_w);
    free(m->eln_b);
    free(m->proj_w);
    free(m->proj_b);
    free(m->gelu);
    free(m->bin);
    free(m);
}

static char *td_strdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p != NULL) memcpy(p, s, n);
    return p;
}

TD_API int td_add_tensor(void *h, const char *name, int dtype, int rows, int cols,
                  size_t offset, size_t scale_offset)
{
    TDModel *m = (TDModel *)h;
    if (rows <= 0 || cols <= 0) {
        snprintf(m->err, sizeof m->err, "bad shape for %s", name);
        return 1;
    }
    size_t need_a, need_b = 0;
    if (dtype == TD_F32) {
        need_a = (size_t)rows * (size_t)cols * 4;
    } else if (dtype == TD_INT8) {
        need_a = (size_t)rows * (size_t)cols;
        need_b = (size_t)rows * 4;
    } else if (dtype == TD_Q4) {
        if (cols % 32 != 0) {
            snprintf(m->err, sizeof m->err, "q4 width is not a multiple of 32: %s", name);
            return 1;
        }
        size_t nb = (size_t)cols / 32;
        need_a = (size_t)rows * nb * 16;
        need_b = (size_t)rows * nb * 2;
    } else {
        snprintf(m->err, sizeof m->err, "unknown dtype for %s", name);
        return 1;
    }
    if (offset + need_a > m->bin_len || scale_offset + need_b > m->bin_len) {
        snprintf(m->err, sizeof m->err, "tensor out of bounds: %s", name);
        return 1;
    }
    if (m->nt == m->cap) {
        int cap = m->cap ? m->cap * 2 : 64;
        TDTensor *n = (TDTensor *)realloc(m->t, sizeof(TDTensor) * (size_t)cap);
        if (n == NULL) return 1;
        m->t = n;
        m->cap = cap;
    }
    TDTensor *t = &m->t[m->nt++];
    memset(t, 0, sizeof *t);
    t->name = td_strdup(name);
    t->dtype = dtype;
    t->rows = rows;
    t->cols = cols;
    t->offset = offset;
    t->scale_offset = scale_offset;
    if (t->name == NULL) return 1;
    return 0;
}

TD_API int td_cfg(void *h, int d, int layers, int heads, int emb, float ln_eps,
                  int separate)
{
    TDModel *m = (TDModel *)h;
    m->d = d;
    m->layers = layers;
    m->heads = heads;
    m->emb = emb;
    m->ln_eps = ln_eps;
    m->separate = separate;
    return 0;
}

TD_API int td_blas(void *h, const char *path)
{
    TDModel *m = (TDModel *)h;
    if (path == NULL || path[0] == '\0') return 0;
    td_lib lib = td_openlib(path);
    if (lib == NULL) return 0;
    void *s64 = td_sym(lib, "scipy_cblas_sgemm64_");
    if (s64 == NULL) s64 = td_sym(lib, "cblas_sgemm64_");
    if (s64 != NULL) {
        m->f64 = (td_sgemm64)s64;
        m->blas = lib;
        m->have_blas = 1;
        return 1;
    }
    void *s32 = td_sym(lib, "cblas_sgemm");
    if (s32 != NULL) {
        m->f32 = (td_sgemm32)s32;
        m->blas = lib;
        m->have_blas = 1;
        return 1;
    }
    return 0;
}

static float *td_dense(TDModel *m, const char *name)
{
    TDTensor *t = td_find(m, name);
    if (t == NULL) {
        snprintf(m->err, sizeof m->err, "missing tensor %s", name);
        return NULL;
    }
    int n = t->rows;
    int c = t->cols;
    float *w = (float *)malloc((size_t)n * c * 4);
    if (w == NULL) {
        snprintf(m->err, sizeof m->err, "out of memory for %s", name);
        return NULL;
    }
    for (int r = 0; r < n; r++) td_row(m, t, r, w + (size_t)r * c);
    return w;
}

TD_API int td_prepare(void *h)
{
    TDModel *m = (TDModel *)h;
    if (m->layers <= 0 || m->heads <= 0) {
        td_fail(m, "bad config");
        return 1;
    }
    TDTensor *proj = td_find(m, "proj.weight");
    TDTensor *fc0 = td_find(m, "blocks.0.fc.weight");
    TDTensor *word = td_find(m, "word.weight");
    if (proj == NULL || fc0 == NULL || word == NULL) {
        td_fail(m, "missing projection/ffn/word tensors");
        return 1;
    }
    m->d = proj->rows;
    m->emb = proj->cols;
    m->ffn = fc0->rows;
    int d = m->d, emb = m->emb;
    if (d % m->heads != 0 || word->cols != emb) {
        td_fail(m, "shape mismatch between tensors and config");
        return 1;
    }
    m->word_w = td_dense(m, "word.weight");
    if (m->separate) {
        m->state_pos = td_dense(m, "state_position.weight");
        m->question_pos = td_dense(m, "question_position.weight");
        if (m->state_pos == NULL || m->question_pos == NULL) return 1;
    } else {
        m->pos_w = td_dense(m, "position.weight");
        if (m->pos_w == NULL) return 1;
    }
    m->type0 = td_dense(m, "type0");
    m->eln_w = td_dense(m, "emb_norm.weight");
    m->eln_b = td_dense(m, "emb_norm.bias");
    m->proj_w = td_dense(m, "proj.weight");
    m->proj_b = td_dense(m, "proj.bias");
    if (m->word_w == NULL || m->type0 == NULL || m->eln_w == NULL ||
        m->eln_b == NULL || m->proj_w == NULL || m->proj_b == NULL) {
        return 1;
    }
    m->blocks = (TDBlock *)calloc((size_t)m->layers, sizeof(TDBlock));
    if (m->blocks == NULL) {
        td_fail(m, "out of memory for blocks");
        return 1;
    }
    for (int l = 0; l < m->layers; l++) {
        char name[64];
        TDBlock *b = &m->blocks[l];
#define TD_GET(field, suffix)                                                        \
    snprintf(name, sizeof name, "blocks.%d." suffix, l);                           \
    b->field = td_dense(m, name);                                              \
    if (b->field == NULL) return 1;
        TD_GET(o_w, "o.weight")
        TD_GET(o_b, "o.bias")
        TD_GET(ln1_w, "ln1.weight")
        TD_GET(ln1_b, "ln1.bias")
        TD_GET(fc_w, "fc.weight")
        TD_GET(fc_b, "fc.bias")
        TD_GET(fc2_w, "fc2.weight")
        TD_GET(fc2_b, "fc2.bias")
        TD_GET(ln2_w, "ln2.weight")
        TD_GET(ln2_b, "ln2.bias")
#undef TD_GET
        b->qkv_w = (float *)malloc((size_t)3 * d * d * 4);
        b->qkv_b = (float *)malloc((size_t)3 * d * 4);
        if (b->qkv_w == NULL || b->qkv_b == NULL) {
            td_fail(m, "out of memory for qkv");
            return 1;
        }
        const char *parts[3] = {"q", "k", "v"};
        for (int p = 0; p < 3; p++) {
            char wn[64], bn[64];
            snprintf(wn, sizeof wn, "blocks.%d.%s.weight", l, parts[p]);
            snprintf(bn, sizeof bn, "blocks.%d.%s.bias", l, parts[p]);
            TDTensor *tw = td_find(m, wn);
            TDTensor *tb = td_find(m, bn);
            if (tw == NULL || tb == NULL) {
                snprintf(m->err, sizeof m->err, "missing tensor %s", wn);
                return 1;
            }
            for (int r = 0; r < d; r++) {
                td_row(m, tw, r, b->qkv_w + (size_t)(p * d + r) * d);
                float bias;
                memcpy(&bias, m->bin + tb->offset + (size_t)r * 4, 4);
                b->qkv_b[p * d + r] = bias;
            }
        }
    }
    m->gelu = td_gelu_table();
    if (m->gelu == NULL) {
        td_fail(m, "out of memory for gelu table");
        return 1;
    }
    m->ready = 1;
    return 0;
}

TD_API const char *td_error(void *h)
{
    TDModel *m = (TDModel *)h;
    return m->err;
}

TD_API int td_has_blas(void *h)
{
    TDModel *m = (TDModel *)h;
    return m->have_blas;
}

TD_API int td_forward(void *h, const int32_t *ids, const int32_t *pos, const int32_t *blk,
               int T, float *out)
{
    TDModel *m = (TDModel *)h;
    if (!m->ready) {
        td_fail(m, "not prepared");
        return 1;
    }
    if (T <= 0) {
        td_fail(m, "empty input");
        return 1;
    }
    int d = m->d, emb = m->emb, ffn = m->ffn, H = m->heads, dh = d / H;
    size_t sz = (size_t)T * (size_t)d;
    size_t sz_emb = (size_t)T * (size_t)emb;
    size_t sz_ffn = (size_t)T * (size_t)ffn;
    float *x = (float *)malloc(sz * 4);
    float *x2 = (float *)malloc(sz * 4);
    float *heet = (float *)malloc(sz_emb * 4);
    float *qkv = (float *)malloc(sz * 3 * 4);
    float *att = (float *)malloc(sz * 4);
    float *f = (float *)malloc(sz_ffn * 4);
    float *tmp = (float *)malloc((size_t)emb * 4);
    float *scores = (float *)malloc((size_t)T * (size_t)T * 4);
    float *probs = (float *)malloc((size_t)T * 4);
    uint8_t *mask = (uint8_t *)malloc((size_t)T * T);
    if (!x || !x2 || !heet || !qkv || !att || !f || !tmp || !scores || !probs || !mask) {
        td_fail(m, "out of memory");
        free(x); free(x2); free(heet); free(qkv); free(att); free(f); free(tmp);
        free(scores); free(probs); free(mask);
        return 1;
    }

    td_mask(blk, T, mask);

    /* embeddings: word + block position table + type0, then projection to d */
    for (int t = 0; t < T; t++) {
        float *er = heet + (size_t)t * emb;
        const float *pr = (m->separate
            ? (blk[t] == 0 ? m->state_pos : m->question_pos)
            : m->pos_w) + (size_t)pos[t] * emb;
        memcpy(er, m->word_w + (size_t)ids[t] * emb, (size_t)emb * 4);
        for (int i = 0; i < emb; i++) er[i] += pr[i] + m->type0[i];
    }
    td_layernorm(heet, T, emb, m->eln_w, m->eln_b, m->ln_eps, heet);
    td_gemm(m, heet, T, emb, m->proj_w, d, m->proj_b, x);

    float scale = (float)(1.0 / sqrt((double)d / H));
    for (int l = 0; l < m->layers; l++) {
        TDBlock *b = &m->blocks[l];
        td_gemm(m, x, T, d, b->qkv_w, 3 * d, b->qkv_b, qkv);
        td_attention(m, qkv, qkv + d, qkv + 2 * d, T, 3 * d, H, dh, scale, mask, att, scores, probs);
        td_gemm(m, att, T, d, b->o_w, d, b->o_b, x2);
        for (size_t i = 0; i < sz; i++) x2[i] += x[i];
        td_layernorm(x2, T, d, b->ln1_w, b->ln1_b, m->ln_eps, x);
        td_gemm(m, x, T, d, b->fc_w, ffn, b->fc_b, f);
        td_gelu_inplace(f, T * ffn, m->gelu);
        td_gemm(m, f, T, ffn, b->fc2_w, d, b->fc2_b, x2);
        for (size_t i = 0; i < sz; i++) x2[i] += x[i];
        td_layernorm(x2, T, d, b->ln2_w, b->ln2_b, m->ln_eps, x);
    }
    memcpy(out, x, sz * 4);

    free(x); free(x2); free(heet); free(qkv); free(att); free(f); free(tmp);
    free(scores); free(probs); free(mask);
    return 0;
}
