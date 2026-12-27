// CPU kernel of the EAGLE-3 draft head (ngpu/head.py): int4 matrix times a few vectors, AVX-512, on a small thread pool.
// Built on demand by ngpu/head.py with the MSVC that is already installed: cl /O2 /arch:AVX512 /MT /LD head_kern.cc
//
// A matrix [rows][cols], cols a multiple of 128, is stored as the engine stores its weights (recipe rtn_v1): signed int4 with one
// f32 scale per row and 128 columns. Here: nib[rows][cols / 2], byte j = (q[2j] + 8) | (q[2j + 1] + 8) << 4, and
// scale[rows][cols / 128]. A step of the head reads all of its 109M weights once, so memory traffic sets the time: 55 MB in int4.
// The vectors are rounded to int16 with one scale per vector, so a group of 128 is 4 vpmaddwd.
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include <cmath>

#define API extern "C" __declspec(dllexport)

namespace {

struct Work {                              // one job; lives on the caller's stack
    void (*fn)(void*, int);
    void* ctx;
    int chunks;
    std::atomic<int> next{0}, left{0}, active{0};
    void run() {
        for (;;) {
            int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= chunks) return;
            fn(ctx, i);
            left.fetch_sub(1, std::memory_order_release);
        }
    }
};

struct Pool {
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable cv;
    std::atomic<uint64_t> serial{0};      // jobs posted
    Work* cur = nullptr;                   // under m
    std::atomic<bool> quit{false};
    int spin_us = 300;                     // a worker spins this long after its last job before it sleeps

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            auto t0 = std::chrono::steady_clock::now();
            while (serial.load(std::memory_order_acquire) == seen && !quit.load()) {
                _mm_pause();
                if (std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(spin_us)) {
                    std::unique_lock<std::mutex> l(m);
                    cv.wait(l, [&] { return serial.load() != seen || quit.load(); });
                }
            }
            if (quit.load()) return;
            Work* w;
            {
                std::lock_guard<std::mutex> l(m);
                seen = serial.load();
                w = cur;
                if (w) w->active.fetch_add(1);
            }
            if (w) {
                w->run();
                w->active.fetch_sub(1, std::memory_order_release);
            }
        }
    }
    void run(void (*f)(void*, int), void* c, int n) {
        if (workers.empty() || n <= 1) {
            for (int i = 0; i < n; i++) f(c, i);
            return;
        }
        Work w;
        w.fn = f; w.ctx = c; w.chunks = n;
        w.left.store(n);
        {
            std::lock_guard<std::mutex> l(m);
            cur = &w;
            serial.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        w.run();
        while (w.left.load(std::memory_order_acquire) > 0) _mm_pause();
        {
            std::lock_guard<std::mutex> l(m);
            cur = nullptr;                 // no worker takes this job any more
        }
        while (w.active.load(std::memory_order_acquire) > 0) _mm_pause();
    }
    void resize(int n) {
        quit.store(true);
        { std::lock_guard<std::mutex> l(m); }
        cv.notify_all();
        for (auto& t : workers) t.join();
        workers.clear();
        quit.store(false);
        for (int i = 1; i < n; i++) workers.emplace_back([this] { loop(); });
    }
};

Pool& pool = *new Pool;   // never destroyed: at process exit its threads just end

struct Job {
    const uint8_t* nib; const float* scale; int rows, cols, B;
    const int16_t* act;      // [B][groups][4][32]
    const float* corr;       // [B][groups]: 8 x sum of the group's values (the weights are stored + 8)
    const float* inv;        // [B]
    float* y;                // [B][rows]
    int per;                 // rows per chunk
};

// the 128 weights of one group times one vector's values: 16 partial sums
static inline __m512i group(const uint8_t* w, const int16_t* a) {
    const __m512i m4 = _mm512_set1_epi8(0x0f), z = _mm512_setzero_si512();
    const __m512i W = _mm512_loadu_si512(w);
    const __m512i L = _mm512_and_si512(W, m4), H = _mm512_and_si512(_mm512_srli_epi16(W, 4), m4);
    return _mm512_add_epi32(
        _mm512_add_epi32(_mm512_madd_epi16(_mm512_unpacklo_epi8(L, z), _mm512_loadu_si512(a)),
                         _mm512_madd_epi16(_mm512_unpackhi_epi8(L, z), _mm512_loadu_si512(a + 32))),
        _mm512_add_epi32(_mm512_madd_epi16(_mm512_unpacklo_epi8(H, z), _mm512_loadu_si512(a + 64)),
                         _mm512_madd_epi16(_mm512_unpackhi_epi8(H, z), _mm512_loadu_si512(a + 96))));
}

void rows_chunk(void* p, int ci) {
    const Job& j = *(const Job*)p;
    const int G = j.cols / 128, r0 = ci * j.per, r1 = r0 + j.per < j.rows ? r0 + j.per : j.rows;
    for (int r = r0; r < r1; r++) {
        const uint8_t* w = j.nib + (size_t)r * (j.cols / 2);
        const float* s = j.scale + (size_t)r * G;
        _mm_prefetch((const char*)(w + j.cols / 2), _MM_HINT_T0);
        for (int b = 0; b < j.B; b++) {      // a row is at most 2 KB and stays in the first cache for the other vectors
            const int16_t* a = j.act + (size_t)b * G * 128;
            const float* c = j.corr + (size_t)b * G;
            __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
            float fix = 0;
            int g = 0;
            for (; g + 1 < G; g += 2) {
                acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(group(w + 64 * g, a + 128 * g)), _mm512_set1_ps(s[g]), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(group(w + 64 * g + 64, a + 128 * g + 128)), _mm512_set1_ps(s[g + 1]), acc1);
                fix += s[g] * c[g] + s[g + 1] * c[g + 1];
            }
            if (g < G) {
                acc0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(group(w + 64 * g, a + 128 * g)), _mm512_set1_ps(s[g]), acc0);
                fix += s[g] * c[g];
            }
            j.y[(size_t)b * j.rows + r] = (_mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) - fix) * j.inv[b];
        }
    }
}

struct SignJob {
    const uint8_t* bits; const float* rowscale; int rows, cols;
    const int16_t* act; int total; float inv; float* y; int per;
};

// 1-bit weights: y[r] = rowscale[r] (sum of the values where the bit is set - sum where it is not)
void sign_chunk(void* p, int ci) {
    const SignJob& j = *(const SignJob*)p;
    const int n = j.cols / 32, r0 = ci * j.per, r1 = r0 + j.per < j.rows ? r0 + j.per : j.rows;
    const __m512i one = _mm512_set1_epi16(1);
    for (int r = r0; r < r1; r++) {
        const uint32_t* k = (const uint32_t*)(j.bits + (size_t)r * (j.cols / 8));
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        int i = 0;
        for (; i + 1 < n; i += 2) {
            a0 = _mm512_mask_add_epi16(a0, k[i], a0, _mm512_loadu_si512(j.act + 32 * i));
            a1 = _mm512_mask_add_epi16(a1, k[i + 1], a1, _mm512_loadu_si512(j.act + 32 * i + 32));
        }
        if (i < n) a0 = _mm512_mask_add_epi16(a0, k[i], a0, _mm512_loadu_si512(j.act + 32 * i));
        const int set = _mm512_reduce_add_epi32(_mm512_add_epi32(_mm512_madd_epi16(a0, one), _mm512_madd_epi16(a1, one)));
        j.y[r] = (float)(2 * set - j.total) * j.rowscale[r] * j.inv;
    }
}

// e^x for x <= 0, about 1e-7 relative: the attention's softmax, whose scores have their maximum taken off
static inline __m512 exp_neg(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 p = _mm512_set1_ps(1.0f / 720);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, n);
}

thread_local std::vector<float> t_score;
thread_local std::vector<int16_t> t_act;
thread_local std::vector<float> t_corr;

// x [B][cols] f32 -> int16 in the order the kernel reads them, the corrections, and 1 / scale per vector
void prepare(const float* x, int B, int cols, int16_t* act, float* corr, float* inv) {
    const int G = cols / 128;
    for (int b = 0; b < B; b++) {
        const float* v = x + (size_t)b * cols;
        __m512 mx = _mm512_setzero_ps();
        for (int i = 0; i < cols; i += 16) mx = _mm512_max_ps(mx, _mm512_abs_ps(_mm512_loadu_ps(v + i)));
        float top = _mm512_reduce_max_ps(mx);
        if (!(top > 0) || !std::isfinite(top)) top = 1;
        const float k = 32767.0f / top;
        inv[b] = 1.0f / k;
        for (int g = 0; g < G; g++) {
            int16_t q[128];
            for (int i = 0; i < 128; i += 16)
                _mm256_storeu_si256((__m256i*)(q + i), _mm512_cvtsepi32_epi16(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(v + 128 * g + i), _mm512_set1_ps(k)))));
            int16_t* a = act + ((size_t)b * G + g) * 128;
            int32_t sum = 0;
            for (int i = 0; i < 128; i++) sum += q[i];
            // weight 2j is the low nibble of byte j; unpacklo with zeros turns bytes 0..7 of each 16-byte lane into words,
            // unpackhi bytes 8..15
            for (int lane = 0; lane < 4; lane++)
                for (int k8 = 0; k8 < 8; k8++) {
                    const int lo = 16 * lane + k8, hi = lo + 8, at = 8 * lane + k8;
                    a[at] = q[2 * lo];
                    a[32 + at] = q[2 * hi];
                    a[64 + at] = q[2 * lo + 1];
                    a[96 + at] = q[2 * hi + 1];
                }
            corr[(size_t)b * G + g] = 8.0f * (float)sum;
        }
    }
}

}  // namespace

API int hk_threads(int n) {
    if (n < 1) n = 1;
    if (n > 8) n = 8;
    pool.resize(n);
    return n;
}

API void hk_spin_us(int us) { pool.spin_us = us; }

// y[b][r] = sum over the columns of W[r][c] x[b][c]; B at most 8
API int hk_mv4(const uint8_t* nib, const float* scale, int rows, int cols, const float* x, int B, float* y) {
    if (cols % 128 || B < 1 || B > 8) return 1;
    const int G = cols / 128;
    t_act.resize((size_t)B * G * 128);
    t_corr.resize((size_t)B * G);
    float inv[8];
    prepare(x, B, cols, t_act.data(), t_corr.data(), inv);
    Job j{nib, scale, rows, cols, B, t_act.data(), t_corr.data(), inv, y, 0};
    j.per = rows >= 4096 ? 128 : 64;
    pool.run(rows_chunk, &j, (rows + j.per - 1) / j.per);
    return 0;
}

// One query row of attention over a cache, for every head: out[h] = softmax(q[h] . K[h / rep][j] / 8) V[h / rep][j], j = lo .. lo + n - 1.
// q, out [nkv * rep][64]; K, V [nkv][cap][64]. One thread: about a million products at 500 positions
API int hk_attn(const float* q, const float* K, const float* V, int nkv, int rep, int cap, int lo, int n, float* out) {
    if (n < 1 || lo < 0 || lo + n > cap) return 1;
    t_score.resize((size_t)n + 16);
    float* s = t_score.data();
    for (int h = 0; h < nkv * rep; h++) {
        const float* k = K + ((size_t)(h / rep) * cap + lo) * 64;
        const float* v = V + ((size_t)(h / rep) * cap + lo) * 64;
        const float* x = q + (size_t)h * 64;
        const __m512 q0 = _mm512_loadu_ps(x), q1 = _mm512_loadu_ps(x + 16), q2 = _mm512_loadu_ps(x + 32), q3 = _mm512_loadu_ps(x + 48);
        float top = -INFINITY;
        for (int j = 0; j < n; j++) {
            const float* r = k + (size_t)j * 64;
            const __m512 a = _mm512_fmadd_ps(q1, _mm512_loadu_ps(r + 16), _mm512_mul_ps(q0, _mm512_loadu_ps(r)));
            const __m512 b = _mm512_fmadd_ps(q3, _mm512_loadu_ps(r + 48), _mm512_mul_ps(q2, _mm512_loadu_ps(r + 32)));
            s[j] = _mm512_reduce_add_ps(_mm512_add_ps(a, b)) * 0.125f;
            if (s[j] > top) top = s[j];
        }
        if (!std::isfinite(top)) return 2;
        for (int j = n; j < n + 16; j++) s[j] = -INFINITY;           // the padding weighs nothing
        float sum = 0;
        for (int j = 0; j < n; j += 16) {
            const __m512 e = exp_neg(_mm512_sub_ps(_mm512_loadu_ps(s + j), _mm512_set1_ps(top)));
            _mm512_storeu_ps(s + j, e);
            sum += _mm512_reduce_add_ps(e);
        }
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int j = 0; j < n; j++) {
            const float* r = v + (size_t)j * 64;
            const __m512 w = _mm512_set1_ps(s[j]);
            a0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(r), a0);
            a1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(r + 16), a1);
            a2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(r + 32), a2);
            a3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(r + 48), a3);
        }
        const __m512 inv = _mm512_set1_ps(1.0f / sum);
        float* o = out + (size_t)h * 64;
        _mm512_storeu_ps(o, _mm512_mul_ps(a0, inv));
        _mm512_storeu_ps(o + 16, _mm512_mul_ps(a1, inv));
        _mm512_storeu_ps(o + 32, _mm512_mul_ps(a2, inv));
        _mm512_storeu_ps(o + 48, _mm512_mul_ps(a3, inv));
    }
    return 0;
}

thread_local std::vector<float> t_raw, t_smp, t_val, t_tmp;
thread_local std::vector<int> t_idx;

// For the k-row engine (engine/host_work.candidates, whose ids these are): the ids of the k highest of the LM head's n screen
// logits raw, ascending, in vocabulary order (raw is in the NPU's order: per 64 rows the 16-row blocks 0, 2, 1, 3). Returns k, or
// -1 where that cannot be said for sure (a value that is not finite or huge, a tie at the k-th value, a small or ragged
// vocabulary, too few values over the threshold); the caller then takes the slow way. raw is the NPU's buffer: it is read once.
// The threshold comes from every 64th value (candidates takes every 16th): the k highest are the same whatever it is.
API int hk_top(const float* raw, int n, int k, int* ids) {
    if (n % 64 || k < 1 || n < 8 * k) return -1;
    t_raw.resize(n); t_smp.resize(n / 64); t_val.resize((size_t)n + 16); t_tmp.resize((size_t)n + 16); t_idx.resize((size_t)n + 16);
    float* a = t_raw.data();
    const __m512 huge = _mm512_set1_ps(1e30f);
    __mmask16 bad = 0;
    for (int i = 0; i < n; i += 16) {
        const __m512 v = _mm512_loadu_ps(raw + i);
        _mm512_storeu_ps(a + i, v);
        bad |= _mm512_cmp_ps_mask(_mm512_abs_ps(v), huge, _CMP_NLT_UQ);   // also a NaN
        if (!(i & 63)) t_smp[i / 64] = _mm512_cvtss_f32(v);
    }
    if (bad) return -1;
    const int ns = n / 64, want = k / 16 + 2, r = ns < want ? ns : want;   // about 64 r values reach the threshold
    std::nth_element(t_smp.begin(), t_smp.end() - r, t_smp.end());
    const __m512 th = _mm512_set1_ps(t_smp[ns - r]);
    int cnt = 0;
    __m512i at = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (int i = 0; i < n; i += 16) {
        const __m512 v = _mm512_loadu_ps(a + i);
        const __mmask16 m = _mm512_cmp_ps_mask(v, th, _CMP_GE_OQ);
        if (m) {
            _mm512_mask_compressstoreu_ps(t_val.data() + cnt, m, v);
            _mm512_mask_compressstoreu_epi32(t_idx.data() + cnt, m, at);
            cnt += _mm_popcnt_u32(m);
        }
        at = _mm512_add_epi32(at, _mm512_set1_epi32(16));
    }
    if (cnt < k) return -1;
    std::copy(t_val.begin(), t_val.begin() + cnt, t_tmp.begin());
    std::nth_element(t_tmp.begin(), t_tmp.begin() + (cnt - k), t_tmp.begin() + cnt);
    const float kth = t_tmp[cnt - k];
    static const int block[4] = {0, 2, 1, 3};
    int m = 0;
    for (int j = 0; j < cnt; j++)
        if (t_val[j] >= kth) {
            if (m == k) return -1;             // a tie at the k-th value
            const int p = t_idx[j];
            ids[m++] = (p & ~63) | (block[(p >> 4) & 3] << 4) | (p & 15);
        }
    if (m != k) return -1;
    std::sort(ids, ids + k);
    return k;
}

// the 1-bit screen: bits[rows][cols / 8] (bit c of a row set: the weight is positive), one scale per row, one vector
API int hk_sign(const uint8_t* bits, const float* rowscale, int rows, int cols, const float* x, float* y) {
    if (cols % 32 || cols > 65536) return 1;
    const int n = cols / 32;
    __m512 mx = _mm512_setzero_ps();
    int i = 0;
    float top = 0;
    for (; i + 16 <= cols; i += 16) mx = _mm512_max_ps(mx, _mm512_abs_ps(_mm512_loadu_ps(x + i)));
    top = _mm512_reduce_max_ps(mx);
    for (; i < cols; i++) top = std::fabs(x[i]) > top ? std::fabs(x[i]) : top;
    if (!(top > 0) || !std::isfinite(top)) top = 1;
    const float k = 32767.0f / (float)((n + 1) / 2) / top;   // each of the two sums adds (n + 1) / 2 values at most
    t_act.resize(cols);
    int total = 0;
    for (i = 0; i < cols; i++) {
        const int v = (int)std::lrintf(x[i] * k);
        t_act[i] = (int16_t)v;
        total += v;
    }
    SignJob j{bits, rowscale, rows, cols, t_act.data(), total, 1.0f / k, y, 256};
    pool.run(sign_chunk, &j, (rows + j.per - 1) / j.per);
    return 0;
}
