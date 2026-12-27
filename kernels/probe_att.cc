// Attention for KR_K token rows (1, 2, 4 or 8) in one phase, for heads of 64 and one KV head per lane (Llama 3.2 1B).
// The KV cache is streamed once for all rows. Core hh of a lane has query heads 2 hh and 2 hh + 1 of the lane's KV head.
//
// Input of a phase, in objects of 4224 bf16 values:
//   1. parameters: int32 T (position of row 0), then from value 64 on, per row, RoPE's cos_hi cos_lo sin_hi sin_lo (32 each)
//   2. per row 384 values: q of 4 heads | k | v
//   3. cache objects of 32 positions [k 64 | v 64] from position 0 on, (T + KR_K + 31) / 32 of them
// Output units of KR_K x 32 values: 4 with the outputs of the core's 2 heads, 2 with the new keys (core 0) or values (core 1).
//
// Causality and exactness: the rows' own keys and values are first put into their slots of the cache object. Row i then
// uses the positions 0 .. T + i, 16 at a time, and does nothing for a block without any of them. So row i does exactly the
// operations of a one-row pass at position T + i, in the same order, whatever KR_K is. What lies behind the last
// position (old or uninitialized slots) is masked before any exp and never multiplied.
//
// Derived from phoenix-npu-llm src/gen_kern.cc, commit 564aea5 (Apache-2.0 WITH LLVM-exception): rms_rope, scores16,
// softmax_fold, att_par, att_qkv, att_norm, att_blk, att_cur, d_out. Changed: k rows; the two heads of a row share one
// 32-lane exp and the loads of the values; the running maximum is found with vectors; the current token is a cache slot
// instead of a block of its own; no split caches, biases, gates or norms.
//
// The phase lives in the matrices' activation buffer x, which holds nothing between two matrices, and in st[]. This file
// includes the matrix kernels, so the object has the code of both, as the engine will.
//
// The number of cache objects comes from T: the host must build the stream for the same T.
#include "probe_krow.cc"

#define HD 64
#define NEG -1.0e30f
#define KA_ROW 384 // q|k|v values per row in the input object
// st[]: S_NIN and S_NOUT as in the matrix phases
#define S_NBLK 14 // loop count: cache objects
#define S_POS 15  // T
// byte offsets in x (x has 4096 KR_K bytes, at least 8192)
#define XB_Q 0                 // [row][2 heads][64] bf16, rotated, / 8
#define XB_KV (256 * KR_K)     // [row][k 64 | v 64] bf16, k rotated: a cache slot
#define XB_CS (512 * KR_K)     // [row][128] bf16
#define XB_ACC (768 * KR_K)    // [row][2 heads][64] f32
#define XB_ML (1280 * KR_K)    // [row][m of 2 heads | l of 2 heads] f32
#define XB_S (XB_ML + 128)     // f32 scores: 32 results, 64 of scratch
static_assert(XB_S + 384 <= NP * 8192 && 16 * KR_K <= 128, "the attention state does not fit in x");

static COLD void copy_bf(const bfloat16 *__restrict src, bfloat16 *__restrict d, int n) {
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < n; i += 32)
    aie::store_v(d + i, aie::load_v<32>(src + i));
}

// out[0..64) = rope(x); cs = cos_hi | cos_lo | sin_hi | sin_lo (gen_kern.cc rms_rope)
static COLD void rope(const bfloat16 *__restrict x, const bfloat16 *__restrict cs, bfloat16 *__restrict out) {
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < HD / 2; i += 16) {
    const Vb16 a = aie::load_v<16>(x + i), b = aie::load_v<16>(x + HD / 2 + i);
    const v32bfloat16 c = bf16_pair(aie::load_v<16>(cs + i), aie::load_v<16>(cs + HD / 2 + i));
    const v32bfloat16 s = bf16_pair(aie::load_v<16>(cs + HD + i), aie::load_v<16>(cs + 3 * HD / 2 + i));
    const v16accfloat lo = msc_elem_16_2(bf16_pair(b, b), s, mul_elem_16_2(bf16_pair(a, a), c));
    const v16accfloat hi = mac_elem_16_2(bf16_pair(a, a), s, mul_elem_16_2(bf16_pair(b, b), c));
    aie::store_v(out + i, Vb16(to_v16bfloat16(lo)));
    aie::store_v(out + HD / 2 + i, Vb16(to_v16bfloat16(hi)));
  }
}

// ---- gen_kern.cc fold2, scores16 ----
static inline __attribute__((always_inline)) AccF16 fold2(AccF16 x, AccF16 y, unsigned step) {
  const auto [ev, od] = aie::interleave_unzip(x.to_vector<float>(), y.to_vector<float>(), step);
  return aie::add(AccF16(ev), AccF16(od));
}

// out[0..16) = q . k of the 16 positions at blk; t: 4 vectors of scratch. A position's sum uses no other position
static NOINL void scores16(const bfloat16 *__restrict q, const bfloat16 *__restrict blk, float *__restrict t,
                           float *__restrict out) {
  const v32bfloat16 q0 = aie::load_v<32>(q), q1 = aie::load_v<32>(q + 32);
  auto dot = [&](const bfloat16 *__restrict kv) __attribute__((always_inline)) {
    return AccF16(mac_elem_16_2(q1, aie::load_v<32>(kv + 32), mul_elem_16_2(q0, aie::load_v<32>(kv))));
  };
  AIE_LOOP_NO_UNROLL
  for (int g = 0; g < 4; g++) {
    const bfloat16 *__restrict kv = blk + 8 * HD * g;
    const AccF16 x = fold2(dot(kv), dot(kv + 2 * HD), 8);
    const AccF16 y = fold2(dot(kv + 4 * HD), dot(kv + 6 * HD), 8);
    aie::store_v(t + 16 * g, fold2(x, y, 4).to_vector<float>());
  }
  const AccF16 x = fold2(AccF16(aie::load_v<16>(t)), AccF16(aie::load_v<16>(t + 16)), 2);
  const AccF16 y = fold2(AccF16(aie::load_v<16>(t + 32)), AccF16(aie::load_v<16>(t + 48)), 2);
  aie::store_v(out, fold2(x, y, 1).to_vector<float>());
}

static inline Vf32 two(float a, float b) {
  return aie::concat(aie::broadcast<float, 16>(a), aie::broadcast<float, 16>(b));
}

// 0x80000000 - x for negative x: float bits <-> integers in the same order (its own inverse)
static inline int32_t flip(int32_t x) { return x < 0 ? (int32_t)(0x80000000u - (uint32_t)x) : x; }

// v[0..64) *= f
static COLD void scale64(float *__restrict v, float f) {
  alignas(64) float c[32];
  aie::store_v(c, aie::broadcast<float, 32>(f));
  vmul32(v, c);
  vmul32(v + 32, c);
}

// a score of the first b positions is above its head's maximum: new m, and l and acc in its scale
static COLD void new_max(float *__restrict ml, float *__restrict acc, const float *__restrict s, aie::mask<32> inr) {
  const aie::vector<int32_t, 32> bits = aie::load_v<32>(s).cast_to<int32_t>();
  const aie::vector<int32_t, 32> low = aie::broadcast<int32_t, 32>((int32_t)0x80000000);
  aie::vector<int32_t, 32> key = aie::select(bits, aie::sub(low, bits), aie::gt(aie::zeros<int32_t, 32>(), bits));
  key = aie::select(low, key, inr);
  float m[2];
  alignas(64) float c[32], l[32];
  AIE_LOOP_NO_UNROLL
  for (int e = 0; e < 2; e++) {
    const int32_t k0 = flip(__builtin_bit_cast(int32_t, ml[e]));
    const int32_t k = aie::reduce_max(e ? key.template extract<16>(1) : key.template extract<16>(0));
    m[e] = __builtin_bit_cast(float, flip(k > k0 ? k : k0));
  }
  aie::store_v(c, aie::sub(two(ml[0], ml[1]), two(m[0], m[1])));
  vexp32(c);
  aie::store_v(l, two(ml[2], ml[3]));
  vmul32(l, c);
  AIE_LOOP_NO_UNROLL
  for (int e = 0; e < 2; e++) {
    ml[e] = m[e];
    ml[2 + e] = l[16 * e];
    scale64(acc + HD * e, c[16 * e]);
  }
}

// positions 0 .. b - 1 of the 16 at blk into (m, l, acc) of a row's two heads; s: their scores (gen_kern.cc softmax_fold)
static NOINL void fold(float *__restrict ml, float *__restrict acc, float *__restrict s, int b, const bfloat16 *__restrict blk) {
  const uint32_t in = (1u << b) - 1u;
  const aie::mask<32> inr = aie::mask<32>::from_uint32(in | in << 16);
  const Vf32 sv = aie::load_v<32>(s);
  Vf32 x = aie::sub(sv, two(ml[0], ml[1]));
  if ((aie::gt(x.cast_to<int32_t>(), aie::zeros<int32_t, 32>()) & inr).to_uint32()) {
    new_max(ml, acc, s, inr);
    x = aie::sub(sv, two(ml[0], ml[1]));
  }
  aie::store_v(s, aie::select(aie::broadcast<float, 32>(-100.0f), x, inr)); // outside: exp gives 0
  vexp32(s);
  const Vb16 p0 = to_bf(AccF16(acc_of(aie::load_v<16>(s)))), p1 = to_bf(AccF16(acc_of(aie::load_v<16>(s + 16))));
  ml[2] += aie::reduce_add(vec_of(ups_to_v16accfloat(p0)));
  ml[3] += aie::reduce_add(vec_of(ups_to_v16accfloat(p1)));
  bfloat16 *pp = (bfloat16 *)(s + 32); // not over s: the compiler may assume that restrict pointers do not overlap
  aie::store_v(pp, p0);
  aie::store_v(pp + 16, p1);
  // two positions per multiply-accumulate; with an odd b the last one is taken twice (its partner's weight is 0), so
  // that nothing at or after b is read
  v16accfloat a0 = acc_of(aie::load_v<16>(acc)), a1 = acc_of(aie::load_v<16>(acc + 16));
  v16accfloat a2 = acc_of(aie::load_v<16>(acc + 32)), a3 = acc_of(aie::load_v<16>(acc + 48));
  v16accfloat c0 = acc_of(aie::load_v<16>(acc + 64)), c1 = acc_of(aie::load_v<16>(acc + 80));
  v16accfloat c2 = acc_of(aie::load_v<16>(acc + 96)), c3 = acc_of(aie::load_v<16>(acc + 112));
  const bfloat16 *__restrict vx = blk + HD;
  const bfloat16 *pq = pp;
  int n = b >> 1, dy = 2 * HD;
  AIE_LOOP_NO_UNROLL
  for (int pass = 0; pass < 2; pass++) {
    AIE_LOOP_NO_UNROLL
    for (int j = 0; j < n; j++) {
      const bfloat16 *__restrict vy = vx + dy;
      const v32bfloat16 w0 = bf16_pair(aie::broadcast<bfloat16, 16>(pq[0]), aie::broadcast<bfloat16, 16>(pq[1]));
      const v32bfloat16 w1 = bf16_pair(aie::broadcast<bfloat16, 16>(pq[16]), aie::broadcast<bfloat16, 16>(pq[17]));
      const v32bfloat16 v0 = bf16_pair(aie::load_v<16>(vx), aie::load_v<16>(vy));
      const v32bfloat16 v1 = bf16_pair(aie::load_v<16>(vx + 16), aie::load_v<16>(vy + 16));
      const v32bfloat16 v2 = bf16_pair(aie::load_v<16>(vx + 32), aie::load_v<16>(vy + 32));
      const v32bfloat16 v3 = bf16_pair(aie::load_v<16>(vx + 48), aie::load_v<16>(vy + 48));
      a0 = mac_elem_16_2(v0, w0, a0);
      a1 = mac_elem_16_2(v1, w0, a1);
      a2 = mac_elem_16_2(v2, w0, a2);
      a3 = mac_elem_16_2(v3, w0, a3);
      c0 = mac_elem_16_2(v0, w1, c0);
      c1 = mac_elem_16_2(v1, w1, c1);
      c2 = mac_elem_16_2(v2, w1, c2);
      c3 = mac_elem_16_2(v3, w1, c3);
      vx += 4 * HD;
      pq += 2;
    }
    n = b & 1;
    dy = 0;
  }
  aie::store_v(acc, vec_of(a0));
  aie::store_v(acc + 16, vec_of(a1));
  aie::store_v(acc + 32, vec_of(a2));
  aie::store_v(acc + 48, vec_of(a3));
  aie::store_v(acc + 64, vec_of(c0));
  aie::store_v(acc + 80, vec_of(c1));
  aie::store_v(acc + 96, vec_of(c2));
  aie::store_v(acc + 112, vec_of(c3));
}

extern "C" {

void ka_phase(int32_t *st) {
  st[S_NIN] = 2;
  st[S_NOUT] = 6;
  st[S_IDX] = 0;
  st[S_PAN] = 0;
  st[S_EMIT] = 0;
  st[S_NBLK] = 0; // set by the first object
}

// the parameters, then q|k|v of all rows
COLD void ka_in(const bfloat16 *__restrict e, int8_t *__restrict x, int32_t *st, int32_t hh) {
  rnd();
  bfloat16 *__restrict cs = (bfloat16 *)(x + XB_CS);
  if (st[S_IDX]++ == 0) {
    const int t = *(const int32_t *)e;
    st[S_POS] = t;
    st[S_NBLK] = (t + KR_K + 31) >> 5;
    copy_bf(e + 64, cs, 2 * HD * KR_K);
    return;
  }
  bfloat16 *__restrict q = (bfloat16 *)(x + XB_Q), *__restrict kv = (bfloat16 *)(x + XB_KV);
  float *__restrict acc = (float *)(x + XB_ACC), *__restrict ml = (float *)(x + XB_ML);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < KR_K; i++) {
    AIE_LOOP_NO_UNROLL
    for (int h = 0; h < 2; h++) {
      rope(e + HD * (2 * hh + h), cs, q);
      AIE_LOOP_NO_UNROLL
      for (int j = 0; j < HD; j += 16) { // / sqrt(64), exact
        aie::store_v(q, to_bf(aie::mul(aie::load_v<16>(q), aie::broadcast<bfloat16, 16>(0.125f))));
        q += 16;
      }
      ml[h] = NEG;
      ml[2 + h] = 0.0f;
    }
    rope(e + 4 * HD, cs, kv);
    copy_bf(e + 5 * HD, kv + HD, HD);
    AIE_LOOP_NO_UNROLL
    for (int j = 0; j < 2 * HD; j += 32)
      aie::store_v(acc + j, aie::zeros<float, 32>());
    e += KA_ROW;
    cs += 2 * HD;
    kv += 2 * HD;
    acc += 2 * HD;
    ml += 4;
  }
}

// one cache object, changed in place: the rows' own keys and values go into their slots
void ka_blk(bfloat16 *e, int8_t *x, int32_t *st) {
  rnd();
  const int p0 = 32 * st[S_PAN], t = st[S_POS];
  st[S_PAN]++;
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < KR_K; i++) {
    const int d = t + i - p0;
    if (d >= 0 && d < 32)
      copy_bf((const bfloat16 *)(x + XB_KV) + 2 * HD * i, e + 2 * HD * d, 2 * HD);
  }
  float *s = (float *)(x + XB_S);
  AIE_LOOP_NO_UNROLL
  for (int sb = 0; sb < 2; sb++) {
    const bfloat16 *blk = e + 32 * HD * sb;
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < KR_K; i++) {
      int b = t + i + 1 - p0 - 16 * sb;
      if (b <= 0)
        continue;
      if (b > 16)
        b = 16;
      const bfloat16 *q = (const bfloat16 *)(x + XB_Q) + 2 * HD * i;
      scores16(q, blk, s + 32, s);
      scores16(q + HD, blk, s + 32, s + 16);
      fold((float *)(x + XB_ML) + 4 * i, (float *)(x + XB_ACC) + 2 * HD * i, s, b, blk);
    }
  }
}

// acc / l. l is at least 1 (the maximum's own weight), at most the number of positions
COLD void ka_end(int8_t *x) {
  rnd();
  float *f = (float *)(x + XB_S);
  const float *ml = (const float *)(x + XB_ML);
  aie::store_v(f, aie::broadcast<float, 32>(1.0f));
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < KR_K; i++) {
    f[2 * i] = ml[4 * i + 2];
    f[2 * i + 1] = ml[4 * i + 3];
  }
  vrecip32(f);
  float *acc = (float *)(x + XB_ACC);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 2 * KR_K; i++)
    scale64(acc + HD * i, f[i]);
}

// output unit u: 32 values of every row
COLD void ka_out(const int8_t *__restrict x, bfloat16 *__restrict out, int32_t *st, int32_t hh) {
  rnd();
  const int u = st[S_EMIT];
  st[S_EMIT] = u + 1;
  const float *__restrict acc = (const float *)(x + XB_ACC) + 32 * u;
  const bfloat16 *__restrict kv = (const bfloat16 *)(x + XB_KV) + HD * hh + 32 * (u - 4);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < KR_K; i++) {
    if (u < 4) {
      aie::store_v(out, to_bf(AccF16(acc_of(aie::load_v<16>(acc)))));
      aie::store_v(out + 16, to_bf(AccF16(acc_of(aie::load_v<16>(acc + 16)))));
      acc += 2 * HD;
    } else {
      aie::store_v(out, aie::load_v<32>(kv));
      kv += 2 * HD;
    }
    out += 32;
  }
}

} // extern "C"
