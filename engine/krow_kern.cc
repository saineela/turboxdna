// The core program of the k-row decode engine (krow_design.py): KR_K token rows (1, 2, 4 or 8) of Llama 3.2 1B in one pass over the
// weights, on 16 AIE2 cores. Row i is the token at position T + i; all rows share one KV cache. Every operation on a row is the same
// whatever KR_K is and wherever the row stands, so a row's bits do not depend on KR_K (tests/test_verify_k.py).
//
// Put together from our measured probes: kernels/probe_krow.cc (int4 matrices), probe_att.cc (attention for k rows, KV cache read
// once) and probe_lm2.cc (2-bit LM head); their headers describe the formats. Those are partly derived from phoenix-npu-llm
// src/gen_kern.cc, commit 564aea5, and vexp32 from mlir-aie aie_kernels/common/exp_f32.h, Copyright (C) 2026 Advanced Micro Devices,
// Inc. (all Apache-2.0 WITH LLVM-exception); the split of an int16 activation into two int8 is from deb0ro/xdna1-llm
// poc/kernels/q15w4_gemv.cc (same license).
//
// New here, the residual stream and RMSNorm without a pass over the whole vector in every core:
//   - A core keeps the residual x (f32) of the 128 channels it computes: the o and the down projection give a core the same rows.
//   - At their end it adds the row sums to x, and sends bf16(w * bf16(x)) with w the next norm's weights, and after the last panel
//     its share of mean(x^2) of every row.
//   - The next matrix reads those as its input rows; its header object brings the 16 shares. Row sums are multiplied by
//     1 / rms = 1 / sqrt(shares + eps) in f32 at the end of a panel, which is the same as normalizing the input.
// The host does the same for the embeddings (krow_engine.py) and gets the final hidden state from the last down projection's output.
//
// No control flow depends on data except the number of cache objects, which comes from the position in the parameter object.
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/bf16_limbs.h"
#include "common/f32_split.h"

#if !defined(KR_K) || !defined(KR_LAYERS) || !defined(KR_PANELS) || !defined(KR_EPS)
#error "compile with KR_K, KR_LAYERS, KR_PANELS and KR_EPS (krow_design.py)"
#endif
#define NP ((KR_K + 1) / 2) // pairs of rows
#define NG 16               // 128-value groups of the 2048 input values of a phase
#define PART (4 * NP * 16)  // f32 row sums of one panel: [block of 8 rows][pair][row 0 x 8 | row 1 x 8]
#define NOINL __attribute__((noinline))
#define COLD __attribute__((noinline, minsize)) // 16 KB of program memory
#define COLDX __attribute__((minsize))

typedef aie::vector<bfloat16, 16> Vb16;
typedef aie::accum<accfloat, 16> AccF16;
typedef aie::vector<float, 16> Vf16;

// st[]: the core program reads the first five as loop counts; kv_phase copies the first TW from PHASES
#define S_NIN 0    // input objects
#define S_UNITS 1  // output units
#define S_PPU 2    // panels per unit
#define S_TILES 3  // weight objects of the next panel; attention: cache objects, set by its first input object
#define S_NOUT 4   // objects sent per unit
#define S_EPI 5    // E_*
#define S_NRM 6    // 1: the input is normalized: a header object comes first, row sums are multiplied by 1 / rms
#define S_KEEP 7   // 1: row sums stay per panel for the next K slice (down projection)
#define S_LATER 8  // 1: not the first K slice
#define TW 9
#define S_NEMB 9   // objects with the embeddings (layer 0)
#define S_HEAD 10  // 1: the next weight object is a head object with scales (LM head)
#define S_IDX 11
#define S_G 12
#define S_J 13
#define S_PAN 14
#define S_EMIT 15
#define S_PH 16
#define S_LAY 17
#define S_POS 18   // T
#define S_R 32     // 16 f32: 1 / rms of every row

enum { E_BF, E_SILU, E_LM, E_RES, E_ATT };

static const uint8_t PHASES[9][TW] = {
    // NIN, UNITS, PPU, TILES, NOUT, EPI, NRM, KEEP, LATER
    {1 + NP, 6, 1, 8, 1, E_BF, 1, 0, 0},         // q|k|v
    {2, 1, 1, 0, 6, E_ATT, 0, 0, 0},             // attention
    {NP, 4, 1, 8, 1, E_RES, 0, 0, 0},            // o (one more object after the last panel)
    {1 + NP, 16, 2, 8, 1, E_SILU, 1, 0, 0},      // gate|up
    {NP, 4, 1, 8, 0, E_RES, 0, 1, 0},            // down, 4 K slices
    {NP, 4, 1, 8, 0, E_RES, 0, 1, 1},
    {NP, 4, 1, 8, 0, E_RES, 0, 1, 1},
    {NP, 4, 1, 8, 1, E_RES, 0, 1, 1},            // (as o)
    {1 + NP, KR_PANELS, 1, 5, 2, E_LM, 1, 0, 0}, // LM head
};
#define PH_LM 8

static inline void rnd() { aie::set_rounding(aie::rounding_mode::conv_even); }
static inline Vb16 to_bf(AccF16 a) { return a.to_vector<bfloat16>(); }
static inline v16accfloat acc_of(Vf16 v) {
  AccF16 a;
  a.from_vector(v);
  return a;
}
static inline Vf16 vec_of(v16accfloat a) { return Vf16(v16float(a)); }

// ---- from gen_kern.cc: SiLU, here on 32 lanes (both rows of a pair): the limb chains wait on latency, so the second
// row is almost free ----
typedef aie::accum<accfloat, 32> AccF32;
typedef aie::vector<float, 32> Vf32;

static COLD void vmul32(float *a, const float *b) {
  aie::store_v(a, mul_limbs(bf16_limbs(AccF32(aie::load_v<32>(a))), bf16_limbs(AccF32(aie::load_v<32>(b))))
                      .to_vector<float>());
}

static COLD void vexp32(float *__restrict v) {
  auto acc = [](float c) { return AccF32(aie::broadcast<float, 32>(c)); };
  AccF32 x;
  x.from_vector(aie::load_v<32>(v));
  const Vf32 xv = x.to_vector<float>();
  const auto xi = xv.cast_to<int32_t>();
  const auto below = aie::gt(xi.cast_to<uint32_t>(), aie::broadcast<float, 32>(-87.33654f).cast_to<uint32_t>());
  const Vf32 magic = aie::broadcast<float, 32>(12582912.0f);
  const Vf32 t = mul_limbs(bf16_limbs(x), bf16_limbs(acc(1.44269504f))).to_vector<float>();
  const Vf32 tm = aie::add(t, magic);
  const aie::vector<bfloat16, 32> k = AccF32(aie::sub(tm, magic)).to_vector<bfloat16>();
  const AccF32 r = aie::sub(aie::sub(x, mul_limbs(bf16_limbs(acc(0.693145751953125f)), k)),
                            mul_limbs(bf16_limbs(acc(1.42860677e-6f)), k));
  const Limbs<32> rl = bf16_limbs(r);
  static const float EXP_C[6] = {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f};
  AccF32 p = acc(1.0f / 720);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 6; i++)
    p = aie::add(mul_limbs(bf16_limbs(p), rl), acc(EXP_C[i]));
  const auto k_int = aie::sub(tm.cast_to<int32_t>(), aie::broadcast<int32_t, 32>(0x4b400000));
  Vf32 e = aie::add(p.to_vector<float>().cast_to<int32_t>(), aie::mul(k_int, int32_t(1 << 23)).to_vector<int32_t>())
               .cast_to<float>();
  aie::store_v(v, aie::select(e, aie::zeros<float, 32>(), below));
}

static COLD void vrecip32(float *__restrict v) {
  const Vf32 x = aie::load_v<32>(v);
  alignas(64) float y[32], t[32];
  aie::store_v(y, aie::sub(aie::broadcast<int32_t, 32>(0x7EF311C3), x.cast_to<int32_t>()).cast_to<float>());
  const AccF32 two(aie::broadcast<float, 32>(2.0f));
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 3; i++) {
    aie::store_v(t, x);
    vmul32(t, y);
    aie::store_v(t, aie::sub(two, AccF32(aie::load_v<32>(t))).to_vector<float>());
    vmul32(y, t);
  }
  aie::store_v(v, aie::load_v<32>(y));
}

// out[r][0..16) = bf16(bf16(silu(a[r])) * b[r]) for the rows r = 0, 1 of a pair, 32 values apart in out
static COLD void silu_mul(const bfloat16 *__restrict a, const bfloat16 *__restrict b, bfloat16 *__restrict out) {
  alignas(64) float e[32];
  const Vf32 na = aie::mul(aie::load_v<32>(a), aie::broadcast<bfloat16, 32>(-1.0f)).to_vector<float>();
  const Vf32 cap = aie::broadcast<float, 32>(80.0f);
  aie::store_v(e, aie::select(na, cap, aie::gt(na.cast_to<int32_t>(), cap.cast_to<int32_t>())));
  vexp32(e);
  aie::store_v(e, aie::add(aie::load_v<32>(e), aie::broadcast<float, 32>(1.0f)));
  vrecip32(e);
  AIE_LOOP_NO_UNROLL
  for (int r = 0; r < 2; r++) { // KR_K = 1: row 1 lands behind row 0 in stage and is not sent
    const Vb16 av = aie::load_v<16>(a + 16 * r);
    const v32bfloat16 sg = limbs(acc_of(aie::load_v<16>(e + 16 * r)));
    const Vb16 s = Vb16(to_v16bfloat16(mul_elem_16_2(bf16_pair(av, av), sg)));
    aie::store_v(out + 32 * r, to_bf(aie::mul(s, aie::load_v<16>(b + 16 * r))));
  }
}

// ---- activations: bf16 -> [h0 h1 l0 l1] tiles of 16 values ----
static inline aie::vector<int32_t, 16> abs_bits(v16bfloat16 x) {
  return aie::bit_and(int32_t(0x7FFFFFFF), vec_of(ups_to_v16accfloat(x)).cast_to<int32_t>());
}

// round_even(x k) in the low 16 bits (gen_kern.cc quant16)
static inline aie::vector<int32_t, 16> quant16(v16bfloat16 x, v32bfloat16 kz) {
  return aie::add(vec_of(mul_elem_16_2(bf16_pair(x, bf16_lanes(0)), kz)), aie::broadcast<float, 16>(12582912.0f))
      .cast_to<int32_t>();
}

// the power-of-two scale of 128 values (gen_kern.cc quant_groups): returns the bits of k = 1 / scale, sets the
// scale's; both are exact bf16 values
static NOINL int32_t group_scale(const bfloat16 *__restrict p, uint16_t *__restrict sc) {
  aie::vector<int32_t, 16> m = abs_bits(aie::load_v<16>(p));
  AIE_LOOP_NO_UNROLL
  for (int j = 1; j < 8; j++) {
    p += 16;
    const aie::vector<int32_t, 16> b = abs_bits(aie::load_v<16>(p));
    m = aie::select(m, b, aie::gt(b, m));
  }
  const int32_t mb = aie::reduce_max(m) >> 16, e = mb >> 7;
  if (mb < 0x1000) {
    *sc = 0;
    return 0;
  }
  *sc = e == 255 ? 0x7FC0 : (e - 14) << 7;
  return (268 - e) << 7;
}

static inline aie::vector<int16, 32> quant32(const bfloat16 *__restrict p, v32bfloat16 kz) {
  const aie::vector<int32_t, 16> a = quant16(aie::load_v<16>(p), kz), b = quant16(aie::load_v<16>(p + 16), kz);
  const aie::vector<int16, 32> q = aie::interleave_unzip(a.cast_to<int16>(), b.cast_to<int16>(), 1).first;
  const aie::vector<int16, 32> top = aie::broadcast<int16, 32>(32639);
  return aie::select(q, top, aie::gt(q, top)); // 32640 would need h = 128
}

// ---- residual stream and norms ----

// the header object: [norm weights that follow this phase's residual add, 2048 bf16][16 cores][16 rows] f32 shares of mean(x^2)
static COLD void header(const bfloat16 *__restrict e, bfloat16 *__restrict wn, int32_t *__restrict st, int c0) {
  const bfloat16 *__restrict w = e + c0;
  AIE_LOOP_NO_UNROLL
  for (int p = 0; p < 4; p++) {
    aie::store_v(wn, aie::load_v<32>(w));
    wn += 32;
    w += 64;
  }
  const float *__restrict s = (const float *)(e + 2048);
  Vf16 m = aie::broadcast<float, 16>(KR_EPS);
  AIE_LOOP_NO_UNROLL
  for (int c = 0; c < 16; c++) {
    m = aie::add(m, aie::load_v<16>(s));
    s += 16;
  }
  // y = 1 / sqrt(m): three Newton steps y (3/2 - m/2 y^2) from the bit trick. Rows that do not exist hold anything
  alignas(64) float h[32], y[32], t[32];
  const Vf16 half = aie::sub(m.cast_to<int32_t>(), aie::broadcast<int32_t, 16>(1 << 23)).cast_to<float>();
  aie::store_v(h, half);
  aie::store_v(h + 16, half);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 16; i++)
    ((int32_t *)y)[i] = 0x5f3759df - 0x400000 - (((const int32_t *)h)[i] >> 1);
  aie::store_v(y + 16, aie::load_v<16>(y));
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 3; i++) {
    aie::store_v(t, aie::load_v<32>(y));
    vmul32(t, y);
    vmul32(t, h);
    aie::store_v(t, aie::sub(AccF32(aie::broadcast<float, 32>(1.5f)), AccF32(aie::load_v<32>(t))).to_vector<float>());
    vmul32(y, t);
  }
  aie::store_v((float *)st + S_R, aie::load_v<16>(y));
}

// layer 0: the embeddings of a pair of rows are the residual stream
static COLD void embed(const bfloat16 *__restrict e, float *__restrict res, int pair, int c0) {
  e += c0;
  res += 256 * pair;
  AIE_LOOP_NO_UNROLL
  for (int r = 0; r < (KR_K > 1 ? 2 : 1); r++) {
    AIE_LOOP_NO_UNROLL
    for (int p = 0; p < 4; p++) {
      aie::store_v(res, vec_of(ups_to_v16accfloat(aie::load_v<16>(e))));
      aie::store_v(res + 16, vec_of(ups_to_v16accfloat(aie::load_v<16>(e + 16))));
      res += 32;
      e += 64;
    }
    e += 2048 - 256;
  }
}

// one object with this core's share of mean(x^2) of every row
static COLD void shares(const float *__restrict res, bfloat16 *__restrict out) {
  aie::store_v((float *)out, aie::zeros<float, 16>()); // what follows the first 16 values is not used
  AIE_LOOP_NO_UNROLL
  for (int r = 0; r < KR_K; r++) {
    v16accfloat a = broadcast_to_v16accfloat(0.0f);
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 8; i++) {
      const Vb16 x = to_bf(AccF16(acc_of(aie::load_v<16>(res))));
      res += 16;
      const Vb16 d = to_bf(aie::mul(x, aie::broadcast<bfloat16, 16>(1.0f / 2048))); // exact
      a = mac_elem_16_2(bf16_pair(x, bf16_lanes(0)), bf16_pair(d, bf16_lanes(0)), a);
    }
    ((float *)out)[r] = aie::reduce_add(vec_of(a));
  }
}

// ---- matrices ----

// one input object: a pair of rows, 2048 bf16 each -> x[k / 16][pair][h0 h1 l0 l1], sc[group][pair][2]
static NOINL void pair_in(const bfloat16 *__restrict e, int8_t *__restrict x, bfloat16 *__restrict sc, int p) {
  int8_t *__restrict o = x + 64 * p;
  uint16_t *__restrict s = (uint16_t *)sc + 2 * p;
  const aie::vector<int16, 32> half = aie::broadcast<int16, 32>(128);
  const v16bfloat16 zero = bf16_lanes(0);
  AIE_LOOP_NO_UNROLL
  for (int g = 0; g < NG; g++) {
    const v32bfloat16 k0 = bf16_pair(bf16_lanes(group_scale(e, s)), zero);
#if KR_K > 1
    const v32bfloat16 k1 = bf16_pair(bf16_lanes(group_scale(e + 2048, s + 1)), zero);
#else
    s[1] = 0;
#endif
    AIE_LOOP_NO_UNROLL
    for (int c = 0; c < 4; c++) {
      const aie::vector<int16, 32> q0 = quant32(e, k0);
#if KR_K > 1
      const aie::vector<int16, 32> q1 = quant32(e + 2048, k1);
#else
      const aie::vector<int16, 32> q1 = aie::zeros<int16, 32>();
#endif
      e += 32;
      // h = the high byte of q + 128, l = the low byte of q
      const aie::vector<int8, 64> h = aie::interleave_unzip(aie::add(q0, half).cast_to<int8>(),
                                                            aie::add(q1, half).cast_to<int8>(), 1).second;
      const aie::vector<int8, 64> l = aie::interleave_unzip(q0.cast_to<int8>(), q1.cast_to<int8>(), 1).first;
      const auto [t0, t1] = aie::interleave_unzip(h, l, 16);
      aie::store_v(o, t0);
      aie::store_v(o + 64 * NP, t1);
      o += 128 * NP;
    }
    s += 2 * NP;
  }
}

typedef aie::mmul<4, 16, 8, int8, int4> MM;

// the integer dot products of one 128-k group: c[block][pair][h of rows 0, 1 | l of rows 0, 1][8 n]
static NOINL void dots(const int8_t *__restrict w, const int8_t *__restrict xg, int32_t *__restrict c) {
  AIE_LOOP_NO_UNROLL
  for (int nb = 0; nb < 4; nb++) {
    const int8_t *__restrict a = xg;
    const aie::accum<acc32, 32> z = aie::zeros<acc32, 32>();
    MM m0(z);
#if NP > 1
    MM m1(z);
#endif
#if NP > 2
    MM m2(z), m3(z);
#endif
    AIE_LOOP_NO_UNROLL
    AIE_LOOP_RANGE(8, 8)
    for (int kb = 0; kb < 8; kb++) {
      const aie::vector<int4, 128> b = aie::load_v<64>(w).cast_to<int4>();
      w += 64;
      m0.mac(aie::load_v<64>(a), b);
      a += 64;
#if NP > 1
      m1.mac(aie::load_v<64>(a), b);
      a += 64;
#endif
#if NP > 2
      m2.mac(aie::load_v<64>(a), b);
      a += 64;
      m3.mac(aie::load_v<64>(a), b);
      a += 64;
#endif
    }
    aie::store_v(c, m0.template to_vector<int32_t>());
    c += 32;
#if NP > 1
    aie::store_v(c, m1.template to_vector<int32_t>());
    c += 32;
#endif
#if NP > 2
    aie::store_v(c, m2.template to_vector<int32_t>());
    c += 32;
    aie::store_v(c, m3.template to_vector<int32_t>());
    c += 32;
#endif
  }
}

// part += (256 h + l) * s for the group's 4 NP pairs of 8-row blocks; s = activation scale x weight scale, exact in bf16
static NOINL void scale_add(const int32_t *__restrict c, const bfloat16 *__restrict s, float *__restrict o) {
  const aie::vector<int32_t, 16> mh = aie::broadcast<int32_t, 16>(0x4F400000), ml = aie::broadcast<int32_t, 16>(0x4B400000);
  const Vf16 fh = aie::broadcast<float, 16>(3221225472.0f), fl = aie::broadcast<float, 16>(12582912.0f);
  const float *__restrict i = o;
  AIE_LOOP_NO_UNROLL
  AIE_LOOP_RANGE(4, 16)
  for (int n = 0; n < 4 * NP; n++) {
    const Vf16 h = aie::add(aie::load_v<16>(c), mh).cast_to<float>(); // 1.5 * 2^31 + 256 h
    c += 16;
    const Vf16 l = aie::add(aie::load_v<16>(c), ml).cast_to<float>(); // 1.5 * 2^23 + l
    c += 16;
    const v32bfloat16 d = limbs(acc_of(aie::add(aie::sub(h, fh), aie::sub(l, fl))));
    const v16bfloat16 sv = aie::load_v<16>(s);
    s += 16;
    const AccF16 r(mac_elem_16_2(d, bf16_pair(sv, sv), acc_of(aie::load_v<16>(i))));
    i += 16;
    aie::store_v(o, r.to_vector<float>());
    o += 16;
  }
}

// dots() for 2-bit weights
static NOINL void dots2(const int8_t *__restrict w, const int8_t *__restrict xg, int32_t *__restrict c) {
  const aie::vector<int8, 64> top = aie::broadcast<int8, 64>((int8_t)0xCC);
  AIE_LOOP_NO_UNROLL
  for (int nb = 0; nb < 4; nb++) {
    const int8_t *__restrict a = xg;
    const aie::accum<acc32, 32> z = aie::zeros<acc32, 32>();
    MM m0(z);
#if NP > 1
    MM m1(z);
#endif
#if NP > 2
    MM m2(z), m3(z);
#endif
    AIE_LOOP_NO_UNROLL
    AIE_LOOP_RANGE(4, 4)
    for (int j = 0; j < 4; j++) {
      const aie::vector<int8, 64> v = aie::load_v<64>(w);
      w += 64;
      const aie::vector<int8, 64> v2 = aie::add(v, v);
      const aie::vector<int4, 128> b0 = aie::bit_and(v, top).cast_to<int4>();
      const aie::vector<int4, 128> b1 = aie::bit_and(aie::add(v2, v2), top).cast_to<int4>(); // v << 2
      // the activations in the order they lie in memory: block A for every pair of rows, then block B
      m0.mac(aie::load_v<64>(a), b0);
      a += 64;
#if NP > 1
      m1.mac(aie::load_v<64>(a), b0);
      a += 64;
#endif
#if NP > 2
      m2.mac(aie::load_v<64>(a), b0);
      a += 64;
      m3.mac(aie::load_v<64>(a), b0);
      a += 64;
#endif
      m0.mac(aie::load_v<64>(a), b1);
      a += 64;
#if NP > 1
      m1.mac(aie::load_v<64>(a), b1);
      a += 64;
#endif
#if NP > 2
      m2.mac(aie::load_v<64>(a), b1);
      a += 64;
      m3.mac(aie::load_v<64>(a), b1);
      a += 64;
#endif
    }
    aie::store_v(c, m0.template to_vector<int32_t>());
    c += 32;
#if NP > 1
    aie::store_v(c, m1.template to_vector<int32_t>());
    c += 32;
#endif
#if NP > 2
    aie::store_v(c, m2.template to_vector<int32_t>());
    c += 32;
    aie::store_v(c, m3.template to_vector<int32_t>());
    c += 32;
#endif
  }
}

// s = activation scale x weight scale of one group, for scale_add 
static NOINL void group_scales(const bfloat16 *__restrict w, const bfloat16 *__restrict xs, bfloat16 *__restrict s) {
  const aie::vector<bfloat16, 32> ws = aie::load_v<32>(w);
  const auto [w01, w23] = aie::interleave_zip(ws, ws, 8);
  AIE_LOOP_NO_UNROLL
  for (int p = 0; p < NP; p++) {
    const Vb16 v = aie::concat(aie::broadcast<bfloat16, 8>(xs[0]), aie::broadcast<bfloat16, 8>(xs[1]));
    xs += 2;
    aie::store_v(s, to_bf(aie::mul(v, w01.template extract<16>(0))));
    aie::store_v(s + 16 * NP, to_bf(aie::mul(v, w01.template extract<16>(1))));
    aie::store_v(s + 32 * NP, to_bf(aie::mul(v, w23.template extract<16>(0))));
    aie::store_v(s + 48 * NP, to_bf(aie::mul(v, w23.template extract<16>(1))));
    s += 16;
  }
}

// ---- attention: lives in the matrices' activation buffer x, which holds nothing between two matrices ----

#define HD 64
#define NEG -1.0e30f
#define KA_ROW 384 // q|k|v values per row in the input object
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

// the parameters, then q|k|v of all rows
static COLD void ka_in(const bfloat16 *__restrict e, int8_t *__restrict x, int32_t *st, int hh, int idx) {
  bfloat16 *__restrict cs = (bfloat16 *)(x + XB_CS);
  if (idx == 0) {
    const int t = *(const int32_t *)e;
    st[S_POS] = t;
    st[S_TILES] = (t + KR_K + 31) >> 5;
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
static COLD void ka_blk(bfloat16 *e, int8_t *x, int32_t *st) {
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
static COLD void ka_end(int8_t *x) {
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
static COLD void ka_out(const int8_t *__restrict x, bfloat16 *__restrict out, int u, int hh) {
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

// ---- the core program's calls ----

extern "C" {

// the next phase. Per layer: q|k|v, attention, o, gate|up, down in 4 K slices; then the LM head
COLDX void kv_phase(int32_t *st) {
  const int p = st[S_PH], lay = st[S_LAY];
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < TW; i++)
    st[i] = PHASES[p][i];
  AIE_LOOP_NO_UNROLL
  for (int i = TW; i < S_PH; i++)
    st[i] = 0;
  st[S_HEAD] = p == PH_LM;
  if (p == 0 && lay == 0) {
    st[S_NEMB] = NP;
    st[S_NIN] = 1 + 2 * NP;
  }
  st[S_PH] = p + 1;
  if (p == PH_LM - 1) {
    st[S_LAY] = lay + 1;
    if (lay + 1 < KR_LAYERS)
      st[S_PH] = 0;
  } else if (p == PH_LM) {
    st[S_LAY] = 0;
    st[S_PH] = 0;
  }
}

// one input object. Matrices: (header,) (embeddings,) pairs of rows; attention: parameters, q|k|v
COLDX void kv_in(const bfloat16 *e, int8_t *x, bfloat16 *sc, float *res, bfloat16 *wn, int32_t *st, int32_t core) {
  rnd();
  int i = st[S_IDX];
  st[S_IDX] = i + 1;
  if (st[S_EPI] == E_ATT) {
    ka_in(e, x, st, core & 1, i);
    return;
  }
  const int c0 = 256 * (core >> 1) + 32 * (core & 1); // the core's channels: c0 .. c0 + 31, and three more times 64 further on
  i -= st[S_NRM];
  if (i < 0) {
    header(e, wn, st, c0);
  } else if (i < st[S_NEMB]) {
    embed(e, res, i, c0);
  } else {
    pair_in(e, x, sc, i - st[S_NEMB]);
  }
}

// one cache object of the attention, or one weight object, rows 32 hh .. 32 hh + 31. ws: the scales kept from the LM head's head objects, in the residual's place
COLDX void kv_tile(bfloat16 *e, int8_t *x, const bfloat16 *__restrict sc, float *__restrict res, float *__restrict part,
                   int32_t *__restrict c, int32_t *st, int32_t core) {
  rnd();
  if (st[S_EPI] == E_ATT) {
    ka_blk(e, x, st);
    return;
  }
  const int hh = core & 1, lm = st[S_EPI] == E_LM;
  bfloat16 *__restrict ws = (bfloat16 *)res;
  if (st[S_HEAD]) { // [panel][object][group 2, 3][2 halves][32]
    st[S_HEAD] = 0;
    e += 32 * hh;
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 64; i++)
      aie::store_v(ws + 32 * i, aie::load_v<32>(e + 64 * i));
    return;
  }
  const int g0 = st[S_G];
  float *__restrict o = part + (st[S_KEEP] ? PART * st[S_PAN] : 0);
  if (!g0 && !st[S_LATER]) {
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 4 * NP; i++)
      aie::store_v(o + 16 * i, aie::zeros<float, 16>());
  }
  alignas(64) bfloat16 s[4 * NP * 16];
  const int n = lm ? 4 : 2;
  st[S_G] = g0 + n;
  const int8_t *w = (const int8_t *)e + (lm ? 1024 : 2112) * hh;
  const int8_t *xg = x + 8 * 64 * NP * g0;
  AIE_LOOP_NO_UNROLL
  for (int g = 0; g < n; g++) {
    const bfloat16 *wsc = (const bfloat16 *)(w + 2048);
    if (lm) {
      dots2(w, xg, c);
      // scales: of groups 0 and 1 behind the weights, 64 apart; of groups 2 and 3 from the head object, 32 apart
      wsc = g < 2 ? e + 4096 + 32 * hh + 64 * g : ws + 256 * (st[S_PAN] & 7) + 16 * g0 + 32 * (g - 2);
      w += 2048;
    } else {
      dots(w, xg, c);
      w += 4224;
    }
    group_scales(wsc, sc + 2 * NP * (g0 + g), s);
    scale_add(c, s, o);
    xg += 8 * 64 * NP;
  }
}

// end of a panel: this core's 32 row sums of every token row -> stage
COLDX void kv_fin(const float *__restrict part, bfloat16 *__restrict stage, float *__restrict res, const bfloat16 *__restrict wn,
                  int32_t *st) {
  rnd();
  const int pan = st[S_PAN], j = st[S_J], epi = st[S_EPI];
  st[S_G] = 0;
  st[S_PAN] = pan + 1;
  st[S_J] = j + 1 == st[S_PPU] ? 0 : j + 1;
  if (epi == E_LM) {
    st[S_HEAD] = !((pan + 1) & 7);
    st[S_TILES] = 4 + st[S_HEAD];
  }
  if (!st[S_NOUT] || epi == E_ATT)
    return;
  if (epi == E_RES && pan == 3)
    st[S_NOUT] = 2; // the shares of mean(x^2) follow
  const float *__restrict v = part + (st[S_KEEP] ? PART * pan : 0);
  AIE_LOOP_NO_UNROLL
  for (int r = 0; r < KR_K; r += 2) {
    alignas(64) float f[64], m[32]; // f: [rows 0-15, rows 16-31][token row r, r + 1][16]
    AIE_LOOP_NO_UNROLL
    for (int h = 0; h < 2; h++) {
      const auto z = aie::interleave_zip(aie::load_v<16>(v + 32 * NP * h).cast_to<int32_t>(),
                                         aie::load_v<16>(v + 32 * NP * h + 16 * NP).cast_to<int32_t>(), 8);
      aie::store_v(f + 32 * h, z.first.cast_to<float>());
      aie::store_v(f + 32 * h + 16, z.second.cast_to<float>());
    }
    v += 16;
    if (st[S_NRM]) {
      const float *rr = (const float *)st + S_R + r;
      aie::store_v(m, two(rr[0], rr[1]));
      vmul32(f, m);
      vmul32(f + 32, m);
    }
    alignas(64) bfloat16 b[64];
    AIE_LOOP_NO_UNROLL
    for (int i = 0; i < 4; i++) {
      const int row = r + (i & 1), h = i >> 1;
      Vf16 y = aie::load_v<16>(f + 16 * i);
      if (row >= KR_K) { // KR_K = 1
        aie::store_v(b + 16 * i, aie::zeros<bfloat16, 16>());
        continue;
      }
      if (epi == E_LM) {
        aie::store_v((float *)stage + 16 * (KR_K * h + row), y);
        continue;
      }
      if (epi == E_RES) {
        float *__restrict xr = res + 128 * row + 32 * pan + 16 * h;
        y = aie::add(aie::load_v<16>(xr), y);
        aie::store_v(xr, y);
      }
      Vb16 yb = to_bf(AccF16(acc_of(y)));
      if (epi == E_RES)
        yb = to_bf(aie::mul(yb, aie::load_v<16>(wn + 32 * pan + 16 * h)));
      if (epi == E_SILU)
        aie::store_v(b + 16 * i, yb);
      else
        aie::store_v(stage + 32 * row + 16 * h, yb);
    }
    if (epi == E_SILU) // rows 0-15 gate, 16-31 up
      silu_mul(b, b + 32, stage + 32 * r + 16 * j);
  }
}

// one output object, KR_K x 32 bf16
COLDX void kv_out(int8_t *x, const bfloat16 *stage, const float *res, bfloat16 *out, int32_t *st, int32_t core) {
  rnd();
  const int u = st[S_EMIT], epi = st[S_EPI];
  st[S_EMIT] = u + 1;
  if (epi == E_ATT) {
    if (!u)
      ka_end(x);
    ka_out(x, out, u, core & 1);
  } else if (epi == E_RES && u == 4) {
    shares(res, out);
  } else {
    copy_bf(stage + (epi == E_LM ? 32 * KR_K * (u & 1) : 0), out, 32 * KR_K);
  }
}

} // extern "C"
