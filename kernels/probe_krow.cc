// Task 4: one matrix pass for KR_K token rows (1, 2, 4 or 8) on 16 AIE2 cores, int4 weights, int16 activations.
//
// Weight objects are byte for byte those of phoenix-npu-llm (gen_engine.q4_into): 64 rows x 256 k, two 128-k groups,
// each [rows 0-31 int4 | 32 bf16 scales | rows 32-63 | scales]; core hh of a lane takes rows 32 hh .. 32 hh + 31.
// One object is read once and used for all rows. Rows are handled in pairs, and every pair runs the same operations in
// the same order, so a row's result does not depend on KR_K (KR_K = 1 is a pair whose second row is zero).
//
// MAC: aie::mmul<4, 16, 8, int8, int4>. An activation q (int16) is split as q = 256 h + l; the four A rows are
// [h0 h1 l0 l1] of a pair. The idea of the split is from deb0ro/xdna1-llm poc/kernels/q15w4_gemv.cc (Apache-2.0 WITH
// LLVM-exception); the code here is ours. The quantizer, vexp, vmul, vrecip and silu_mul are copied from
// phoenix-npu-llm src/gen_kern.cc, commit 564aea5 (Apache-2.0 WITH LLVM-exception; vexp is adapted there from
// mlir-aie aie_kernels/common/exp_f32.h, Copyright (C) 2026 Advanced Micro Devices, Inc., same license). Changed: the
// quantizer clamps q to 32639 (so that h fits in int8) and writes the split tiles; SiLU works on 32 lanes.
//
// No control flow depends on data: all loop counts come from the phase number (kr_phase).
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/bf16_limbs.h"
#include "common/f32_split.h"

#if !defined(KR_K) || !defined(KR_LAYERS) || !defined(KR_LM)
#error "compile with KR_K, KR_LAYERS and KR_LM (probe_krow.py)"
#endif
#define NP ((KR_K + 1) / 2) // pairs of rows
#define NG 16               // 128-value groups of the 2048 input values of a phase
#define PART (4 * NP * 16)  // f32 row sums of one panel: [block of 8 rows][pair][row 0 x 8 | row 1 x 8]
#define NOINL __attribute__((noinline))
#define COLD __attribute__((noinline, minsize)) // as in the engine: 16 KB of program memory

typedef aie::vector<bfloat16, 16> Vb16;
typedef aie::accum<accfloat, 16> AccF16;
typedef aie::vector<float, 16> Vf16;

// st[]: the core program reads the first four as loop counts
#define S_NIN 0   // input objects
#define S_UNITS 1 // output units
#define S_PPU 2   // panels per unit
#define S_NOUT 3  // objects sent per unit
#define S_EPI 4   // 0 bf16, 1 SiLU gate x up, 2 f32 (LM head)
#define S_SLICE 5 // K slice of the down projection
#define S_IDX 6
#define S_G 7
#define S_J 8
#define S_PAN 9
#define S_EMIT 10
#define S_PH 11
#define S_LAY 12
#define S_KEEP 13 // 1: row sums stay per panel for the next slice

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

extern "C" {

// the next phase: q|k|v, o, gate|up, down in 4 K slices, per layer; then the LM head (KR_LM)
void kr_phase(int32_t *st) {
  const int p = st[S_PH], lm = KR_LM && st[S_LAY] == KR_LAYERS;
  st[S_NIN] = NP;
  st[S_PPU] = 1;
  st[S_NOUT] = 1;
  st[S_EPI] = 0;
  st[S_SLICE] = 0;
  st[S_KEEP] = 0;
  st[S_IDX] = 0;
  st[S_G] = 0;
  st[S_J] = 0;
  st[S_PAN] = 0;
  st[S_EMIT] = 0;
  if (lm) {
    st[S_UNITS] = 250;
    st[S_NOUT] = 2;
    st[S_EPI] = 2;
    st[S_LAY] = 0;
    return;
  }
  if (p == 0) {
    st[S_UNITS] = 6;
  } else if (p == 1) {
    st[S_UNITS] = 4;
  } else if (p == 2) {
    st[S_UNITS] = 16;
    st[S_PPU] = 2;
    st[S_EPI] = 1;
  } else {
    st[S_UNITS] = 4;
    st[S_SLICE] = p - 3;
    st[S_KEEP] = 1;
    st[S_NOUT] = p == 6;
  }
  st[S_PH] = p == 6 ? 0 : p + 1;
  if (p == 6)
    st[S_LAY] = !KR_LM && st[S_LAY] + 1 == KR_LAYERS ? 0 : st[S_LAY] + 1;
}

// one input object: a pair of rows, 2048 bf16 each -> x[k / 16][pair][h0 h1 l0 l1], sc[group][pair][2]
void kr_in(const bfloat16 *__restrict e, int8_t *__restrict x, bfloat16 *__restrict sc, int32_t *st) {
  rnd();
  const int p = st[S_IDX];
  st[S_IDX] = p + 1;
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

void kr_zero(float *__restrict part, int32_t *st) {
  st[S_G] = 0;
  if (st[S_SLICE])
    return; // a later K slice goes on adding to its panel's sums
  float *__restrict o = part + (st[S_KEEP] ? PART * st[S_PAN] : 0);
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 4 * NP; i++) {
    aie::store_v(o, aie::zeros<float, 16>());
    o += 16;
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

// one weight object, rows 32 hh .. 32 hh + 31
void kr_tile(const bfloat16 *__restrict e, const int8_t *__restrict x, const bfloat16 *__restrict sc,
             float *__restrict part, int32_t *__restrict c, int32_t *st, int32_t hh) {
  rnd();
  const int8_t *__restrict w = (const int8_t *)e + 2112 * hh;
  float *__restrict o = part + (st[S_KEEP] ? PART * st[S_PAN] : 0);
  alignas(64) bfloat16 s[4 * NP * 16];
  const int g0 = st[S_G];
  st[S_G] = g0 + 2;
  AIE_LOOP_NO_UNROLL
  for (int g = g0; g < g0 + 2; g++) {
    dots(w, x + 8 * 64 * NP * g, c);
    // scales: a block's 8 rows twice (rows 0 and 1 of a pair)
    const aie::vector<bfloat16, 32> ws = aie::load_v<32>((const bfloat16 *)(w + 2048));
    const auto [w01, w23] = aie::interleave_zip(ws, ws, 8);
    const bfloat16 *__restrict xs = sc + 2 * NP * g;
    bfloat16 *__restrict sp = s;
    AIE_LOOP_NO_UNROLL
    for (int p = 0; p < NP; p++) {
      const Vb16 v = aie::concat(aie::broadcast<bfloat16, 8>(xs[0]), aie::broadcast<bfloat16, 8>(xs[1]));
      xs += 2;
      aie::store_v(sp, to_bf(aie::mul(v, w01.template extract<16>(0))));
      aie::store_v(sp + 16 * NP, to_bf(aie::mul(v, w01.template extract<16>(1))));
      aie::store_v(sp + 32 * NP, to_bf(aie::mul(v, w23.template extract<16>(0))));
      aie::store_v(sp + 48 * NP, to_bf(aie::mul(v, w23.template extract<16>(1))));
      sp += 16;
    }
    scale_add(c, s, o);
    w += 4224;
  }
}

// end of a panel: this core's 32 row sums of every token row -> stage[token row][32]
void kr_fin(const float *__restrict part, bfloat16 *__restrict stage, int32_t *st) {
  rnd();
  const int pan = st[S_PAN], j = st[S_J], epi = st[S_EPI];
  st[S_PAN] = pan + 1;
  st[S_J] = j + 1 == st[S_PPU] ? 0 : j + 1;
  if (!st[S_NOUT])
    return;
  const float *__restrict v = part + (st[S_KEEP] ? PART * pan : 0);
  AIE_LOOP_NO_UNROLL
  for (int r = 0; r < KR_K; r += 2) {
    // rows 0-15 and 16-31 of both token rows of the pair: [row r x 16 | row r + 1 x 16]
    const auto lo = aie::interleave_zip(aie::load_v<16>(v).cast_to<int32_t>(), aie::load_v<16>(v + 16 * NP).cast_to<int32_t>(), 8);
    const auto hi = aie::interleave_zip(aie::load_v<16>(v + 32 * NP).cast_to<int32_t>(), aie::load_v<16>(v + 48 * NP).cast_to<int32_t>(), 8);
    v += 16;
    if (epi == 2) {
      float *__restrict o = (float *)stage + 32 * r;
      aie::store_v(o, lo.first.cast_to<float>());
      aie::store_v(o + 16, hi.first.cast_to<float>());
#if KR_K > 1
      aie::store_v(o + 32, lo.second.cast_to<float>());
      aie::store_v(o + 48, hi.second.cast_to<float>());
#endif
      continue;
    }
    alignas(64) bfloat16 a[32], e[32];
    aie::store_v(a, to_bf(AccF16(acc_of(lo.first.cast_to<float>()))));
    aie::store_v(a + 16, to_bf(AccF16(acc_of(lo.second.cast_to<float>()))));
    aie::store_v(e, to_bf(AccF16(acc_of(hi.first.cast_to<float>()))));
    aie::store_v(e + 16, to_bf(AccF16(acc_of(hi.second.cast_to<float>()))));
    bfloat16 *__restrict o = stage + 32 * r;
    if (epi == 1) { // rows 0-15 gate, 16-31 up
      silu_mul(a, e, o + 16 * j);
    } else {
      aie::store_v(o, aie::load_v<16>(a));
      aie::store_v(o + 16, aie::load_v<16>(e));
      aie::store_v(o + 32, aie::load_v<16>(a + 16));
      aie::store_v(o + 48, aie::load_v<16>(e + 16));
    }
  }
}

// one output object: KR_K x 32 bf16 (or half of the KR_K x 32 f32 of the LM head)
void kr_out(const bfloat16 *__restrict stage, bfloat16 *__restrict out, int32_t *st) {
  const int u = st[S_EMIT];
  st[S_EMIT] = u + 1 == st[S_NOUT] ? 0 : u + 1;
  const bfloat16 *__restrict i = stage + 32 * KR_K * u;
  AIE_LOOP_NO_UNROLL
  for (int r = 0; r < KR_K; r++) {
    aie::store_v(out, aie::load_v<32>(i));
    out += 32;
    i += 32;
  }
}

} // extern "C"
