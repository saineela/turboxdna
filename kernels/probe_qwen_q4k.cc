// Qwen3.5-4B: one Q4_K matrix pass for QK_K token rows (1, 2, 4 or 8) on 16 AIE2 cores, 2560 inputs, int16 activations.
//
// Computes engine/qwen35/pack.py's integers with the file's own weights (nothing is requantized) and scales them in f32:
//   y[row] = sum over the 10 blocks of 256 inputs:  s * (d * T - dmin * M),   T = sum_j sc[j] sum_i q x,   M = sum_j mn[j] sum_i x
// x = 256 h + l with h and l in int8. The codes are stored as q - 8. A sub-block's sum c = sum_i (q - 8) l can reach +32768, one more
// than int16 holds, and never goes below -32512: the accumulators start at -1, and that 1 comes back with the offset's correction,
//   sum_j sc[j] (sum_i (q - 8) x + 8 X[j]) = sum_j sc[j] (c[j] - 1) + sum_j sc[j] (8 X[j] + 1),   X[j] = sum_i x
// where 8 X + 1 also fits int16 (-32767 .. 32513).
//
// Weight object (4736 bytes, both cores of a lane; [core][block of 256 inputs]): 4 x 1024 bytes of codes | 4 x 64 scales, 64 minima |
// 4 x 8 d, 8 dmin (f16). Five objects are 8 output rows of each core. Input object: 4 token rows of 512 bf16, 592 apart.
// d and dmin must not be negative (probe_qwen_q4k.py refuses such matrices).
//
// quant16, group_scale and quant32 are those of probe_krow.cc, there from phoenix-npu-llm src/gen_kern.cc, commit 564aea5 (Apache-2.0
// WITH LLVM-exception); changed: one scale per 256 values. No control flow depends on data: loop counts come from the phase number.
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "common/bf16_limbs.h"
#include "common/f32_split.h"

#if !defined(QK_K) || !defined(QK_U0) || !defined(QK_U1)
#error "compile with QK_K, QK_U0 and QK_U1 (probe_qwen_q4k.py)"
#endif
#define NP ((QK_K + 1) / 2) // pairs of rows; QK_K = 1 is a pair whose second row is zero
#define ROW_STEP 592        // bf16 values from one token row to the next in an input object
#define NOINL __attribute__((noinline))

typedef aie::vector<bfloat16, 16> Vb16;
typedef aie::vector<bfloat16, 32> Vb32;
typedef aie::accum<accfloat, 16> AccF16;
typedef aie::accum<accfloat, 32> AccF32;
typedef aie::vector<float, 16> Vf16;
typedef aie::vector<int32_t, 16> Vi16;
typedef aie::mmul<4, 16, 8, int8, int4> MM;
typedef aie::mmul<2, 8, 8, int16, int8> MS;

// st[]: the core program reads the first two as loop counts
#define S_NIN 0   // input objects
#define S_UNITS 1 // output units of 4 panels
#define S_IDX 2   // input object
#define S_BLK 3   // block of 256 inputs
#define S_PAN 4   // panel of the unit
#define S_PH 5

static inline void rnd() { aie::set_rounding(aie::rounding_mode::conv_even); }
static inline v16accfloat acc_of(Vf16 v) {
  AccF16 a;
  a.from_vector(v);
  return a;
}
static inline Vf16 vec_of(v16accfloat a) { return Vf16(v16float(a)); }

// ---- activations (probe_krow.cc) ----
static inline Vi16 abs_bits(v16bfloat16 x) {
  return aie::bit_and(int32_t(0x7FFFFFFF), vec_of(ups_to_v16accfloat(x)).cast_to<int32_t>());
}

static inline Vi16 quant16(v16bfloat16 x, v32bfloat16 kz) {
  return aie::add(vec_of(mul_elem_16_2(bf16_pair(x, bf16_lanes(0)), kz)), aie::broadcast<float, 16>(12582912.0f))
      .cast_to<int32_t>();
}

// the power-of-two scale of 256 values: returns the bits of 1 / scale, sets the scale's
static NOINL int32_t group_scale(const bfloat16 *__restrict p, uint16_t *__restrict sc) {
  Vi16 m = abs_bits(aie::load_v<16>(p));
  AIE_LOOP_NO_UNROLL
  for (int j = 1; j < 16; j++) {
    p += 16;
    const Vi16 b = abs_bits(aie::load_v<16>(p));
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
  const Vi16 a = quant16(aie::load_v<16>(p), kz), b = quant16(aie::load_v<16>(p + 16), kz);
  const aie::vector<int16, 32> q = aie::interleave_unzip(a.cast_to<int16>(), b.cast_to<int16>(), 1).first;
  const aie::vector<int16, 32> top = aie::broadcast<int16, 32>(32639);
  return aie::select(q, top, aie::gt(q, top)); // 32640 would need h = 128
}

static inline Vb16 bf_bits(int32_t bits) { return Vb16(bf16_lanes(bits)); }

// 256 inputs of a pair of rows: o = [16 inputs][pair][h0 h1 l0 l1], sv = the scales [s0 s1 -s0 -s1] x 8,
// xs = the sums over 32 inputs [h0 h1 l0 l1][8 sub-blocks]
static NOINL void quant_block(const bfloat16 *__restrict e, int8_t *__restrict o, bfloat16 *__restrict sv,
                              int16_t *__restrict xs) {
  uint16_t s0, s1;
  const v16bfloat16 zero = bf16_lanes(0);
  const v32bfloat16 k0 = bf16_pair(bf16_lanes(group_scale(e, &s0)), zero);
  const v32bfloat16 k1 = bf16_pair(bf16_lanes(group_scale(e + ROW_STEP, &s1)), zero);
  aie::store_v(sv, aie::interleave_zip(bf_bits(s0), bf_bits(s1), 8).first);
  aie::store_v(sv + 16, aie::interleave_zip(bf_bits(s0 | 0x8000), bf_bits(s1 | 0x8000), 8).first);
  const aie::vector<int16, 32> half = aie::broadcast<int16, 32>(128);
  const aie::vector<int4, 128> ones = aie::broadcast<int8, 64>(0x11).cast_to<int4>();
  AIE_LOOP_NO_UNROLL
  for (int j = 0; j < 8; j++) {
    const aie::vector<int16, 32> q0 = quant32(e, k0), q1 = quant32(e + ROW_STEP, k1);
    e += 32;
    // h = the high byte of q + 128, l = the low byte of q
    const aie::vector<int8, 64> h = aie::interleave_unzip(aie::add(q0, half).cast_to<int8>(),
                                                          aie::add(q1, half).cast_to<int8>(), 1).second;
    const aie::vector<int8, 64> l = aie::interleave_unzip(q0.cast_to<int8>(), q1.cast_to<int8>(), 1).first;
    const auto [t0, t1] = aie::interleave_unzip(h, l, 16);
    aie::store_v(o, t0);
    aie::store_v(o + 64 * NP, t1);
    o += 128 * NP;
    MM m(aie::zeros<acc32, 32>());
    m.mac(t0, ones);
    m.mac(t1, ones);
    alignas(32) int32_t sum[32]; // 8 equal columns
    aie::store_v(sum, m.template to_vector<int32_t>());
    xs[j] = sum[0];
    xs[8 + j] = sum[8];
    xs[16 + j] = sum[16];
    xs[24 + j] = sum[24];
  }
}

// ---- weights ----
// the sums over 32 inputs, minus 1: c[sub-block][pair][h0 h1 l0 l1][8 rows]
static NOINL void dots(const int8_t *__restrict w, const int8_t *__restrict a, int16_t *__restrict c) {
  const aie::accum<acc32, 32> z = aie::from_vector<acc32>(aie::broadcast<int32_t, 32>(-1));
  AIE_LOOP_NO_UNROLL
  AIE_LOOP_RANGE(8, 8)
  for (int j = 0; j < 8; j++) {
    MM m0(z);
#if NP > 1
    MM m1(z);
#endif
#if NP > 2
    MM m2(z), m3(z);
#endif
    for (int i = 0; i < 2; i++) {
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
    aie::store_v(c, m0.template to_vector<int16_t>());
    c += 32;
#if NP > 1
    aie::store_v(c, m1.template to_vector<int16_t>());
    c += 32;
#endif
#if NP > 2
    aie::store_v(c, m2.template to_vector<int16_t>());
    c += 32;
    aie::store_v(c, m3.template to_vector<int16_t>());
    c += 32;
#endif
  }
}

// f16 values (not negative) -> f32, subnormals included
static inline Vf16 f16_to_f32(const int16_t *__restrict p) {
  const auto z = aie::interleave_zip(aie::load_v<16>(p), aie::zeros<int16, 16>(), 1);
  const Vi16 m = aie::concat(z.first, z.second).cast_to<int32_t>();
  const Vf16 n = aie::add(aie::upshift(m, 13), aie::broadcast<int32_t, 16>(0x38000000)).cast_to<float>();
  const Vf16 u = aie::sub(aie::add(m, aie::broadcast<int32_t, 16>(0x3F000000)).cast_to<float>(), aie::broadcast<float, 16>(0.5f));
  return aie::select(n, u, aie::gt(aie::broadcast<int32_t, 16>(1024), m));
}

// 256 h + l in f32 for |h|, |l| < 2^25. aie::downshift rounds as set in rnd(), so the low bits are cut off first
static inline Vf16 join(Vi16 h, Vi16 l) {
  h = aie::add(h, aie::downshift(aie::bit_and(int32_t(-256), l), 8));
  const Vi16 hi = aie::downshift(aie::bit_and(int32_t(-256), h), 8);
  const Vi16 lo = aie::add(aie::upshift(aie::bit_and(int32_t(255), h), 8), aie::bit_and(int32_t(255), l));
  const Vf16 fh = aie::add(hi, aie::broadcast<int32_t, 16>(0x53400000)).cast_to<float>(); // 1.5 * 2^39 + 65536 hi
  const Vf16 fl = aie::add(lo, aie::broadcast<int32_t, 16>(0x4B400000)).cast_to<float>(); // 1.5 * 2^23 + lo
  return aie::add(aie::sub(fh, aie::broadcast<float, 16>(824633720832.0f)), aie::sub(fl, aie::broadcast<float, 16>(12582912.0f)));
}

// one group of 8 rows x 256 inputs: y[pair][row 0 x 8 | row 1 x 8] += s (d T - dmin M)
static NOINL void scale_add(const int16_t *__restrict c, const int8_t *__restrict f, const int16_t *__restrict df,
                            const bfloat16 *__restrict sv, const int16_t *__restrict xs, float *__restrict y) {
  const aie::vector<int8, 64> sc = aie::load_v<64>(f), mn = aie::load_v<64>(f + 64);
  alignas(64) int16_t rep[8 * 32]; // the scales of a sub-block's 8 rows, four times
  int16_t *__restrict r = rep;
  const int8_t *__restrict fs = f;
  AIE_LOOP_NO_UNROLL
  for (int j = 0; j < 2; j++) {
    const aie::vector<int8, 32> a = aie::load_v<32>(fs);
    fs += 32;
    const auto [p, q] = aie::interleave_zip(a, a, 8); // rows of sub-blocks 0 0 1 1 | 2 2 3 3
    const auto [p0, p1] = aie::interleave_zip(p, p, 16);
    const auto [q0, q1] = aie::interleave_zip(q, q, 16);
    aie::store_v(r, aie::unpack(p0));
    aie::store_v(r + 32, aie::unpack(p1));
    aie::store_v(r + 64, aie::unpack(q0));
    aie::store_v(r + 96, aie::unpack(q1));
    r += 128;
  }
  const v32bfloat16 dl = limbs(acc_of(f16_to_f32(df))); // 11 bits: two limbs are exact
  const Vb16 d0 = Vb16(limb(dl, 0)), d1 = Vb16(limb(dl, 1));
  const auto z0 = aie::interleave_zip(d0, d0, 8), z1 = aie::interleave_zip(d1, d1, 8);
  const Vb32 dh = aie::concat(z0.first, z0.second), dm = aie::concat(z1.first, z1.second); // [d d dmin dmin] x 8
  AIE_LOOP_NO_UNROLL
  for (int p = 0; p < NP; p++) {
    aie::accum<acc32, 32> t = aie::zeros<acc32, 32>();
    const int16_t *__restrict cp = c + 32 * p;
    const int16_t *__restrict rp = rep;
    AIE_LOOP_NO_UNROLL
    AIE_LOOP_RANGE(8, 8)
    for (int j = 0; j < 8; j++) {
      t = aie::mac(t, aie::load_v<32>(cp), aie::load_v<32>(rp));
      cp += 32 * NP;
      rp += 32;
    }
    const aie::vector<int16, 32> x = aie::load_v<32>(xs);
    xs += 32;
    const aie::vector<int16, 32> x8 = aie::add(aie::upshift(x, 3), aie::broadcast<int16, 32>(1));
    MS uh, ul, mh, ml;
    uh.mac(x8.template extract<16>(0), sc);
    ul.mac(x8.template extract<16>(1), sc);
    mh.mac(x.template extract<16>(0), mn);
    ml.mac(x.template extract<16>(1), mn);
    const aie::vector<int32_t, 32> ti = t.template to_vector<int32_t>();
    const Vf16 tf = join(aie::add(ti.template extract<16>(0), uh.template to_vector<int32_t>()),
                         aie::add(ti.template extract<16>(1), ul.template to_vector<int32_t>()));
    const Vf16 mf = join(mh.template to_vector<int32_t>(), ml.template to_vector<int32_t>());
    AccF32 tm;
    tm.from_vector(aie::concat(tf, mf));
    const Limbs<32> v = bf16_limbs(tm);
    const Vb32 s = aie::load_v<32>(sv); // powers of two: the products are exact
    sv += 32;
    const Vb32 a = aie::mul(dh, s).to_vector<bfloat16>(), b = aie::mul(dm, s).to_vector<bfloat16>();
    v16accfloat acc = acc_of(aie::load_v<16>(y));
    acc = mac_elem_16_2(v.lo, a, acc); // adds lanes i and i + 16: d T and -dmin M
    acc = mac_elem_16_2(v.mid, b, acc);
    acc = mac_elem_16_2(v.mid, a, acc);
    acc = mac_elem_16_2(v.hi, b, acc);
    acc = mac_elem_16_2(v.hi, a, acc);
    aie::store_v(y, vec_of(acc));
    y += 16;
  }
}

extern "C" {

void qk_phase(int32_t *st) {
  const int p = st[S_PH];
  st[S_NIN] = 5 * ((QK_K + 3) / 4);
  st[S_UNITS] = p ? QK_U1 : QK_U0;
  st[S_IDX] = 0;
  st[S_BLK] = 0;
  st[S_PAN] = 0;
  st[S_PH] = QK_U1 && !p;
}

// one input object: 4 token rows x 512 inputs -> x[block][32 k][pair][64], sv[block][pair][32], xs[block][pair][32]
void qk_in(const bfloat16 *__restrict e, int8_t *__restrict x, bfloat16 *__restrict sv, int16_t *__restrict xs, int32_t *st) {
  rnd();
  const int i = st[S_IDX];
  st[S_IDX] = i + 1;
  const int quad = i >= 5, b0 = 2 * (quad ? i - 5 : i);
  for (int p = 2 * quad; p < NP && p < 2 * quad + 2; p++)
    for (int b = 0; b < 2; b++)
      quant_block(e + 2 * ROW_STEP * (p & 1) + 256 * b, x + 1024 * NP * (b0 + b) + 64 * p, sv + 32 * (NP * (b0 + b) + p),
                  xs + 32 * (NP * (b0 + b) + p));
}

// one weight object: 8 rows x 512 inputs of core hh
void qk_tile(const int8_t *__restrict e, const int8_t *__restrict x, const bfloat16 *__restrict sv, const int16_t *__restrict xs,
             float *__restrict y, int16_t *__restrict c, int32_t *st, int32_t hh) {
  rnd();
  const int b0 = st[S_BLK];
  st[S_BLK] = b0 == 8 ? 0 : b0 + 2;
  if (!b0) {
    AIE_LOOP_NO_UNROLL
    for (int p = 0; p < NP; p++)
      aie::store_v(y + 16 * p, aie::zeros<float, 16>());
  }
  AIE_LOOP_NO_UNROLL
  for (int g = 0; g < 2; g++) {
    const int b = b0 + g, i = 2 * hh + g;
    dots(e + 1024 * i, x + 1024 * NP * b, c);
    scale_add(c, e + 4096 + 128 * i, (const int16_t *)(e + 4608 + 32 * i), sv + 32 * NP * b, xs + 32 * NP * b, y);
  }
}

// end of a panel: 8 rows of every token row -> stage[token row][8 panel ..]
void qk_fin(const float *__restrict y, int32_t *__restrict stage, int32_t *st) {
  rnd();
  const int pan = st[S_PAN];
  st[S_PAN] = (pan + 1) & 3;
  AIE_LOOP_NO_UNROLL
  for (int p = 0; p < NP; p++) {
    alignas(32) int32_t t[8];
    aie::store_v((bfloat16 *)t, Vb16(to_v16bfloat16(acc_of(aie::load_v<16>(y + 16 * p)))));
    for (int r = 2 * p; r < 2 * p + 2 && r < QK_K; r++)
      for (int i = 0; i < 4; i++)
        stage[16 * r + 4 * pan + i] = t[4 * (r & 1) + i];
  }
}

void qk_out(const bfloat16 *__restrict stage, bfloat16 *__restrict out) {
  AIE_LOOP_NO_UNROLL
  for (int r = 0; r < QK_K; r++)
    aie::store_v(out + 32 * r, aie::load_v<32>(stage + 32 * r));
}

} // extern "C"
