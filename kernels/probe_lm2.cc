// The matrix pass of probe_krow.cc with an LM head of 2-bit weights: the top 2 bits of each int4 value (levels -8, -4, 0, 4)
// and the unchanged bf16 scales, one per row and 128 inputs (results/lmhead-2bit.md).
//
// 2-bit weight object, 8448 bytes, 512 inputs x 64 rows (half of an int4 object's bytes per weight):
//   [4 groups of 128 inputs][rows 0-31, rows 32-63][1024 bytes], then the scales of its groups 0 and 1:
//   [2 groups][2 halves][32 bf16]. There is no room for the other two groups' scales. They come in a head object in front of
//   every 8 panels: [8 panels][4 objects][groups 2, 3][2 halves][32 bf16]. So 8 panels are 33 objects.
// 64 bytes of a group's half hold two 128-weight blocks of the int4 layout, A (even) and B (odd block of 16 inputs): each nibble
// is [top 2 bits of A | top 2 bits of B]. The kernel rebuilds both as int4 with zero low bits, so its results are exactly those of
// the int4 kernel on such weights.
//
// The scales kept from the head object take 4096 bytes: in the engine, the residual's place, which is free in the LM head.
#include "probe_krow.cc"

#ifndef KR_LM2
#error "compile with KR_LM2 (probe_lm2.py)"
#endif
// st[]: behind those of probe_krow.cc (0-13) and probe_att.cc (14, 15)
#define S_TILES 16 // loop count: weight objects per panel
#define S_HEAD 17  // loop count: head objects before this panel
#define S_FMT 18   // 1: 2-bit weights

// dots() of probe_krow.cc for 2-bit weights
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

// s = activation scale x weight scale of one group, for scale_add (as in kr_tile)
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

extern "C" {

void kr2_phase(int32_t *st) {
  kr_phase(st);
  const int two = KR_LM2 && st[S_EPI] == 2;
  st[S_FMT] = two;
  st[S_TILES] = two ? 4 : 8;
  st[S_HEAD] = 0;
}

void kr2_zero(float *__restrict part, int32_t *st) {
  kr_zero(part, st);
  st[S_HEAD] = st[S_FMT] && !(st[S_PAN] & 7);
}

// this core's half of the head object's scales: [panel][object][group 2, 3][32]
void kr2_head(const bfloat16 *__restrict e, bfloat16 *__restrict ws, int32_t hh) {
  e += 32 * hh;
  AIE_LOOP_NO_UNROLL
  for (int i = 0; i < 64; i++) {
    aie::store_v(ws, aie::load_v<32>(e));
    ws += 32;
    e += 64;
  }
}

// one weight object, rows 32 hh .. 32 hh + 31
void kr2_tile(const bfloat16 *__restrict e, const int8_t *__restrict x, const bfloat16 *__restrict sc,
              const bfloat16 *__restrict ws, float *__restrict part, int32_t *__restrict c, int32_t *st, int32_t hh) {
#if KR_LM2
  if (st[S_FMT]) {
    rnd();
    alignas(64) bfloat16 s[4 * NP * 16];
    const int g0 = st[S_G];
    st[S_G] = g0 + 4;
    const bfloat16 *near_ = e + 4096 + 32 * hh;                          // of groups 0 and 1, 64 apart
    const bfloat16 *far_ = ws + 256 * (st[S_PAN] & 7) + 16 * g0;         // of groups 2 and 3, 32 apart
    const int8_t *w = (const int8_t *)e + 1024 * hh;
    AIE_LOOP_NO_UNROLL
    for (int g = 0; g < 4; g++) {
      dots2(w, x + 8 * 64 * NP * (g0 + g), c);
      group_scales(g < 2 ? near_ + 64 * g : far_ + 32 * (g - 2), sc + 2 * NP * (g0 + g), s);
      scale_add(c, s, part);
      w += 2048;
    }
    return;
  }
#endif
  kr_tile(e, x, sc, part, c, st, hh);
}

} // extern "C"
