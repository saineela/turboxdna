// Task 3 MAC microbenchmark: int16 activations x int4 (unpacked to int8) or int8 weights on one AIE2 core.
//
// The mmul type, the operand layout and the inner loops are those of phoenix-npu-llm src/gen_kern.cc (d_tile),
// Apache-2.0 WITH LLVM-exception, commit 564aea5, changed: the sums stay int32 and are added to the output, so that the
// host can check them exactly, instead of being scaled to f32.
//
// in  (int32 words): [0] repeats, [1] 1 = int4 / 0 = int8, [16..143] A: 16 tiles [x0 k0-7 | x1 k0-7] of int16,
//                    [144..655] 2048 bytes of weights, 4 blocks of 8 rows; per block 16 int4 or 8 int8 tiles of 8 k x 8 n
// out (int32 words): [0..63] 4 blocks of 2 x 8 sums, added up over all repeats (mod 2^32), [64..65] 0, [66] repeats
//
// No cycle counter: read_tm() stalls the core forever unless the design turns on its processor bus (register 0x32038,
// off after a reset). The version that timed out on 2026-12-26 did that on every call; probe_common.check_cores refuses such code.
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"

using MM = aie::mmul<2, 8, 8, int16, int8>;
static constexpr int32_t MAX_REPS = 1 << 18; // a damaged header cannot start an endless loop

static inline void add_out(int32_t *__restrict o, const MM &mm) {
  aie::store_v(o, aie::add(aie::load_v<16>(o), mm.template to_vector<int32_t>(0)));
}

static __attribute__((noinline)) void pass_w4(const int16_t *__restrict a, const int8_t *__restrict w,
                                              int32_t *__restrict o) {
  AIE_LOOP_NO_UNROLL
  for (int nb = 0; nb < 4; nb++) {
    const int16_t *__restrict pa = a;
    const int8_t *__restrict pw = w + nb * 512;
    MM mm; // zero for the first mac
    AIE_LOOP_NO_UNROLL
    for (int kb = 0; kb < 16; kb++) {
      mm.mac(aie::load_v<16>(pa), aie::unpack(aie::load_v<32>(pw).cast_to<int4>()));
      pa += 16;
      pw += 32;
    }
    add_out(o + nb * 16, mm);
  }
}

static __attribute__((noinline)) void pass_w8(const int16_t *__restrict a, const int8_t *__restrict w,
                                              int32_t *__restrict o) {
  AIE_LOOP_NO_UNROLL
  for (int nb = 0; nb < 4; nb++) {
    const int16_t *__restrict pa = a;
    const int8_t *__restrict pw = w + nb * 512;
    MM mm;
    AIE_LOOP_NO_UNROLL
    for (int kb = 0; kb < 8; kb++) {
      mm.mac(aie::load_v<16>(pa), aie::load_v<64>(pw));
      pa += 16;
      pw += 64;
    }
    add_out(o + nb * 16, mm);
  }
}

extern "C" void probe_mac(int32_t *__restrict in, int32_t *__restrict out) {
  int32_t reps = in[0];
  reps = reps < 1 ? 1 : (reps > MAX_REPS ? MAX_REPS : reps);
  const bool w4 = in[1] != 0;
  const int16_t *a = (const int16_t *)(in + 16);
  const int8_t *w = (const int8_t *)(in + 144);
  aie::store_v(out, aie::zeros<int32_t, 16>());
  aie::store_v(out + 16, aie::zeros<int32_t, 16>());
  aie::store_v(out + 32, aie::zeros<int32_t, 16>());
  aie::store_v(out + 48, aie::zeros<int32_t, 16>());
  if (w4) {
    AIE_LOOP_NO_UNROLL
    for (int32_t r = 0; r < reps; r++)
      pass_w4(a, w, out);
  } else {
    AIE_LOOP_NO_UNROLL
    for (int32_t r = 0; r < reps; r++)
      pass_w8(a, w, out);
  }
  out[64] = 0;
  out[65] = 0;
  out[66] = reps;
}
