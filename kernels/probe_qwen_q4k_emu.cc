// The core program of kernels/probe_qwen_q4k.py (make_core) for the host check (--emulate, tests/test_qwen_q4k.py), built with cl.exe and
// the emulated aie_api of tests/aie_emu. One lane: two cores. Not linked into the NPU program. The first part adds the operations
// that tests/aie_emu/aie_api/aie.hpp does not have yet; as on the core, downshift rounds (conv_even) and int16 results wrap.
#include <aie_api/aie.hpp>

namespace aie {
template <unsigned M, unsigned K, unsigned N, typename A> struct mmul<M, K, N, A, int8> {
  accum<acc32, M * N> d{};
  void mac(const vector<A, M * K> &a, const vector<int8, K * N> &b) {
    for (unsigned m = 0; m < M; m++)
      for (unsigned k = 0; k < K; k++)
        for (unsigned n = 0; n < N; n++) d.e[m * N + n] += a.e[m * K + k] * b.e[k * N + n];
  }
  template <typename T> vector<T, M * N> to_vector(int = 0) const { return d.template to_vector<T>(); }
};
template <typename Tag, typename T, unsigned N> accum<Tag, N> from_vector(const vector<T, N> &v) {
  accum<Tag, N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = v.e[i];
  return r;
}
template <unsigned N> accum<acc32, N> mac(accum<acc32, N> c, const vector<int16, N> &a, const vector<int16, N> &b) {
  for (unsigned i = 0; i < N; i++) c.e[i] += (int32_t)a.e[i] * b.e[i];
  return c;
}
template <unsigned N> vector<int16, N> unpack(const vector<int8, N> &a) {
  vector<int16, N> r;
  for (unsigned i = 0; i < N; i++) r.e[i] = a.e[i];
  return r;
}
template <typename T, unsigned N> vector<T, N> upshift(vector<T, N> v, unsigned s) {
  for (auto &x : v.e) x = (T)((int64_t)x << s);
  return v;
}
template <typename T, unsigned N> vector<T, N> downshift(vector<T, N> v, unsigned s) {
  for (auto &x : v.e) {
    const int64_t half = (int64_t)1 << (s - 1), q = (int64_t)x >> s, rest = x - (q << s);
    x = (T)(q + (rest > half || (rest == half && (q & 1))));
  }
  return v;
}
} // namespace aie

#include "probe_qwen_q4k.cc"

struct Core {
  alignas(64) int8_t x[NP * 10240];
  alignas(64) bfloat16 sv[NP * 320];
  alignas(64) int16_t xs[NP * 320];
  alignas(64) float y[NP * 16];
  alignas(64) int16_t c[NP * 256];
  alignas(64) int32_t stage[QK_K * 16];
  alignas(64) int32_t st[16];
};
static Core cores[8][2];

// feeds n objects to lane l; returns the output objects written (each QK_K * 32 words), or -1 when the input does not end with a phase
extern "C" __declspec(dllexport) int lane_run(int l, const int32_t *in, int n, int32_t *out) {
  int used = 0, sent = 0;
  while (used < n) {
    int u, s;
    for (int hh = 0; hh < 2; hh++) {
      Core &k = cores[l][hh];
      alignas(64) int32_t e[1184], o[QK_K * 16];
      u = used;
      s = sent;
      auto take = [&] {
        if (u >= n) return false;
        std::memcpy(e, in + 1184 * u++, sizeof e);
        return true;
      };
      qk_phase(k.st);
      for (int i = 0; i < k.st[0]; i++) {
        if (!take()) return -1;
        qk_in((const bfloat16 *)e, k.x, k.sv, k.xs, k.st);
      }
      for (int i = 0; i < k.st[1]; i++) {
        for (int j = 0; j < 4; j++) {
          for (int t = 0; t < 5; t++) {
            if (!take()) return -1;
            qk_tile((const int8_t *)e, k.x, k.sv, k.xs, k.y, k.c, k.st, hh);
          }
          qk_fin(k.y, k.stage, k.st);
        }
        qk_out((const bfloat16 *)k.stage, (bfloat16 *)o);
        std::memcpy(out + QK_K * (32 * s++ + 16 * hh), o, sizeof o);
      }
    }
    used = u;
    sent = s;
  }
  return sent;
}
