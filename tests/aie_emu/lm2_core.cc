// The core program of kernels/probe_lm2.py (make_core), run on the host with the emulated aie_api. One lane: two cores.
#include "../../kernels/probe_lm2.cc"

struct Core {
  alignas(64) int8_t x[NP * 8192];
  alignas(64) bfloat16 sc[NP * 32];
  alignas(64) bfloat16 ws[2048];
  alignas(64) float part[NP * 256];
  alignas(64) int32_t c[NP * 128];
  alignas(64) bfloat16 stage[KR_K * 64];
  alignas(64) int32_t st[32];
};
static Core cores[8][2];

extern "C" __declspec(dllexport) int lane_run(int l, const int32_t *in, int n, int32_t *out) {
  int used = 0, sent = 0;
  while (used < n) {
    int u, s;
    for (int hh = 0; hh < 2; hh++) {
      Core &k = cores[l][hh];
      alignas(64) int32_t e[2112], o[KR_K * 16];
      u = used;
      s = sent;
      auto take = [&] {
        if (u >= n) return false;
        std::memcpy(e, in + 2112 * u++, sizeof e);
        return true;
      };
      kr2_phase(k.st);
      for (int i = 0; i < k.st[0]; i++) {
        if (!take()) return -1;
        kr_in((const bfloat16 *)e, k.x, k.sc, k.st);
      }
      for (int i = 0; i < k.st[1]; i++) {
        for (int j = 0; j < k.st[2]; j++) {
          kr2_zero(k.part, k.st);
          for (int t = 0; t < k.st[17]; t++) {
            if (!take()) return -1;
            kr2_head((const bfloat16 *)e, k.ws, hh);
          }
          for (int t = 0; t < k.st[16]; t++) {
            if (!take()) return -1;
            kr2_tile((const bfloat16 *)e, k.x, k.sc, k.ws, k.part, k.c, k.st, hh);
          }
          kr_fin(k.part, k.stage, k.st);
        }
        for (int j = 0; j < k.st[3]; j++) {
          kr_out(k.stage, (bfloat16 *)o, k.st);
          std::memcpy(out + KR_K * (32 * s++ + 16 * hh), o, sizeof o);
        }
      }
    }
    used = u;
    sent = s;
  }
  return sent;
}
