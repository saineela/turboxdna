// The core program of kernels/probe_krow.py (make_core), run on the host with the emulated aie_api. One lane: two cores.
#include "../../kernels/probe_krow.cc"

struct Core {
  alignas(64) int8_t x[NP * 8192];
  alignas(64) bfloat16 sc[NP * 32];
  alignas(64) float part[NP * 256];
  alignas(64) int32_t c[NP * 128];
  alignas(64) bfloat16 stage[KR_K * 64];
  alignas(64) int32_t st[16];
};
static Core cores[8][2];

// feeds n weight-FIFO objects to lane l; returns the output objects written (each KR_K * 32 words), or -1 when the
// objects do not end with a phase
extern "C" __declspec(dllexport) int lane_run(int l, const int32_t *in, int n, int32_t *out) {
  int used = 0, sent = 0;
  while (used < n) {
    int u[2], s[2];
    for (int hh = 0; hh < 2; hh++) {
      Core &k = cores[l][hh];
      alignas(64) int32_t e[2112], o[KR_K * 16];
      u[hh] = used;
      s[hh] = sent;
      auto take = [&] { std::memcpy(e, in + 2112 * u[hh], sizeof e); return u[hh]++ < n; };
      kr_phase(k.st);
      for (int i = 0; i < k.st[0]; i++) {
        if (!take()) return -1;
        kr_in((const bfloat16 *)e, k.x, k.sc, k.st);
      }
      for (int i = 0; i < k.st[1]; i++) {
        for (int j = 0; j < k.st[2]; j++) {
          kr_zero(k.part, k.st);
          for (int t = 0; t < 8; t++) {
            if (!take()) return -1;
            kr_tile((const bfloat16 *)e, k.x, k.sc, k.part, k.c, k.st, hh);
          }
          kr_fin(k.part, k.stage, k.st);
        }
        for (int j = 0; j < k.st[3]; j++) {
          kr_out(k.stage, (bfloat16 *)o, k.st);
          std::memcpy(out + KR_K * (32 * s[hh]++ + 16 * hh), o, sizeof o);
        }
      }
    }
    used = u[0];
    sent = s[0];
  }
  return sent;
}
