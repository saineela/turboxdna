// The core program of engine/krow_design.py (make_core), run on the host with the emulated aie_api. One lane: two cores.
#include "../../engine/krow_kern.cc"

struct Core {
  alignas(64) int8_t x[NP * 8192];
  alignas(64) bfloat16 sc[NP * 32];
  alignas(64) float res[1024];
  alignas(64) bfloat16 wn[128];
  alignas(64) float part[NP * 256];
  alignas(64) int32_t c[NP * 128];
  alignas(64) bfloat16 stage[KR_K * 64];
  alignas(64) int32_t st[48];
};
static Core cores[8][2];

// feeds n objects to lane l; returns the output units written (KR_K * 32 words each), or -1 when the objects do not end with a phase
extern "C" __declspec(dllexport) int lane_run(int l, const int32_t *in, int n, int32_t *out) {
  int used = 0, sent = 0;
  while (used < n) {
    int u, s;
    for (int hh = 0; hh < 2; hh++) {
      Core &k = cores[l][hh];
      const int core = 2 * l + hh;
      alignas(64) int32_t e[2112], o[KR_K * 16];
      u = used;
      s = sent;
      auto take = [&] { // every core has its own copy of an object
        if (u >= n) return false;
        std::memcpy(e, in + 2112 * u++, sizeof e);
        return true;
      };
      kv_phase(k.st);
      for (int i = 0; i < k.st[0]; i++) {
        if (!take()) return -1;
        kv_in((const bfloat16 *)e, k.x, k.sc, k.res, k.wn, k.st, core);
      }
      for (int i = 0, units = k.st[1]; i < units; i++) {
        for (int j = 0; j < k.st[2]; j++) {
          for (int t = 0, tiles = k.st[3]; t < tiles; t++) { // the core program reads a loop's bound once, when it starts
            if (!take()) return -1;
            kv_tile((bfloat16 *)e, k.x, k.sc, k.res, k.part, k.c, k.st, core);
          }
          kv_fin(k.part, k.stage, k.res, k.wn, k.st);
        }
        for (int j = 0, m = k.st[4]; j < m; j++) {
          std::memset(o, 0xff, sizeof o); // NaN where a core leaves its output buffer as it was
          kv_out(k.x, k.stage, k.res, (bfloat16 *)o, k.st, core);
          std::memcpy(out + KR_K * (32 * s++ + 16 * hh), o, sizeof o);
        }
      }
    }
    used = u;
    sent = s;
  }
  return sent;
}
