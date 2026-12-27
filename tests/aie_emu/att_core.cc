// The core program of kernels/probe_att.py (make_core), run on the host with the emulated aie_api. One lane: two cores.
#include "../../kernels/probe_att.cc"

struct Core {
  alignas(64) int8_t x[NP * 8192];
  alignas(64) int32_t st[16];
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
      auto take = [&] { // every core has its own copy of an object
        if (u >= n) return false;
        std::memcpy(e, in + 2112 * u++, sizeof e);
        return true;
      };
      ka_phase(k.st);
      for (int i = 0; i < k.st[0]; i++) {
        if (!take()) return -1;
        ka_in((const bfloat16 *)e, k.x, k.st, hh);
      }
      for (int i = 0; i < k.st[14]; i++) {
        if (!take()) return -1;
        ka_blk((bfloat16 *)e, k.x, k.st);
      }
      ka_end(k.x);
      for (int j = 0; j < k.st[3]; j++) {
        ka_out(k.x, (bfloat16 *)o, k.st, hh);
        std::memcpy(out + KR_K * (32 * s++ + 16 * hh), o, sizeof o);
      }
    }
    used = u;
    sent = s;
  }
  return sent;
}
