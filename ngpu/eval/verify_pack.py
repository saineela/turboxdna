"""Check our int4 rounding (model.q4) byte for byte against the engine's packed weight file (LM head and two matrices
of every layer). Reads the .npk only as data.   python -m ngpu.eval.verify_pack"""
import glob
import os

import numpy as np
import torch

from . import model as m


def unpack(raw, N, K):
    """packed half-panels -> (q [N, K], s [N, K / 128]); layout: gen_engine.q4_into's description"""
    P, G = N // 64, K // 128
    d = torch.from_numpy(np.array(raw)).view(P, G, 2, 2112)
    b = d[..., :2048].reshape(-1)
    lo, hi = b & 15, b >> 4
    q = torch.stack([lo, hi], -1).view(torch.uint8).to(torch.int16)
    q = (q - 16 * (q > 7)).to(torch.int8).view(P, G, 2, 4, 16, 8, 8)       # p g hh nb kb k n
    q = q.permute(0, 2, 3, 6, 1, 4, 5).reshape(N, K)
    s = d[..., 2048:].contiguous().view(torch.bfloat16).float().view(P, G, 2, 32).permute(0, 2, 3, 1).reshape(N, G)
    return q, s


def main():
    m.setup()
    path = glob.glob(os.path.join(m.ROOT, "cache", "packed", "*rtn_v1*.npk"))[0]
    f = np.memmap(path, np.uint8, "r")
    WA, WB, LM, O, LS = 4096, 251080704, 502157312, 8448, 251074560 // 8
    size = lambda N, K: N // 64 * (K // 128) * 4224
    bad = tot = 0

    def cmp(name, W, off):
        nonlocal bad, tot
        q, s = m.q4(W)
        a, b = unpack(f[off:off + size(*W.shape)], *W.shape)
        n = int((q != a).sum()) + int((s != b).sum())
        bad += n
        tot += q.numel()
        if n:
            print(name, "different values:", n)

    with m.ckpt() as c:
        cmp("lm", c.get_slice("model.embed_tokens.weight")[:128256 // 64 * 64], LM + O)
        for i in range(m.NL):
            end = (WB if i >= 8 else WA) + (i % 8 + 1) * LS
            o = size(2048, 2048)
            cmp(f"o{i}", c.get_tensor(f"model.layers.{i}.self_attn.o_proj.weight"), end - o)
            rest = end - o  # w2 lies right behind w13, which follows the header objects
            hdr = LS - o - size(2048, 8192) - size(16384, 2048)
            rows = 0  # qkv is padded; its row count follows from the layer size
            for r in range(3072, 4097, 64):
                if (hdr - size(r, 2048)) in range(0, 20 * O, O):
                    rows = r
                    break
            cmp(f"down{i}", c.get_tensor(f"model.layers.{i}.mlp.down_proj.weight"),
                rest - size(rows, 2048) - size(2048, 8192))
    print(f"{tot} weights compared, {bad} differ")


if __name__ == "__main__":
    main()
