"""CPU time of one draft with the matrix shapes of each head (random weights; attention is small and left out).
bf16 and int8 (dynamic quantization) from PyTorch's stock kernels, plus plain read bandwidth.
python -m ngpu.eval.head_cost [threads ...]"""
import sys
import time
import warnings

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
FFN = [(2048, 8192), (2048, 8192), (8192, 2048)]
DSPARK = [(6144, 2048, 3)] + 3 * ([(2048, 2048, 8), (2048, 512, 11), (2048, 512, 11), (2048, 2048, 8)]
                                  + [(i, o, 8) for i, o in FFN]) + [(2048, 32000, 8)] + 8 * [(256, 32000, 1)]
EAGLE = [(4096, 2048, 1), (4096, 512, 1), (4096, 512, 1), (2048, 2048, 1), (2048, 4096, 1), (2048, 4096, 1),
         (4096, 2048, 1), (2048, 32768, 1)]


def best(f, n=15):
    t = []
    for _ in range(n):
        a = time.perf_counter()
        f()
        t.append(time.perf_counter() - a)
    t.sort()
    return 1000 * t[0], 1000 * t[n // 2]


def main():
    torch.set_grad_enabled(False)
    for th in map(int, sys.argv[1:] or ["6"]):
        torch.set_num_threads(th)
        x = torch.ones(1 << 27)
        lo, _ = best(lambda: x.sum(), 7)
        print(f"{th} threads: read {x.numel() * 4 / lo / 1e6:.1f} GB/s")
        del x
        for name, sh in (("DSpark, one block of 8", DSPARK), ("EAGLE-3, one step", EAGLE)):
            print(f"  {name}: {sum(i * o for i, o, _ in sh) / 1e6:.0f}M weights read", end="")
            for fmt in ("bf16", "int8"):
                ls = []
                for i, o, r in sh:
                    l = nn.Linear(i, o, bias=False)
                    if fmt == "bf16":
                        ls.append((l.bfloat16(), torch.randn(r, i).bfloat16()))
                    else:
                        q = torch.ao.quantization.quantize_dynamic(nn.Sequential(l), {nn.Linear}, dtype=torch.qint8)
                        ls.append((q, torch.randn(r, i)))
                a, b = best(lambda: [l(x) for l, x in ls])
                print(f"; {fmt} {a:.1f} ms best, {b:.1f} median", end="")
                del ls
            print(flush=True)


if __name__ == "__main__":
    main()
