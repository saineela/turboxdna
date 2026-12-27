"""The NPU design of the k-row decode engine: one run computes KR_K token rows (positions T .. T + k - 1) of Llama 3.2 1B.

Core program: krow_kern.cc. FIFO structure, lanes and the layout of weights and KV cache are those of gen_design.py (Apache-2.0
WITH LLVM-exception); the transfers of the matrices, the attention and the 2-bit LM head are those of our probes
(kernels/probe_krow.py, probe_att.py, probe_lm2.py), which ran on the NPU with correct data (results/probes-ed.md).

Built per k. All sizes share the same host buffers, so a run of any size continues where the last one stopped:
  WA, WB  the layers' weights exactly as gen_engine packs them (gen_spec.Plan)
  LM      the LM head as 2-bit screen (probe_lm2.pack2), lane after lane
  ACT     activations (Layout.act)
  ST      the KV cache as in gen_engine: [layer][KV head][position][k 64 | v 64] bf16
Offsets are in 32-bit words.

build() compiles without the NPU. check() is the static check that has to pass before a program is loaded.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kernels"))
import probe_common as pc  # noqa: E402

SRC = HERE / "krow_kern.cc"
LANES, OBJ, ROWS = 8, 2112, 8            # weight streams; words per object; most rows in one pass
KS = (1, 2, 4, 8)
D, FF, HD, QH = 2048, 8192, 64, 4        # QH: query heads per KV head (one KV head per lane)
QKV_ROW = LANES * (QH + 2) * HD // 2     # words of one row's q|k|v
QKV_PAD = OBJ // ((QH + 2) * HD // 2)    # rows an object of q|k|v spans; those behind the last row are not used
PANELS = dict(qkv=6, o=4, w13=32, w2=4)  # per lane, 64 rows each
SLICES = 4                               # the down projection's 8192 inputs in slices of 2048
HEADER = 3072                            # [norm weights, 1024 words][shares of mean(x^2), 16 cores x 16 rows][unused output]
HW_LAYER = 464                           # weight objects per lane and layer


def lm_objects(panels):
    """2-bit LM head objects per lane: 4 a panel, and one with scales before every 8 panels"""
    return panels * 4 + (panels + 7) // 8


class Layout:
    """word offsets and sizes of the host buffers. woff[i]: (buffer 0 WA / 1 WB, offset of layer i)"""

    def __init__(self, layers, panels, tmax, wa_words, wb_words, woff, mats, eps):
        self.layers, self.panels, self.tmax, self.eps = layers, panels, tmax, eps  # panels: of the LM head, per lane
        self.wa_words, self.wb_words = wa_words, wb_words
        self.woff, self.mats = [tuple(w) for w in woff], dict(mats)
        assert len(self.woff) == layers and 1 <= panels <= 255 and tmax % 32 == 0
        self.lm_words = LANES * lm_objects(panels) * OBJ
        self.vocab = LANES * panels * 64                       # logits of a row
        self.kv_layer = LANES * tmax * HD
        self.st_words = layers * self.kv_layer + OBJ           # an object's 64 words of padding are read behind the cache
        self.act, at = {}, 0
        region = ROWS * 1024 + 1024                            # rows of 2048 bf16; the last object reads 64 words on
        for name, size in (("E", region), ("F", region), ("PAR", 3072), ("H", (2 * layers + 1) * HEADER), ("O", region),
                           ("AP", region), ("M", SLICES * ROWS * 1024 + 1024), ("QKV", QKV_PAD * QKV_ROW),
                           ("LOG", ROWS * self.vocab)):
            self.act[name] = at
            at += size
        self.act_words = at

    @classmethod
    def of_plan(cls, PL):
        """the layout for gen_spec.Plan's packed weights. ValueError when the model is not of the one supported shape"""
        s = PL.spec
        want = dict(D=D, FF=FF, HD=HD, NH=LANES * QH, NKV=LANES, qknorm=False, gate=False, postnorm=False, D_ckpt=D)
        bad = {k: getattr(s, k) for k, v in want.items() if getattr(s, k) != v}
        if bad or set(s.kinds) != {"full"} or s.bias or not PL.W4_ALL or PL.B != 1 or PL.S != 1:
            raise ValueError(f"the k-row engine is built for Llama 3.2 1B in int4 only (differs in {bad or 'layers or format'})")
        assert PL.OBJ == 2 * OBJ and PL.P_QKVG == [6] * 8 and PL.P_OUT == PL.P_W2 == [4] * 8 and PL.P_W13 == [32] * 8
        assert len(set(PL.P_LM)) == 1
        mats = dict(qkv=PL.W_MAT1 // 2, o=PL.W_MAT2_ATT // 2, w13=PL.W_W13 // 2, w2=PL.W_W2 // 2)
        return cls(s.NL, PL.P_LM[0], PL.tune.tmax, PL.WAN // 2, PL.WBN // 2,
                   [(PL.wbuf(i), PL.woff[i] // 2) for i in range(s.NL)], mats, s.eps)

    def json(self):
        return json.dumps(dict(layers=self.layers, panels=self.panels, tmax=self.tmax, wa_words=self.wa_words,
                               wb_words=self.wb_words, woff=self.woff, mats=self.mats, eps=self.eps), sort_keys=True)

    @classmethod
    def from_json(cls, js):
        return cls(**json.loads(js))

    def words(self):
        """words of the five buffers in argument order"""
        return self.wa_words, self.wb_words, self.lm_words, self.act_words, self.st_words

    def weights(self, i, lane, mat):
        """(buffer, offset) of a lane's first panel of a layer's matrix"""
        b, off = self.woff[i]
        return b, off + self.mats[mat] + lane * PANELS[mat] * (32 if mat == "w2" else 8) * OBJ

    def header(self, n):
        """header region n: 2 i is read by layer i's q|k|v (its norm weights are those of the MLP's norm), 2 i + 1 by
        its gate|up (the next layer's input norm, or the final one), 2 layers by the LM head (none)"""
        return self.act["H"] + n * HEADER


def objects(t, k):
    """cache objects read for k rows after t positions; ka_in in krow_kern.cc computes the same number"""
    return (t + k + 31) // 32


def flow(L, k, nb):
    """(objects a lane's cores take, output units of k x 32 words they give) in one run"""
    p = (k + 1) // 2
    return (L.layers * (HW_LAYER + 2 + nb + 2 + 7 * p) + p + 1 + p + lm_objects(L.panels),
            L.layers * (6 + 6 + 5 + 16 + 5) + 2 * L.panels)


def make_design():
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Buffer, CompileTime, DispatchTime, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    from aie.iron.kernels._common import _make_extern
    from aie.utils import config

    I32 = DispatchTime[np.int32]

    @iron.jit
    def krow(WA: In, WB: In, LM: In, ACT: InOut, ST: InOut, *, T: I32, NB: I32, k: CompileTime[int], layout: CompileTime[str],
             tag: CompileTime[str]):
        L = Layout.from_json(layout)
        np_ = (k + 1) // 2
        an, sn, ln = L.act_words, L.st_words, L.lm_words

        def arr(n, t=np.int32):
            return np.ndarray[(n,), np.dtype[t]]

        obj_ty, half_ty, out_ty = arr(OBJ), arr(k * 16), arr(k * 32)
        x_ty, sc_ty, res_ty, wn_ty = arr(np_ * 8192, np.int8), arr(np_ * 16), arr(1024), arr(64)
        part_ty, c_ty, stage_ty, st_ty = arr(np_ * 256, np.float32), arr(np_ * 128), arr(k * 32), arr(48)
        flags = [f"-I{config.aie_kernels_dir()}", f"-DKR_K={k}", f"-DKR_LAYERS={L.layers}", f"-DKR_PANELS={L.panels}",
                 f"-DKR_EPS={L.eps:.9g}f"]

        def ext(name, types):
            return _make_extern(name, SRC, types, compile_flags=flags, object_file_name=f"krow_{k}_{tag}.o")

        i32 = np.int32
        kernels = [ext("kv_phase", [st_ty]), ext("kv_in", [obj_ty, x_ty, sc_ty, res_ty, wn_ty, st_ty, i32]),
                   ext("kv_tile", [obj_ty, x_ty, sc_ty, res_ty, part_ty, c_ty, st_ty, i32]),
                   ext("kv_fin", [part_ty, stage_ty, res_ty, wn_ty, st_ty]),
                   ext("kv_out", [x_ty, stage_ty, res_ty, half_ty, st_ty, i32])]

        def make_core(core):
            def core_fn(fin, fout, kphase, kin, ktile, kfin, kout, x, sc, res, wn, sums, c, stage, st):
                kphase(st)
                for _ in range_(st[0]):
                    e = fin.acquire(1)
                    kin(e, x, sc, res, wn, st, core)
                    fin.release(1)
                for _ in range_(st[1]):
                    for _ in range_(st[2]):
                        for _ in range_(st[3]):  # weight objects; in the attention cache objects, as many as the inputs said
                            e = fin.acquire(1)
                            ktile(e, x, sc, res, sums, c, st, core)
                            fin.release(1)
                        kfin(sums, stage, res, wn, st)
                    for _ in range_(st[4]):
                        o = fout.acquire(1)
                        kout(x, stage, res, o, st, core)
                        fout.release(1)
            return core_fn

        prods, conses, workers = [], [], []
        for l in range(LANES):
            col, rows = l // 2, (2, 3) if l % 2 == 0 else (4, 5)
            f = ObjectFifo(obj_ty, name=f"I{l}", depth=4)
            prods.append(f.prod(tile=Tile(col, 0)))
            fw = f.cons().forward(tile=Tile(col, 1), obj_type=obj_ty, name=f"I{l}c", depth=2)
            ins = [fw.cons(), fw.cons()]
            o = ObjectFifo(out_ty, name=f"O{l}", depth=2)
            conses.append(o.cons(tile=Tile(col, 0)))
            halves = o.prod().join([0, k * 16], tile=Tile(col, 1), obj_types=[half_ty, half_ty],
                                   names=[f"O{l}a", f"O{l}b"], depths=[2, 2])
            for hh in range(2):
                bufs = [Buffer(t, name=f"{n}{l}_{hh}") for n, t in
                        (("x", x_ty), ("sc", sc_ty), ("res", res_ty), ("wn", wn_ty), ("sums", part_ty), ("c", c_ty),
                         ("stage", stage_ty))]
                bufs.append(Buffer(st_ty, initial_value=np.zeros(48, dtype=np.int32), name=f"st{l}_{hh}"))
                workers.append(Worker(make_core(2 * l + hh), [ins[hh], halves[hh].prod(), *kernels, *bufs],
                                      tile=Tile(col, rows[hh]), stack_size=0x800, dynamic_objfifo_lowering=True))

        def tap(n, at, sizes, strides):
            return TensorAccessPattern((n,), at, sizes, strides)

        def one(at):             # one object
            return tap(an, at, [1, 1, 33, 64], [0, 0, 64, 1])

        def pairs(at):           # rows of 2048 bf16, two to an object
            return tap(an, at, [1, np_, 33, 64], [0, 2048, 64, 1])

        def rows_out(at, units, stride):  # units of [core][row][32 bf16] -> one line per row, `stride` words apart
            return tap(an, at, [units, 2, k, 16], [32, 16, stride, 1])

        def seq(WA, WB, LM, ACT, ST, T, NB, prods, conses):
            a = L.act

            def weights(i, l, mat):
                b, at = L.weights(i, l, mat)
                n = PANELS[mat] * 8
                return (WA, WB)[b], tap((L.wa_words, L.wb_words)[b], at, [1, n, 33, 64], [0, OBJ, 64, 1])

            def w2_slice(i, l, h):   # 8 objects of each of the 4 panels, 32 apart
                b, at = L.weights(i, l, "w2")
                return (WA, WB)[b], tap((L.wa_words, L.wb_words)[b], at + 8 * h * OBJ, [1, 4, 8 * 33, 64],
                                        [0, 32 * OBJ, 64, 1])

            def group(outs, ins, wait_last_input=False):
                """outs(lane), ins(lane): [(buffer, tap)] in stream order; the outputs are queued first"""
                tg = TaskGroup()
                for l, c in enumerate(conses):
                    for buf, t in outs(l):
                        c.drain(buf, tap=t, wait=True, group=tg)
                for l, p in enumerate(prods):
                    v = ins(l)
                    for j, (buf, t) in enumerate(v):
                        p.fill(buf, tap=t, wait=wait_last_input and j == len(v) - 1, group=tg)
                tg.finish()

            def shares(n):           # the unit with the shares of mean(x^2), into header n
                return lambda l: (ACT, tap(an, L.header(n) + 1024 + 32 * l, [1, 2, k, 16], [0, 16, 256, 1]))

            for i in range(L.layers):
                group(lambda l: [(ACT, rows_out(a["QKV"] + l * 192, 6, QKV_ROW))],
                      lambda l: [(ACT, one(L.header(2 * i)))] + ([(ACT, pairs(a["E"]))] if i == 0 else [])
                      + [(ACT, pairs(a["F"])), weights(i, l, "qkv")])
                kv = i * L.kv_layer
                group(lambda l: [(ACT, tap(an, a["AP"] + l * 128, [4, 2, k, 16], [16, 64, 1024, 1])),
                                 (ST, tap(sn, kv + l * L.tmax * HD + T * HD, [2, 2, k, 16], [16, 32, HD, 1]))],
                      lambda l: [(ACT, one(a["PAR"])),
                                 (ACT, tap(an, a["QKV"] + l * 192, [1, 1, QKV_PAD, 192], [0, 0, QKV_ROW, 1])),
                                 (ST, tap(sn, kv + l * L.tmax * HD, [1, NB, 33, 64], [0, 32 * HD, 64, 1]))])
                s1, s2 = shares(2 * i + 1), shares(2 * i + 2)
                group(lambda l: [(ACT, rows_out(a["O"] + l * 128, 4, 1024)), s1(l)],
                      lambda l: [(ACT, pairs(a["AP"])), weights(i, l, "o")])
                group(lambda l: [(ACT, rows_out(a["M"] + l // 2 * ROWS * 1024 + l % 2 * 512, 16, 1024))],
                      lambda l: [(ACT, one(L.header(2 * i + 1))), (ACT, pairs(a["O"])), weights(i, l, "w13")])
                # the down projection: nothing comes out before the last slice, so the first two slices end with a wait for
                # their weights to be sent (at most 4 transfers per channel are then queued)
                for part in (0, 2):
                    group((lambda l: [(ACT, rows_out(a["F"] + l * 128, 4, 1024)), s2(l)]) if part else lambda l: [],
                          lambda l: [f for h in (part, part + 1)
                                     for f in ((ACT, pairs(a["M"] + h * ROWS * 1024)), w2_slice(i, l, h))],
                          wait_last_input=not part)
            # logits: [row][lane][panel][rows 0-15, 32-47, 16-31, 48-63], what host_work.unpack_logits takes
            n = lm_objects(L.panels)
            group(lambda l: [(ACT, tap(an, a["LOG"] + l * L.panels * 64, [1, 4 * L.panels, k, 16], [0, 16, L.vocab, 1]))],
                  lambda l: [(ACT, one(L.header(2 * L.layers))), (ACT, pairs(a["F"])),
                             (LM, tap(ln, l * n * OBJ, [1, n, 33, 64], [0, OBJ, 64, 1]))])

        rt = Runtime(seq, [arr(n) for n in L.words()] + [T, NB, prods, conses])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return krow


def build(L, k):
    """compile the program for k rows (or find it in the compile cache); no NPU use. Returns IRON's NPUKernel"""
    pc.use_npu1()
    names = ("WA", "WB", "LM", "ACT", "ST")
    tys = {n: np.ndarray[(w,), np.dtype[np.int32]] for n, w in zip(names, L.words())}
    return pc.build(make_design().specialize(**tys, k=k, layout=L.json(), tag=pc.source_tag(__file__, SRC)))


def stream(kernel, k, t):
    return np.array(kernel.instructions(T=t, NB=objects(t, k)), dtype=np.uint32).reshape(-1)


def check_words(L, k, t, words):
    """problems of one instruction stream (none: it may run), and its largest number of queued transfers"""
    if not 0 <= t <= L.tmax - k:
        return [f"position {t} with {k} rows is outside the cache of {L.tmax}"], 0
    bad, info = pc.check_stream(words, [4 * n for n in L.words()])
    taken, given = flow(L, k, objects(t, k))
    bad += pc.require_words(info, "MM2S", taken * OBJ, LANES) + pc.require_words(info, "S2MM", given * k * 32, LANES)
    return bad, info["max_pending"]
