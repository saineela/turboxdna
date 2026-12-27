<p align="center"><img src="assets/turboxdna-banner.png" alt="TurboXDNA: fast LLM inference on the AMD Ryzen AI Phoenix NPU (XDNA1)" width="800"></p>

<p align="center"><b>Local LLM inference on the first-generation AMD Ryzen AI NPU, with hand-written AI Engine kernels and 8-token speculative verification.</b></p>

TurboXDNA runs **Llama 3.2 1B Instruct** (int4) on an **AMD XDNA1 "Phoenix" NPU** under Windows 11. Up to eight token
rows are verified in a single pass over the weights, on 16 AIE2 cores, with drafts from prompt lookup and an EAGLE-3 head
on the CPU. No GPU is used.

## Performance

Ryzen 5 240 laptop, one 16 GB DDR5-5600 module, default NPU power mode. Decode tokens/s; prompt processing is not counted.

| Workload | TurboXDNA | Upstream engine, plain | Upstream engine, speculative |
|---|---:|---:|---:|
| Text editing | **127.0** | 35.5 | 51.4 |
| Repeating / quoting | **289.0** | 28.5 | 55.9 |
| Open chat | **67.3** | 34.0 | 33.6 |

How to read this:

- Speculative decoding depends on how predictable the text is. The 245 tok/s figure is for repetition, not general chat.
- TurboXDNA figures are medians of 3 runs over 5 prompts each. Single prompts vary: one edit prompt ran at 91.9 tok/s, another at 205.8.
- The upstream figures were measured on the same laptop under heavier CPU load, so the gap is somewhat overstated.
- Package power during edit decoding was about 19 to 24 W (whole APU, not the NPU alone).
- Raw data: [`results/perf150.md`](results/perf150.md), [`results/v1.md`](results/v1.md) (upstream comparison) and
  `results/bench-baseline-*.json`.

## How it works

```mermaid
flowchart LR
  P[prompt and history] --> D["Draft on CPU<br/>prompt lookup + EAGLE-3"]
  D -->|"up to 7 guesses + 1 token"| N["NPU: 16 AIE2 cores<br/>one pass over the weights"]
  N -->|"8 rows of logits"| A{"Accept loop<br/>greedy match"}
  A -->|accepted tokens| P
  N -->|final hidden states| D
```

| Technique | What it does |
|---|---|
| **k-row decode** (k = 1, 2, 4, 8) | One core program streams each weight matrix once for k tokens that share one causal KV cache |
| **Bit-exact across k** | A row's result does not depend on k or on its position in the pass (`tests/test_verify_k.py`) |
| **Residual and RMSNorm in the cores** | Each core keeps the residual of its 128 channels, so no extra pass over the whole vector is needed |
| **2-bit LM head screen** | A coarse pass over the vocabulary, then exact rescoring of the top 64 candidates |
| **EAGLE-3 draft head** | One transformer layer, int4, AVX-512, fed by the NPU's final hidden states |
| **Tight fit** | The 8-row core program uses 16,240 of the 16,384 bytes of program memory |

To our knowledge, no other public project does 8-token verification on XDNA1 (searched December 2026, not exhaustively).
The individual ideas have prior art; see [Credits](#credits).

## Desktop app

A native Win32 C++ chat window with streaming output, live tokens/s, Stop and New chat:

    gui\build.cmd          (once, needs Visual Studio's C++ tools)
    gui\turboxdna.exe

## Command line

    scripts\py.cmd -m ngpu.chat                                                     interactive chat
    scripts\py.cmd -m ngpu.bench --engine ours --verify-k 8 --drafter eagle3        benchmark

In chat, `/reset` starts a new conversation and `/exit` ends. Options: `--max-new N`, `--head-threads 1..4`.
`scripts\py.cmd -m ngpu.models FOLDER` reports which engine fits another model folder. No other model has been run on
the NPU through it yet.

## Requirements and setup

- AMD Ryzen AI laptop with an **XDNA1 (Phoenix)** NPU. Only one machine has been tested.
- Windows 11, the AMD NPU driver with XRT (developed on 2.21), Visual Studio 2022 C++ tools.
- [mlir-aie / IRON](https://github.com/Xilinx/mlir-aie) with llvm-aie (Peano) in `tools\mlir-aie` (developed on `a1fd967`).
  [Upstream's setup guide](https://github.com/barbatos-maker/phoenix-npu-llm) covers this.
- Python packages in that environment: `torch`, `transformers`, `safetensors`, `numpy`, `ml_dtypes`.
- `scripts\env.example.cmd` copied to `scripts\env.cmd`. Project paths are worked out from the file's location; only the
  Visual Studio path in it may need changing.
- 5 GB of free RAM at the start, and the NPU to itself.

Then fetch the model and build the draft head's input map (CPU only, about half an hour, about 3 GB of temporary files):

    scripts\py.cmd engine\model_download.py llama-3.2-1b-instruct
    scripts\py.cmd -m ngpu.head_fit all

The second command downloads the [EAGLE-3 head](https://huggingface.co/ViezeVingertjes/Llama-3.2-1B-Instruct-EAGLE3)
(checked by SHA-256) and three public prompt files, then fits the map. `cache\draft-eval` can be deleted afterwards.
The NPU weight pack is made automatically on first load.

The full setup has not yet been tried on a second machine.

## Limits

- **Quantization quality:** int4 weights trade accuracy for speed. The upstream project measured this recipe's top token
  matching full precision only 62% of the time (int8: 98%). "Identical output" in our results means identical to our own
  one-row decoding.
- Greedy decoding only; no temperature or sampling.
- One model: Llama 3.2 1B Instruct.
- Conversation and answer together: 4096 tokens.

## Safety

Programs pass a static check before they are loaded, every run has a timeout, and after an NPU fault the engine refuses
further runs. Exit codes:

| code | meaning |
|---|---|
| 0 | done |
| 1 | wrong data or a failed static check |
| 2 | setup: something is missing, or the NPU is in use |
| 3 | not enough free RAM |
| 4 | opening the NPU failed or a run did not complete: stop and report, do not retry |

## License

[Apache-2.0 with LLVM exceptions](LICENSE), the same as mlir-aie and the engine this builds on. Third-party notes:
[`engine/NOTICE.md`](engine/NOTICE.md).

## Repository layout

| Folder | Contents |
|---|---|
| `engine/` | NPU engine: AIE kernels, designs and host code |
| `ngpu/` | Drafting, accept loop, benchmarks, chat, app backend |
| `gui/` | The C++ window |
| `kernels/` | Single-purpose probe kernels used to measure the hardware |
| `results/`, `docs/` | Measurements and research notes |

## Credits

Built on [**phoenix-npu-llm**](https://github.com/barbatos-maker/phoenix-npu-llm), which first brought this model to this
NPU for us, with [mlir-aie](https://github.com/Xilinx/mlir-aie) from AMD. The int16-to-two-int8 activation split comes
from [deb0ro/xdna1-llm](https://github.com/deb0ro/xdna1-llm). EAGLE-3 is by the EAGLE authors. Details and licenses:
[`engine/NOTICE.md`](engine/NOTICE.md).

Most of the code and the design suggestions were written by **Claude** (Anthropic's AI model, in Claude Code), directed by
[saineela](https://github.com/saineela).

Built with Llama. Model weights are not included and keep their own license (Llama 3.2 Community License).

TurboXDNA is an independent project, not affiliated with or endorsed by AMD. AMD, Ryzen and XDNA are AMD's trademarks.

---

<sub>Keywords: AMD Ryzen AI NPU LLM, XDNA1, Phoenix, Hawk Point, AI Engine AIE2 kernels, mlir-aie, IRON, XRT, local LLM
inference on Windows, Llama 3.2, int4 quantization, speculative decoding, EAGLE-3, prompt lookup decoding, edge AI.</sub>
