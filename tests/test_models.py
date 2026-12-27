"""ngpu.models on config.json files alone: no weights, no NPU, no compiler"""
import json
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[1] / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
import gen_spec as gs  # noqa: E402
import krow_accept  # noqa: E402

from ngpu import models  # noqa: E402

LLAMA = dict(model_type="llama", hidden_size=2048, intermediate_size=8192, num_hidden_layers=16, num_attention_heads=32,
             num_key_value_heads=8, head_dim=64, vocab_size=128256, hidden_act="silu", rms_norm_eps=1e-5, tie_word_embeddings=True)
GRANITE = dict(model_type="granite", num_hidden_layers=40, vocab_size=49155, embedding_multiplier=12.0, residual_multiplier=0.22,
               logits_scaling=8.0, attention_multiplier=0.015625)


def folder(tmp_path, **cfg):
    """a model folder with Llama 3.2 1B's config.json, changed by cfg"""
    (tmp_path / "config.json").write_text(json.dumps(dict(LLAMA, **cfg)), encoding="utf-8")
    return str(tmp_path)


def krow_layout(model_dir):
    return krow_accept.layout(gs.Plan(gs.Spec(model_dir), gs.Tune(w4=1, w8=1, tmax=4096)))


def test_llama_has_a_krow_layout(tmp_path):
    L = krow_layout(folder(tmp_path))
    assert (L.layers, L.vocab) == (16, 129024)


@pytest.mark.parametrize("cfg, word", [
    (GRANITE, "embedding scale"),
    (dict(vocab_size=151936), "vocabulary"),       # 297 panels a lane, the program counts up to 255
    (dict(torch_dtype="float16"), "bf16"),         # krow_engine reads the embedding rows as bf16
    (dict(dtype="float32"), "bf16"),
])
def test_krow_refuses_what_it_would_run_wrongly(tmp_path, cfg, word):
    with pytest.raises(ValueError, match=word):
        krow_layout(folder(tmp_path, **cfg))


def test_the_engine_has_no_way_around_the_check():
    assert "Layout.of_plan" not in (ENGINE / "krow_engine.py").read_text(encoding="utf-8")


# ---- the selector ----
QWEN3 = dict(model_type="qwen3", num_hidden_layers=28, intermediate_size=6144, num_attention_heads=16, head_dim=128, vocab_size=151936)
LFM2 = dict(model_type="lfm2", block_ff_dim=8192, block_auto_adjust_ff_dim=False,
            layer_types=(["conv"] * 3 + ["full_attention"]) * 4)


def test_choose_llama(tmp_path):
    c = models.choose(folder(tmp_path))
    assert (c.engine, c.k, c.head, c.why) == ("krow", 8, True, ())
    assert c.packed_gb == pytest.approx(0.638, abs=0.005)
    assert c.kv_gb == pytest.approx(0.134, abs=0.001)
    assert c.need_gb == pytest.approx(c.packed_gb + c.kv_gb + 1.8 + 2.5)


def test_choose_granite(tmp_path):
    c = models.choose(folder(tmp_path, **GRANITE))
    assert (c.engine, c.k, c.head) == ("rows2", 2, False)
    assert "embedding scale" in c.why[0]


def test_choose_qwen3(tmp_path):
    c = models.choose(folder(tmp_path, **QWEN3))
    assert (c.engine, c.k, c.head) == ("rows2", 2, False)
    assert c.packed_gb == pytest.approx(0.889, abs=0.005)


QWEN25_05B = dict(model_type="qwen2", hidden_size=896, intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14,
                  num_key_value_heads=2, vocab_size=151936, rms_norm_eps=1e-6)


def test_a_small_model_gets_int8(tmp_path):
    """int4 rounding costs Qwen2.5-0.5B too much (results/int4-quality.md)"""
    c = models.choose(folder(tmp_path, **QWEN25_05B))
    assert (c.engine, c.k, c.weights) == ("rows2", 2, "int8")
    assert c.packed_gb == pytest.approx(0.594, abs=0.005)
    assert any("int4" in w for w in c.why)
    assert "int8 weights" in models.describe(c)


def test_a_small_model_leaves_the_krow_engine(tmp_path):
    c = models.choose(folder(tmp_path, num_hidden_layers=6))  # the k-row engine has int4 programs only
    assert (c.engine, c.weights) == ("rows2", "int8")


@pytest.mark.parametrize("cfg", [{}, QWEN3, GRANITE])
def test_larger_models_keep_int4(tmp_path, cfg):
    assert models.choose(folder(tmp_path, **cfg)).weights == "int4"


def test_choose_conv_model(tmp_path):
    c = models.choose(folder(tmp_path, **LFM2))
    assert (c.engine, c.k, c.head, len(c.why)) == ("plain", 1, False, 2)
    assert any("conv" in w for w in c.why)


def test_a_llama_of_another_depth_gets_no_head(tmp_path):
    c = models.choose(folder(tmp_path, num_hidden_layers=12))
    assert (c.engine, c.head) == ("krow", False)


def test_choose_refuses(tmp_path):
    with pytest.raises(ValueError, match="not supported"):
        models.choose(folder(tmp_path, model_type="qwen3_5"))


def test_choose_names_a_folder_without_config(tmp_path):
    with pytest.raises(ValueError, match="config.json") as e:
        models.choose(str(tmp_path))
    assert str(tmp_path) in str(e.value)


@pytest.mark.parametrize("text", ["{", "[]", '{"model_type": "llama"}'])
def test_choose_refuses_a_broken_config(tmp_path, text):
    (tmp_path / "config.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="config.json"):
        models.choose(str(tmp_path))


def test_main(tmp_path, capsys):
    assert models.main([folder(tmp_path)]) == 0
    assert "krow" in capsys.readouterr().out
    assert models.main([folder(tmp_path, model_type="qwen3_5")]) == 2
    assert "not supported" in capsys.readouterr().out


def test_eos_ids(tmp_path):
    d = folder(tmp_path, eos_token_id=5)
    assert models.eos_ids(d) == {5}  # not every model has a generation_config.json
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [5, 7]}', encoding="utf-8")
    assert models.eos_ids(d) == {5, 7}


def test_model_path(tmp_path):
    assert models.model_path("llama-3.2-1b-instruct") == models.os.path.join(models.ROOT, "models", "llama-3.2-1b-instruct")
    assert models.model_path(str(tmp_path)) == str(tmp_path)
    assert models.model_path("gone") == models.os.path.join(models.ROOT, "models", "gone")
