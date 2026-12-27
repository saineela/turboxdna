"""engine/qwen35/ref.py against transformers' Qwen3_5ForCausalLM on a small random model, and the rollback of the
recurrent state. The weights go through the same renaming and reordering as llama.cpp's converter applies."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "qwen35"))
import ref  # noqa: E402

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

KH, VH, D = 2, 4, 8  # key heads, value heads, head size of the small model's GDN layers


def tiled(a, axis, head):
    """Value heads from grouped (by key head) to tiled order along axis, as the converter does."""
    a = np.moveaxis(a, axis, 0)
    b = a.reshape(KH, VH // KH, head, *a.shape[1:]).swapaxes(0, 1).reshape(a.shape)
    return np.moveaxis(b, 0, axis)


def to_file_names(sd, n_layer, reorder):
    r = (lambda a, axis, head: tiled(a, axis, head)) if reorder else (lambda a, axis, head: a)
    g = lambda k: sd[k].detach().float().numpy()
    t = {"token_embd.weight": g("model.embed_tokens.weight"), "output_norm.weight": 1 + g("model.norm.weight")}
    for i in range(n_layer):
        s, p = f"model.layers.{i}.", f"blk.{i}."
        t[p + "attn_norm.weight"] = 1 + g(s + "input_layernorm.weight")
        t[p + "post_attention_norm.weight"] = 1 + g(s + "post_attention_layernorm.weight")
        for a, b in (("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")):
            t[p + b + ".weight"] = g(s + f"mlp.{a}.weight")
        if s + "linear_attn.A_log" in sd:
            l, qk = s + "linear_attn.", 2 * KH * D
            w = g(l + "in_proj_qkv.weight")
            t[p + "attn_qkv.weight"] = np.concatenate([w[:qk], r(w[qk:], 0, D)])
            t[p + "attn_gate.weight"] = r(g(l + "in_proj_z.weight"), 0, D)
            t[p + "ssm_beta.weight"] = r(g(l + "in_proj_b.weight"), 0, 1)
            t[p + "ssm_alpha.weight"] = r(g(l + "in_proj_a.weight"), 0, 1)
            c = g(l + "conv1d.weight")[:, 0, :]
            t[p + "ssm_conv1d.weight"] = np.concatenate([c[:qk], r(c[qk:], 0, D)])
            t[p + "ssm_dt.bias"] = r(g(l + "dt_bias"), 0, 1)
            t[p + "ssm_a"] = r(-np.exp(g(l + "A_log")), 0, 1)
            t[p + "ssm_norm.weight"] = g(l + "norm.weight")
            t[p + "ssm_out.weight"] = r(g(l + "out_proj.weight"), 1, D)
        else:
            l = s + "self_attn."
            for a, b in (("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")):
                t[p + b + ".weight"] = g(l + a + ".weight")
            t[p + "attn_q_norm.weight"] = 1 + g(l + "q_norm.weight")
            t[p + "attn_k_norm.weight"] = 1 + g(l + "k_norm.weight")
    return t


@pytest.fixture(scope="module")
def small():
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    torch.manual_seed(0)
    types = ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] + ["full_attention"]
    hf = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=48, intermediate_size=80, num_hidden_layers=len(types), layer_types=types,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_conv_kernel_dim=4, linear_key_head_dim=D,
        linear_value_head_dim=D, linear_num_key_heads=KH, linear_num_value_heads=VH, rms_norm_eps=1e-6,
        rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25,
                             mrope_interleaved=True, mrope_section=[1, 1, 0]),
        tie_word_embeddings=True, mtp_num_hidden_layers=0)
    m = Qwen3_5ForCausalLM(hf).eval()
    with torch.no_grad():
        for name, p in m.named_parameters():  # every parameter random, so that no term can hide behind a 0 or a 1
            p.copy_(torch.randn_like(p) * (0.3 if p.ndim == 1 else 1.5 / p.shape[-1] ** 0.5))
    sd = m.state_dict()

    def make(reorder):
        cfg = ref.Config(n_layer=len(types), n_embd=48, n_ff=80, n_head=4, n_head_kv=2, head_dim=16, rope_dim=4,
                         rope_theta=1e7, eps=1e-6, conv_kernel=4, gdn_dim=D, gdn_k_heads=KH, gdn_v_heads=VH,
                         linear=[t == "linear_attention" for t in types], v_tiled=reorder, eos=-1)
        return ref.Model(cfg, ref.DictWeights(to_file_names(sd, len(types), reorder)))

    return m, make


TOKENS = [5, 17, 3, 90, 41, 41, 8, 2, 66, 30, 12, 5, 77]


def hf_logits(m, tokens):
    with torch.no_grad():
        return m(input_ids=torch.tensor([tokens])).logits[0].numpy()


def close(a, b, tol=2e-4):
    return np.abs(a - b).max() <= tol * max(1.0, np.abs(b).max())


@pytest.mark.parametrize("reorder", [True, False])
def test_logits_equal_transformers(small, reorder):
    m, make = small
    want = hf_logits(m, TOKENS)
    model = make(reorder)
    got = model.forward(TOKENS, model.new_state(), last_only=False)
    assert got.shape == want.shape
    assert close(got, want), np.abs(got - want).max()
    assert (got.argmax(-1) == want.argmax(-1)).all()


def test_the_test_can_fail(small):
    """With the value heads in the wrong order the logits are far off: the comparison is not vacuous."""
    m, make = small
    model = make(True)
    model.c.v_tiled = False
    assert not close(model.forward(TOKENS, model.new_state(), last_only=False), hf_logits(m, TOKENS), tol=1e-2)


def test_token_by_token_equals_one_pass(small):
    m, make = small
    model = make(True)
    st, rows = model.new_state(), []
    for t in TOKENS:
        rows.append(model.forward([t], st)[0])
        st.commit()
    assert close(np.array(rows), hf_logits(m, TOKENS))


def test_rollback_is_bit_exact(small):
    """Tokens that are dropped leave no trace: state and next logits equal a run that never saw them."""
    _, make = small
    model = make(True)
    a, b = model.new_state(), model.new_state()
    for st in (a, b):
        model.forward(TOKENS[:5], st)
        st.commit()
        model.forward([TOKENS[5]], st)
    model.forward(TOKENS[6:9], a)          # three more pending tokens on a ...
    a.commit(1)                            # ... dropped again: only TOKENS[5] is kept
    b.commit()
    assert a.pos == b.pos == 6
    for i in a.S:
        assert np.array_equal(a.S[i], b.S[i]) and np.array_equal(a.conv[i], b.conv[i]) and not a.log[i]
    for i in a.k:
        assert np.array_equal(a.k[i], b.k[i]) and np.array_equal(a.v[i], b.v[i])
    assert np.array_equal(model.forward([9], a), model.forward([9], b))


def test_commit_refuses_more_than_is_pending(small):
    _, make = small
    model = make(True)
    st = model.new_state()
    model.forward([1, 2], st)
    with pytest.raises(ValueError):
        st.commit(3)


def test_speculative_generation_equals_plain(small):
    _, make = small
    model = make(True)
    plain, n_plain = ref.generate(model, model.new_state(), TOKENS[:4], 24)
    # drafts: the true continuation, cut or spoiled now and then, so that passes keep 0, some or all of them
    def verify(out):
        d = plain[len(out):len(out) + 3]
        return d if len(out) % 3 else [x + (j == 1) for j, x in enumerate(d)]
    spec, n_spec = ref.generate(model, model.new_state(), TOKENS[:4], 24, verify)
    assert spec == plain
    assert n_spec < n_plain
