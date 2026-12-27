"""Which models the k-row engine takes: layout(PL) refuses what it would run wrongly, then gives krow_design's layout.

Not in krow_design.Layout.of_plan because that file's bytes are part of the compiled programs' cache key: an edit there rebuilds them."""
from krow_design import Layout


def layout(PL):
    """krow_design.Layout for gen_spec.Plan PL. ValueError with the reason when the k-row engine does not take the model"""
    s = PL.spec
    if s.embed_scale != 1.0:
        raise ValueError(f"the k-row engine does not apply an embedding scale (x{s.embed_scale:g}) yet")
    dtype = s.c.get("dtype") or s.c.get("torch_dtype") or s.cfg.get("dtype") or s.cfg.get("torch_dtype")
    if dtype not in (None, "bfloat16"):
        raise ValueError(f"the k-row engine reads bf16 embeddings only (the checkpoint is {dtype})")
    if PL.P_LM[0] > 255:
        raise ValueError(f"the k-row engine's vocabulary limit is 130560 tokens (the model has {s.V})")
    if PL.tune.tmax % 32:
        raise ValueError(f"the k-row engine needs tmax in steps of 32, got {PL.tune.tmax}")
    return Layout.of_plan(PL)
