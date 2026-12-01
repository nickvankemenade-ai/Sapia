"""Preflight for --tpu-jax on a CPU machine (e.g. a Kaggle CPU notebook, which has no queue).

Compiles the per-device gradient program of the real config without allocating it, and prints
how much temporary memory XLA plans for it, with the old (stored scores) and the new
(checkpointed) XLA attention, for every phase shape. CPU and TPU compilers lay memory out
differently, so treat the numbers as estimates; the difference between the two attentions is
the point. Usage:

    python -m sapia.preflight_jax --config configs/sapia.yaml --devices 8
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sapia.yaml")
    p.add_argument("--devices", type=int, default=8, help="TPU chips the run will use")
    p.add_argument("--hbm_gb", type=float, default=15.75, help="usable HBM per chip (v5e: 15.75)")
    args = p.parse_args()

    import jax
    import jax.numpy as jnp

    from . import jax_model as jm
    from .config import build_config
    from .train_tpu import plan_tpu_batch

    cfg = build_config(config_path=args.config)
    mc = cfg.model
    n = args.devices
    plan = plan_tpu_batch(cfg, n)
    dtype = jnp.bfloat16
    import math

    import torch

    from .model import GPT

    with torch.device("meta"):                     # shapes only: nothing is allocated
        sd = GPT(mc).state_dict()
    shapes = {}
    for key in jm.param_keys(mc):
        if key.startswith("blocks."):
            shapes[key] = (mc.n_layer, *sd[f"blocks.0.{jm.BLOCK_PARAMS[key]}"].shape)
        else:
            shapes[key] = tuple(sd[jm.TOP_PARAMS[key]].shape)
    # zero2 / dp: every device holds bf16 copies of the hidden matrices, f32 for the rest.
    cp = {k: jax.ShapeDtypeStruct(s, dtype if k in jm.HIDDEN else jnp.float32) for k, s in shapes.items()}
    gib = 1024 ** 3
    weights = sum(v.size * v.dtype.itemsize for v in cp.values()) / gib
    n_params = sum(math.prod(s) for s in shapes.values())
    # Sharded state per device: f32 params, optimizer state (<= 2 f32 per param), f32 grad accumulator.
    state = n_params * 4 * 4 / n / gib
    print(f"{n_params:,} parameters | {n} devices | remat {cfg.tpu_remat} | gathered weights {weights:.2f} GiB, "
          f"sharded params+optimizer+grads <= {state:.2f} GiB per device")

    plain = lambda q, k, v: jax.nn.dot_product_attention(q, k, v, is_causal=True)
    for ph in ("main", "anneal"):
        b, t = plan["seqs"][ph] // n, plan["ctx"][ph]
        toks = jax.ShapeDtypeStruct((b, t + 1), jnp.int32)
        for name, attn in (("stored scores (old)", plain), ("checkpointed (new)", jm.xla_attention)):
            fn = jax.jit(jax.value_and_grad(lambda pp, tt: jm.forward_loss(pp, tt, mc, attn, dtype, cfg.tpu_remat),
                                            has_aux=True))
            mem = fn.lower(cp, toks).compile().memory_analysis()
            temp = mem.temp_size_in_bytes / gib if mem is not None else float("nan")
            total = temp + weights + state
            verdict = "fits" if total < args.hbm_gb * 0.9 else "TIGHT" if total < args.hbm_gb else "DOES NOT FIT"
            print(f"  {ph:6s} {b} x {t:5d} | {name:20s} | temp {temp:6.2f} GiB | estimated total {total:6.2f} "
                  f"of {args.hbm_gb} GiB -> {verdict}")


if __name__ == "__main__":
    main()
