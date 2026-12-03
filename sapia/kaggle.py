"""Kaggle helpers: one-command training sessions, joining the data, finding the last checkpoint.

    python -m sapia.kaggle train --hours 8                     # a whole training session (see below)
    python -m sapia.kaggle check                               # the same, on a CPU notebook, without training
    python -m sapia.kaggle merge --out /tmp/sapia-mix          # joins every attached sapia-mix
    python -m sapia.kaggle latest                              # prints the newest checkpoint folder

``train`` is everything a session needs, so the notebook is the same two lines every time:
read the Kaggle secrets, install what the TPU image lacks, join the attached data, find the
newest checkpoint (this notebook's own previous output, fetched with the Kaggle API, or any
attached input), and train with Sapia's fixed settings until ``--hours`` are used. It refuses
to start from zero when it cannot tell whether earlier progress exists.

``merge`` looks for ``mix.json`` files under ``/kaggle/input`` (each prep notebook output
holds one) and writes one combined ``mix.json`` whose source entries point (absolute paths)
into the read-only inputs, so nothing is copied, and the merged
directory lives outside ``/kaggle/working`` so it never counts towards the 20 GB output.

``latest`` finds the checkpoint with the highest step among the attached inputs (the
previous session's output) for ``--resume``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from .checkpoint import list_checkpoints
from .sources import PHASES

INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT_ROOT", "/kaggle/input"))
WORK_ROOT = Path(os.environ.get("KAGGLE_WORKING_ROOT", "/kaggle/working"))
REPO_ROOT = Path(__file__).resolve().parents[1]
KERNEL = "nickvankemenade/sapia-train"      # this training notebook: its last output holds the checkpoint
SECRETS = ("SAPIA_NTFY_TOPIC", "HF_TOKEN", "WANDB_API_KEY", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")
POINTER = "session.json"                     # written at the start of each session: where it resumed from
# Sapia's fixed training settings for every Kaggle session.
TRAIN_ARGS = ["--config", "configs/sapia.yaml", "--max_tokens", "16e9", "--keep_last", "1", "--save_best", "false",
              "--ckpt_minutes", "45"]


def find_mixes(root: Path = INPUT_ROOT) -> list[Path]:
    """Every directory under ``root`` that contains a mix.json (depth-limited search)."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        depth = len(Path(dirpath).relative_to(root).parts)
        if "mix.json" in filenames:
            found.append(Path(dirpath))
            dirnames[:] = []
        elif depth >= 4:
            dirnames[:] = []
    return sorted(found)


def merge_mixes(mix_dirs: list[Path], out_dir: Path, log=print) -> dict:
    """Link each source's prepared folder from whichever input has it; write a combined mix.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mixes = [(d, json.loads((d / "mix.json").read_text(encoding="utf-8"))) for d in mix_dirs]
    if not mixes:
        raise FileNotFoundError("no mix.json found in the inputs; attach the prep notebooks' outputs")
    base = mixes[0][1]
    merged = {"version": base.get("version", 1), "total_tokens": base["total_tokens"],
              "anneal_fraction": base["anneal_fraction"], "tokenizer": base["tokenizer"], "phases": {}}
    missing = []
    for phase, specs in PHASES.items():
        entries = []
        for spec in specs:
            best = None
            for d, mix in mixes:
                for src in mix.get("phases", {}).get(phase, {}).get("sources", []):
                    if src["name"] == spec.name and (d / src["dir"] / "manifest.json").exists() and src["train_tokens"]:
                        if best is None or src["train_tokens"] > best[1]["train_tokens"]:
                            best = (d, src)
            if best is None:
                missing.append(f"{phase}/{spec.name}")
                continue
            d, src = best
            # An absolute "dir" points straight into the read-only input (Path(mix) / abs == abs).
            entries.append({**src, "dir": str((d / src["dir"]).resolve())})
            log(f"[merge] {phase}/{spec.name}: {src['train_tokens']:,} tokens from {d}")
        if entries:                 # a phase with no prepared data is left out (training then skips it)
            merged["phases"][phase] = {"tokens": base["phases"].get(phase, {}).get("tokens", 0), "sources": entries}
        else:
            log(f"[merge] WARNING: no data for the {phase} phase yet; attach it before training reaches that phase")
    if "main" not in merged["phases"]:
        raise FileNotFoundError("no main-phase data in the inputs")
    (out_dir / "mix.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    if missing:
        log(f"[merge] WARNING: not prepared in any input: {', '.join(missing)} (their share goes to the others)")
    return merged


def latest_checkpoint(root: Path = INPUT_ROOT) -> Optional[Path]:
    """The checkpoints folder (anywhere under ``root``) holding the highest step."""
    best: Optional[tuple[int, Path]] = None
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        if Path(dirpath).name == "checkpoints":
            ckpts = list_checkpoints(dirpath)
            if ckpts and (best is None or ckpts[-1][0] > best[0]):
                best = (ckpts[-1][0], Path(dirpath))
            dirnames[:] = []
        elif "mix.json" in os.listdir(dirpath):
            dirnames[:] = []                      # don't walk through gigabytes of shards
    return best[1] if best else None


# ----------------------------------------------------------------------------- one-command session

def load_secrets(log=print) -> list[str]:
    """Copy the notebook's Kaggle secrets into the environment (those not ticked are skipped)."""
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception as exc:  # noqa: BLE001 - not on Kaggle, or the module is missing
        client = None
        log(f"[kaggle] cannot read Kaggle secrets here ({type(exc).__name__}: {exc}); using the environment only")
    found = []
    for name in SECRETS:
        if not os.environ.get(name) and client is not None:
            try:
                value = client.get_secret(name)
            except Exception:  # noqa: BLE001 - not attached to this notebook
                value = None
            if value:
                os.environ[name] = value.strip()
        if os.environ.get(name):
            found.append(name)
    log(f"[kaggle] secrets: {', '.join(found) if found else 'none'}")
    token = os.environ.get("KAGGLE_API_TOKEN", "")
    if token:      # only the public prefix and the length, never the token itself
        log(f"[kaggle] KAGGLE_API_TOKEN: {token[:5]}... ({len(token)} characters)")
    return found


# Compiles a tiny Pallas flash-attention call. Pallas refuses a libtpu that is more than a month
# older than jaxlib, which happens when an image upgrades jax without its matching libtpu.
_PALLAS_PROBE = """
import jax, jax.numpy as jnp
from jax.experimental.pallas.ops.tpu.flash_attention import flash_attention
q = jnp.zeros((1, 1, 128, 128), jnp.bfloat16)
jax.jit(lambda a: flash_attention(a, a, a, causal=True)).lower(q).compile()
"""


def _ensure_pallas(pip: list, log=print) -> None:
    """Make the Pallas flash kernel usable: reinstall the libtpu pinned by this jax version if needed."""
    def probe() -> tuple[bool, str, bool]:
        r = subprocess.run([sys.executable, "-c", _PALLAS_PROBE], capture_output=True, text=True)
        text = r.stdout + r.stderr
        errors = [ln.strip() for ln in text.splitlines() if "Error" in ln]
        return r.returncode == 0, (errors[-1] if errors else text.strip()[-300:])[:300], "libtpu version" in text

    ok, why, stale_libtpu = probe()
    if ok:
        return
    if not stale_libtpu:
        log(f"[kaggle] Pallas flash attention unavailable ({why}); training will use XLA attention")
        return
    if os.environ.get("TPU_LIBRARY_PATH"):
        log(f"[kaggle] note: TPU_LIBRARY_PATH={os.environ['TPU_LIBRARY_PATH']} overrides the pip libtpu")
    version = subprocess.run([sys.executable, "-c", "import jax; print(jax.__version__)"],
                             capture_output=True, text=True).stdout.strip()
    try:
        from importlib.metadata import version as dist_version
        old_libtpu = dist_version("libtpu")
    except Exception:  # noqa: BLE001 - libtpu installed some other way
        old_libtpu = None
    log(f"[kaggle] libtpu {old_libtpu or '(not from pip)'} is too old for Pallas with jax {version}; "
        "installing the matching libtpu ...")
    r = subprocess.run(pip + [f"jax[tpu]=={version}", "-f",
                              "https://storage.googleapis.com/jax-releases/libtpu_releases.html"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log(f"[kaggle] libtpu install failed ({(r.stdout + r.stderr).strip()[-300:]}); using XLA attention")
        return
    tpu_ok = subprocess.run([sys.executable, "-c", "import jax; assert jax.devices()[0].platform == 'tpu'"],
                            capture_output=True).returncode == 0
    if not tpu_ok:                       # never leave the session worse off than it started
        log("[kaggle] the new libtpu cannot see the TPU; restoring the previous one, using XLA attention")
        if old_libtpu:
            subprocess.run(pip + [f"libtpu=={old_libtpu}", "-f",
                                  "https://storage.googleapis.com/jax-releases/libtpu_releases.html"])
        return
    ok, why, _ = probe()
    log("[kaggle] Pallas flash attention works now" if ok
        else f"[kaggle] Pallas still unavailable ({why}); training will use XLA attention")


_TPU_PROBE = "import jax; assert jax.devices()[0].platform == 'tpu'"


def _tpu_flags_ok(log=print) -> bool:
    """Does libtpu start with Sapia's performance flags? (An unknown flag makes it abort.)"""
    from .train_jax import TPU_PERF_FLAGS

    env = dict(os.environ, LIBTPU_INIT_ARGS=(os.environ.get("LIBTPU_INIT_ARGS", "") + " " + TPU_PERF_FLAGS).strip())
    try:
        with_flags = subprocess.run([sys.executable, "-c", _TPU_PROBE], env=env, capture_output=True,
                                    timeout=900).returncode == 0
    except subprocess.TimeoutExpired:
        with_flags = False
    if not with_flags:
        log("[kaggle] libtpu does not start with the TPU performance flags; training without them")
    return with_flags


def ensure_packages(backend: str, log=print) -> list[str]:
    """Install what this image lacks; returns training options the TPU needs (e.g. no perf flags).
    Each TPU check runs in a child process, so it frees the TPU again."""
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    options: list[str] = []
    if backend == "tpu-jax":
        probe = subprocess.run([sys.executable, "-c", "import jax; assert jax.devices()[0].platform == 'tpu'"],
                               capture_output=True)
        if probe.returncode != 0:
            log("[kaggle] installing jax[tpu] ...")
            subprocess.run(pip + ["-U", "jax[tpu]", "-f",
                                  "https://storage.googleapis.com/jax-releases/libtpu_releases.html"], check=True)
        _ensure_pallas(pip, log)
        if not _tpu_flags_ok(log):
            options += ["--tpu_xla_flags", "false"]
    elif backend == "tpu" and importlib.util.find_spec("torch_xla") is None:
        log("[kaggle] installing torch_xla ...")
        subprocess.run(pip + ["torch~=2.6.0", "torch_xla[tpu]~=2.6.0", "-f",
                              "https://storage.googleapis.com/libtpu-releases/index.html"], check=True)
    if importlib.util.find_spec("torch") is None:
        log("[kaggle] installing PyTorch (CPU, for checkpoints) ...")
        subprocess.run(pip + ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    if os.environ.get("KAGGLE_API_TOKEN"):        # new-style tokens (KGAT_...) need a recent kaggle client
        subprocess.run(pip + ["-U", "kaggle"], check=True)
    for module, package in (("yaml", "pyyaml"), ("tokenizers", "tokenizers"), ("kaggle", "kaggle")):
        if importlib.util.find_spec(module) is None:
            subprocess.run(pip + [package], check=True)
    return options


def fetch_previous_output(kernel: str, dest: Path, log=print) -> Optional[bool]:
    """Download the latest output of ``kernel`` into ``dest`` with the Kaggle API.

    Returns None without API credentials, True when downloaded (possibly empty: no earlier
    session), and raises when the download fails for another reason.
    """
    if not (os.environ.get("KAGGLE_API_TOKEN") or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))):
        return None
    dest.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("kaggle")
    cmd = ([exe] if exe else [sys.executable, "-m", "kaggle"]) + ["kernels", "output", kernel, "-p", str(dest)]
    log(f"[kaggle] fetching the previous output of {kernel} ...")
    r = subprocess.run(cmd, capture_output=True, text=True, env=api_env())
    text = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        if "404" in text or "not found" in text.lower():
            log("[kaggle] no earlier output of this notebook (first session)")
            return True
        raise RuntimeError(f"could not fetch the previous output of {kernel}: {text[-500:]}")
    return True


def api_env() -> dict:
    """Environment for the kaggle CLI.

    Inside a notebook the client (kagglesdk) first takes the notebook's own runtime token
    (``KAGGLE_API_V1_TOKEN``, because ``KAGGLE_KERNEL_RUN_TYPE`` is set), which cannot read
    notebook outputs; when that token is rejected it gives up without ever trying
    ``KAGGLE_API_TOKEN``. Hiding the notebook markers makes it use our token.
    """
    env = dict(os.environ)
    for name in ("KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_API_V1_TOKEN"):
        env.pop(name, None)
    return env


def find_resume_point(roots: list[Path]) -> tuple[Optional[Path], int]:
    """(checkpoints folder with the highest step among ``roots``, that step), or (None, 0)."""
    best: tuple[Optional[Path], int] = (None, 0)
    for root in roots:
        found = latest_checkpoint(root) if root.exists() else None
        if found is not None:
            step = list_checkpoints(found)[-1][0]
            if step > best[1]:
                best = (found, step)
    return best


def expected_step(roots: list[Path]) -> int:
    """The step the last session started from (its pointer file), even if it saved nothing."""
    step = 0
    for root in roots:
        if root.exists():
            for f in root.rglob(POINTER):
                try:
                    step = max(step, int(json.loads(f.read_text(encoding="utf-8")).get("resumed_step", 0)))
                except (OSError, ValueError):
                    pass
    return step


SMOKE = r"""
import json, sys
from sapia.config import build_config
from sapia.train_jax import train_jax
data_dir, out_dir = sys.argv[1], sys.argv[2]
model = dict(n_layer=2, n_head=2, n_kv_head=1, d_model=64, mlp_hidden=128, block_size=64)
over = dict(model=model, data_dir=data_dir, out_dir=out_dir, backend="tpu-jax", main_block_size=32,
            tpu_tokens_per_chip=128, target_tokens_per_step=2048, max_tokens=2048 * 6, warmup_tokens=2048,
            eval_interval=3, eval_tokens=64 * 8, log_interval=1, ckpt_interval=3, ckpt_minutes=0.0,
            notify_minutes=0.0, wandb=False)
cfg = build_config(config_path="configs/sapia.yaml", overrides=over)
a = train_jax(cfg, _allow_cpu=True, _stop_after_steps=4)
cfg = build_config(config_path="configs/sapia.yaml", overrides=dict(over, resume=out_dir))
b = train_jax(cfg, _allow_cpu=True)
print("SMOKE", json.dumps({"first": a["step"], "status": b["status"], "step": b["step"]}))
"""


def smoke_test(data_dir: Path, log=print, out: Optional[Path] = None) -> bool:
    """A tiny model through the real JAX training code on 8 simulated CPU devices, with the real
    data: stop after 4 steps, resume, finish (crossing into the anneal phase). Catches version
    and code problems before a TPU session is spent on them."""
    out = out or Path("/tmp/sapia-smoke")
    shutil.rmtree(out, ignore_errors=True)
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=8",
               PYTHONPATH=os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])))
    env.pop("SAPIA_NTFY_TOPIC", None)
    log("[check] tiny JAX training run on 8 simulated devices (a few minutes) ...")
    r = subprocess.run([sys.executable, "-c", SMOKE, str(data_dir), str(out)], cwd=REPO_ROOT, env=env,
                       capture_output=True, text=True)
    line = next((x for x in r.stdout.splitlines() if x.startswith("SMOKE ")), None)
    if r.returncode != 0 or line is None:
        log("[check] FAILED: the JAX training code does not run here:\n" + (r.stdout + r.stderr)[-4000:])
        return False
    res = json.loads(line[6:])
    ok = res == {"first": 4, "status": "complete", "step": 6}
    log(f"[check] {'OK' if ok else 'FAILED'}: tiny run stopped at step {res['first']}, resumed and ended "
        f"{res['status']} at step {res['step']}")
    return ok


def run_session(hours: float, backend: str = "tpu-jax", kernel: str = KERNEL, fresh: bool = False,
                extra: Optional[list[str]] = None, log=print, check: bool = False) -> int:
    """One training session; with ``check`` everything except the training (for a CPU notebook)."""
    load_secrets(log)
    if check:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "kaggle"], check=True)
        if importlib.util.find_spec("jax") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "jax"], check=True)
    needed: list[str] = []
    if not check:
        needed = ensure_packages(backend, log) or []
    data_dir = Path("/tmp/sapia-mix")
    merge_mixes(find_mixes(INPUT_ROOT), data_dir, log=log)
    out_dir = WORK_ROOT / "run"
    prev = Path("/tmp/sapia-previous")
    try:
        fetched = fetch_previous_output(kernel, prev, log)
    except RuntimeError as exc:
        log(f"[kaggle] ERROR: {exc}")
        log("[kaggle] Not starting: earlier progress may exist. Fix the Kaggle API secrets (or attach the previous "
            "version of this notebook as an input) and run again.")
        return 2
    roots = [out_dir, prev, INPUT_ROOT]
    ckpt_dir, step = find_resume_point(roots)
    wanted = expected_step(roots)
    if ckpt_dir is None or step < wanted:
        if wanted > 0:
            log(f"[kaggle] ERROR: the last session started from step {wanted:,}, but no checkpoint at or after it was "
                "found (that session probably failed before saving). Attach the newest version of this notebook that "
                "has run/checkpoints as an input and run again.")
            return 2
        if ckpt_dir is None and fetched is None and not fresh:
            log("[kaggle] ERROR: no checkpoint found, and without the KAGGLE_USERNAME/KAGGLE_KEY (or KAGGLE_API_TOKEN) "
                "secrets this notebook cannot look at its own earlier output. Add those secrets, or attach the previous "
                "version as an input. (First session ever without the API? Add --fresh.)")
            return 2
    if ckpt_dir is not None:
        log(f"[kaggle] resuming from {ckpt_dir} (step {step:,})")
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.jsonl", "train.log"):          # keep the whole run's history in each output
            src = ckpt_dir.parent / name
            if src.is_file() and not (out_dir / name).exists():
                shutil.copy2(src, out_dir / name)
    else:
        log("[kaggle] no earlier checkpoint: starting a new run at step 0")
    if check:
        ok = smoke_test(data_dir, log)
        if ok and ckpt_dir is not None:         # the session's exact command, as a dry run
            ok = resume_test(train_command(backend, data_dir, Path("/tmp/sapia-resume-check"), ckpt_dir, "8.0",
                                           list(extra or [])), step, ckpt_dir, Path("/tmp/sapia-resume-check"), log)
        log("[check] ALL GOOD: the TPU session will start as described above." if ok
            else "[check] NOT READY: fix the problem above before spending a TPU session.")
        return 0 if ok else 1
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / POINTER).write_text(json.dumps({"resumed_step": step, "resumed_from": str(ckpt_dir or "")}),
                                   encoding="utf-8")
    return supervise(hours, backend, data_dir, out_dir, roots, ckpt_dir, [*needed, *(extra or [])], log)


# Restarts after a crash, each safer than the one before. The training code already steps down
# by itself (flash -> XLA attention, remat, smaller micro-batches); these cover what it cannot.
RETRY_OPTIONS = (["--tpu_xla_flags", "false"],
                 ["--tpu_xla_flags", "false", "--tpu_flash", "false", "--tpu_remat", "full"])
MIN_RETRY_HOURS = 0.5


def train_command(backend: str, data_dir: Path, out_dir: Path, ckpt_dir: Optional[Path], hours: str,
                  options: list[str]) -> list[str]:
    """The training command of a session (the check runs the very same one with --dry_run)."""
    return [sys.executable, "-m", "sapia.train", "--backend", backend, *TRAIN_ARGS, "--data_dir", str(data_dir),
            "--out_dir", str(out_dir), "--resume", str(ckpt_dir) if ckpt_dir else "auto", "--max_hours", hours,
            *options]


def last_logged_loss(run_dir: Path, step: int) -> Optional[float]:
    """The last training loss in ``run_dir/metrics.jsonl`` at or before ``step``."""
    loss = None
    try:
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "train" and r.get("step", 0) <= step and r.get("loss") is not None:
                loss = float(r["loss"])
    except OSError:
        pass
    return loss


def resume_test(cmd: list[str], step: int, ckpt_dir: Path, out: Path, log=print) -> bool:
    """Run the session's own training command with --dry_run on CPU (8 simulated devices, like
    the TPU's 8 chips): it verifies and loads the real checkpoint, converts and shards weights
    and optimizer state, restores the data position, reads the next batch and scores it with
    the resumed weights. Trains and saves nothing."""
    shutil.rmtree(out, ignore_errors=True)
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=8")
    env.pop("SAPIA_NTFY_TOPIC", None)
    cmd = [*cmd, "--dry_run", "true"]
    log("[check] resuming the real checkpoint with the training command (CPU, 8 simulated devices; ~5-15 min):")
    log("[check] " + " ".join(cmd))
    code = subprocess.run(cmd, cwd=REPO_ROOT, env=env).returncode
    try:
        res = json.loads((out / "dry_run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        res = None
    if code != 0 or res is None:
        log(f"[check] FAILED: resuming the checkpoint failed (exit code {code}); see the lines above")
        return False
    logged = last_logged_loss(ckpt_dir.parent, step)
    problems = []
    if res["step"] != step:
        problems.append(f"resumed at step {res['step']}, expected {step}")
    if not math.isfinite(res["loss"]):
        problems.append("the resumed weights give a non-finite loss")
    elif logged is not None and res["loss"] > logged + 1.5:
        problems.append(f"loss {res['loss']:.3f} is far above the logged {logged:.3f}: these are not the trained weights")
    log(f"[check] {'FAILED' if problems else 'OK'}: resumed at step {res['step']:,} ({res['tokens_seen']:,} tokens, "
        f"phase {res['phase']}); loss of the resumed weights on the next batch {res['loss']:.3f}"
        + (f" (last logged training loss {logged:.3f}; untrained would be ~{math.log(res['vocab_size']):.1f})"
           if logged is not None else "")
        + "".join(f"\n[check]   {x}" for x in problems))
    return not problems


def supervise(hours: float, backend: str, data_dir: Path, out_dir: Path, roots: list[Path],
              ckpt_dir: Optional[Path], options: list[str], log=print) -> int:
    """Run training; if the process crashes (not a normal stop), resume it from the newest
    checkpoint with safer settings while enough of the session is left."""
    from .notify import Notifier

    notify = Notifier(None, run="kaggle", log=log)
    attempts = [[], *RETRY_OPTIONS]
    code = 1
    t0 = time.time()                 # training time starts here (setup is not counted, as before)
    for i, safer in enumerate(attempts):
        left = hours - (time.time() - t0) / 3600
        if i and left < MIN_RETRY_HOURS:
            log(f"[kaggle] only {left:.2f} h left: not restarting")
            break
        if i:
            ckpt_dir = find_resume_point(roots)[0] or ckpt_dir
        cmd = train_command(backend, data_dir, out_dir, ckpt_dir,
                            str(hours) if i == 0 else f"{max(0.1, left):.3f}", [*options, *safer])
        log("[kaggle] " + " ".join(cmd))
        code = subprocess.run(cmd, cwd=REPO_ROOT).returncode
        if code in (0, 3):           # complete, or a normal stop (time limit / stop signal): checkpoint saved
            return 0
        if code == 2:                # config/data problem or non-finite loss: a restart would do the same
            return code
        if i + 1 < len(attempts):
            msg = (f"training process failed (exit code {code}); restarting from the newest checkpoint with "
                   f"{' '.join(attempts[i + 1])}")
            log(f"[kaggle] {msg}")
            notify.send(msg, priority="high")
    return code


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sapia.kaggle")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="run one training session (everything included)")
    t.add_argument("--hours", type=float, default=8.0, help="training time of this session (default 8)")
    t.add_argument("--backend", default="tpu-jax", choices=("tpu-jax", "tpu"))
    t.add_argument("--kernel", default=KERNEL, help="this notebook as user/slug (its last output has the checkpoint)")
    t.add_argument("--fresh", action="store_true", help="allow a new run when no checkpoint can be looked up")
    c = sub.add_parser("check", help="everything a training session does except training (run on a CPU notebook)")
    c.add_argument("--kernel", default=KERNEL)
    c.add_argument("--fresh", action="store_true")
    m = sub.add_parser("merge", help="join the attached sapia-mix outputs into one data directory")
    m.add_argument("--out", default="/tmp/sapia-mix")
    m.add_argument("--root", default=str(INPUT_ROOT))
    lt = sub.add_parser("latest", help="print the newest checkpoints folder among the inputs ('' if none)")
    lt.add_argument("--root", default=str(INPUT_ROOT))
    args, extra = p.parse_known_args(argv)
    if args.cmd == "train":
        return run_session(args.hours, args.backend, args.kernel, args.fresh, extra)
    if args.cmd == "check":
        return run_session(0.0, "tpu-jax", args.kernel, args.fresh, extra, check=True)
    if extra:
        p.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.cmd == "merge":
        dirs = find_mixes(Path(args.root))
        print(f"[merge] found {len(dirs)} prepared mix folder(s): {[str(d) for d in dirs]}")
        merge_mixes(dirs, Path(args.out))
        print(f"[merge] data ready in {args.out}")
    else:
        found = latest_checkpoint(Path(args.root))
        print(found or "")
    return 0


if __name__ == "__main__":
    sys.exit(main())
