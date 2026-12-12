"""The one C2K trainer entry point.

    python -m trainer_core.train --model c2k117m --profile 3090 \
        --mix-json <mix.json> --val-bin <val.bin> --out-dir <run dir> [--resume]

One model config (`configs/model_*.json`) and one card profile
(`configs/profile_*.json`) fully describe a run. Kernel choices come from a
saved winner for (model shape, card, torch version) or from the reference
implementation; `--pin op=variant` overrides for an experiment. The trainer
never benchmarks at launch.

Checkpoints keep the historical layout so old runs resume unchanged:
  latest.pt   {model, opt, muon, step, data_pos[, data_rng, arch]}
  engram.pt   {tables (fp16, cpu)[, step]}
  engram-adam.pt {m, v (bf16, cpu), step_n, step}
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.t64_quality.t64cs_hybrid import bf16_autocast

from . import config as C
from . import registry as R
from .kernels import engram as engram_kernels
from .kernels.muon import is_muon
from .model import attach_plan, build_model, dense_state, engram_to, load_dense, move_dense_to
from .sampler import WholeDocMix

EOS = 0
# New checkpoints carry this marker and a full sampler/step envelope; the loader
# fails closed on any missing or cross-generation file. Files without it are the
# legacy format and load permissively (no exact-resume claim).
FORMAT = "trainer_core-1"


def sampler_identity(kind, mix, ctx, batch, seed, opts=None) -> str:
    """Stable hash of everything that decides which bytes the sampler reads."""
    desc = {"kind": kind, "ctx": int(ctx), "batch": int(batch), "seed": int(seed),
            "opts": opts or {},
            "mix": [{"name": m["name"], "weight": float(m["weight"]),
                     "bytes": os.path.getsize(m["path"])} for m in mix]}
    blob = json.dumps(desc, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# --------------------------------------------------------------------------- data
class MixLoader:
    """The historical block sampler: one source per batch, sequential blocks."""

    def __init__(self, mix, ctx, batch, seed=0):
        self.ctx, self.bsz = ctx, batch
        self.rng = np.random.default_rng(seed)
        self.data, self.w = [], []
        for m in mix:
            self.data.append(np.memmap(m["path"], dtype=np.uint16, mode="r"))
            self.w.append(float(m["weight"]))
        self.w = np.asarray(self.w, float)
        self.w /= self.w.sum()
        self.pos = [0] * len(self.data)

    def next_batch(self):
        i = int(self.rng.choice(len(self.data), p=self.w))
        d = self.data[i]
        if self.pos[i] + (self.bsz + 1) * self.ctx + 1 >= len(d):
            self.pos[i] = 0
        p = self.pos[i]
        x = np.stack([d[p + k * self.ctx: p + (k + 1) * self.ctx] for k in range(self.bsz)]).astype(np.int64)
        y = np.stack([d[p + k * self.ctx + 1: p + (k + 1) * self.ctx + 1] for k in range(self.bsz)]).astype(np.int64)
        self.pos[i] += self.bsz * self.ctx
        return torch.from_numpy(x), torch.from_numpy(y)

    def state(self):
        return self.rng.bit_generator.state


class ShuffledMix:
    """The v3 sampler: each row picks its own source and its own block, visited
    in a golden-ratio stride order. `pos` is a per-source block counter."""

    def __init__(self, mix, ctx, batch, seed=0):
        self.ctx, self.bsz, self.seed = ctx, batch, seed
        self.data = [np.memmap(m["path"], dtype=np.uint16, mode="r") for m in mix]
        w = np.array([float(m["weight"]) for m in mix])
        self.w = w / w.sum()
        self.n = [(len(d) - 1) // ctx for d in self.data]
        self.stride = []
        for n in self.n:
            s = max(1, int(n * 0.6180339887))
            while math.gcd(s, n) != 1:
                s += 1
            self.stride.append(s)
        self.pos = [0] * len(mix)

    def next_batch(self):
        rng = np.random.default_rng([self.seed, sum(self.pos)])
        src = rng.choice(len(self.data), size=self.bsz, p=self.w)
        x = np.empty((self.bsz, self.ctx), np.int64)
        y = np.empty_like(x)
        for r, i in enumerate(src):
            b = (self.pos[i] * self.stride[i] + 12345) % self.n[i] * self.ctx
            self.pos[i] += 1
            row = self.data[i][b:b + self.ctx + 1]
            x[r], y[r] = row[:-1], row[1:]
        return torch.from_numpy(x), torch.from_numpy(y)

    def state(self):
        return None


class BinLoader:
    def __init__(self, path, ctx, batch, seed=0):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.ctx, self.bsz = ctx, batch
        self.pos = 0

    def next_batch(self):
        if self.pos + (self.bsz + 1) * self.ctx + 1 >= len(self.data):
            self.pos = 0
        i = self.pos
        x = np.stack([self.data[i + k * self.ctx: i + (k + 1) * self.ctx] for k in range(self.bsz)]).astype(np.int64)
        y = np.stack([self.data[i + k * self.ctx + 1: i + (k + 1) * self.ctx + 1] for k in range(self.bsz)]).astype(np.int64)
        self.pos += self.bsz * self.ctx
        return torch.from_numpy(x), torch.from_numpy(y)


LEGACY_MIX_ORDER = ["fineweb", "dclm", "cosmopedia", "finemath",
                    "finephrase", "tinystories", "retro"]


def restore_positions(saved, mix):
    """Map saved read offsets onto the current mix (same rule as the live runs)."""
    if isinstance(saved, dict):
        return [int(saved.get(m["name"], 0)) for m in mix]
    saved = list(saved or [])
    if len(saved) == len(LEGACY_MIX_ORDER):
        by_name = dict(zip(LEGACY_MIX_ORDER, saved))
        return [int(by_name.get(m["name"], 0)) for m in mix]
    return (saved + [0] * len(mix))[:len(mix)]


def make_sampler(kind, mix, ctx, batch, seed, *, device="cpu", cache_dir=None):
    if kind == "shuffle":
        return ShuffledMix(mix, ctx, batch, seed)
    if kind == "mix":
        return MixLoader(mix, ctx, batch, seed)
    if kind == "wholedoc":
        return WholeDocMix(mix, ctx, batch, seed, cache_dir=cache_dir,
                           pin=str(device).startswith("cuda"))
    raise ValueError(f"unknown data sampler {kind!r}")


# --------------------------------------------------------------------------- schedule
def lr_at(step, steps, base, warmup, decay_frac, min_lr_frac):
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, steps - warmup)
    if p < 1 - decay_frac:
        return base
    q = (p - (1 - decay_frac)) / max(1e-9, decay_frac)
    return base * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * q)))


# --------------------------------------------------------------------------- engine
class Engine:
    """Builds one (model, profile, plan) run and owns the step/resume contract."""

    def __init__(self, res: C.Resolved, plan: dict, mix: list[dict], *, seed: int = 0,
                 compile_override: bool | None = None, tables_device: str | None = None):
        self.res = res
        self.recipe = res.recipe
        self.plan = plan
        self.device = torch.device(res.profile["device"])
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("profile asks for cuda but torch.cuda.is_available() is False")
        torch.manual_seed(seed)
        self.model = build_model(res.arch, vocab=res.vocab)
        move_dense_to(self.model, self.device)
        eng_dev = tables_device or res.profile.get("engram_device") or "cpu"
        if eng_dev not in ("cpu", "cuda"):
            raise ValueError("engram_device must be cpu or cuda")
        if eng_dev == "cuda" and self.device.type != "cuda":
            eng_dev = "cpu"
        engram_to(self.model, torch.device(eng_dev))
        self.attached = attach_plan(self.model, plan)

        self.mix = mix
        self.seed = int(seed)
        self.sampler_kind = self.recipe.get("sampler", "mix")
        opts = {"pool": WholeDocMix.POOL} if self.sampler_kind == "wholedoc" else {}
        self.sampler_identity = sampler_identity(self.sampler_kind, mix, res.ctx,
                                                 res.microbatch, seed, opts)
        self.loader = make_sampler(self.sampler_kind, mix, res.ctx, res.microbatch, seed,
                                   device=res.profile["device"],
                                   cache_dir=self.recipe.get("docidx_cache"))
        self.raw = self.model
        self.muon = None
        self.opt = None
        self._build_optimizers(use_muon=None)
        self.table_adam = plan["sparse_adam"]["variant"].fn(list(self.model.engram.tables))
        self.table_ids = {id(t) for t in self.model.engram.tables}
        self.dense_params = [p for p in self.model.parameters() if id(p) not in self.table_ids]

        self.compile = res.profile["compile"] if compile_override is None else compile_override
        if self.compile:
            self.model = torch.compile(self.model, mode=res.profile["compile_mode"])
        self.model.train()
        self.step_n = 0
        self.resume_kind = None
        self.tokens_per_step = res.tokens_per_step

    # -- optimizers ---------------------------------------------------------
    def _build_optimizers(self, use_muon: bool | None):
        named = [(n, p) for n, p in self.model.named_parameters()
                 if not n.startswith("engram.tables.")]
        if use_muon is None:
            use_muon = self.recipe.get("optimizer", "muon") == "muon"
        lr = float(self.recipe["lr"])
        betas = tuple(self.recipe.get("betas", (0.9, 0.95)))
        if use_muon:
            mu = [p for n, p in named if is_muon(n, p)]
            ot = [p for n, p in named if not is_muon(n, p)]
            self.muon = self.plan["muon"]["variant"].fn(
                mu, lr=float(self.recipe.get("muon_lr", 2e-3)),
                weight_decay=float(self.recipe.get("muon_wd", 0.05)))
            self.opt = torch.optim.AdamW(
                [dict(params=[p for p in ot if p.ndim >= 2], weight_decay=float(self.recipe.get("wd_matrix", 0.01))),
                 dict(params=[p for p in ot if p.ndim < 2], weight_decay=0.0)],
                lr=lr, betas=betas, weight_decay=0.0)
        else:
            self.muon = None
            self.opt = torch.optim.AdamW(
                [p for _, p in named], lr=lr, betas=betas,
                weight_decay=float(self.recipe.get("wd", 0.1)))
        self.uses_muon = use_muon

    # -- checkpoint ---------------------------------------------------------
    def load(self, out_dir: str, resume: bool = True) -> int:
        latest = os.path.join(out_dir, "latest.pt")
        if not (resume and os.path.exists(latest)):
            return 0
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        fmt = ck.get("format")
        if fmt is not None and fmt != FORMAT:
            raise ValueError(f"unknown checkpoint format {fmt!r}; this trainer writes {FORMAT!r}")
        if fmt == FORMAT:
            self._validate_new_format(ck, out_dir)
            self.resume_kind = "new"
        else:
            self.resume_kind = "legacy"
        load_dense(self.raw, ck["model"])
        has_muon = ck.get("muon") is not None
        if has_muon and not self.uses_muon:
            self._build_optimizers(use_muon=True)
        elif not has_muon and self.uses_muon:
            # A canonical AdamW run (no `muon` state): rebuild the single-group
            # AdamW so the saved state maps.
            self._build_optimizers(use_muon=False)
        self.opt.load_state_dict(ck["opt"])
        if self.uses_muon and has_muon:
            self.muon.load_state_dict(ck["muon"])
        start = int(ck["step"])
        saved_pos = ck.get("data_pos")
        if fmt == FORMAT and ck.get("data_rng") is not None and hasattr(self.loader, "load_state"):
            self.loader.load_state(ck["data_rng"])
            if [int(saved_pos[m["name"]]) for m in self.mix] != list(self.loader.pos):
                raise ValueError("latest.pt data_pos disagrees with the sampler state")
        elif fmt == FORMAT:
            self.loader.pos = [int(saved_pos[m["name"]]) for m in self.mix]
        else:
            pos = restore_positions(saved_pos, self.mix)
            if hasattr(self.loader, "from_tokens"):
                # A legacy checkpoint records contiguous-loader token offsets.
                # Translate them to the first whole document not completely
                # behind that offset; a legacy resume stays permissive.
                self.loader.from_tokens(pos)
            else:
                self.loader.pos = pos
        if ck.get("data_rng") is not None and not hasattr(self.loader, "load_state"):
            try:
                self.loader.rng.bit_generator.state = ck["data_rng"]
            except AttributeError:
                pass
        engp = os.path.join(out_dir, "engram.pt")
        if os.path.exists(engp):
            eng = torch.load(engp, map_location="cpu", weights_only=False, mmap=True)
            tables = eng["tables"]
            if len(tables) != len(self.model.engram.tables):
                raise ValueError("Engram checkpoint table count does not match the model")
            for t, s in zip(self.model.engram.tables, tables, strict=True):
                t.data.copy_(s)
        adp = os.path.join(out_dir, "engram-adam.pt")
        if os.path.exists(adp):
            self.table_adam.load_state_dict(torch.load(adp, map_location="cpu", weights_only=False))
        elif os.path.exists(engp) and "m" in eng:
            self.table_adam.load_state_dict(eng)
        else:
            self.table_adam.step_n = start
        self.step_n = start
        engram_kernels.cache_bump()
        return start

    def _validate_new_format(self, ck: dict, out_dir: str):
        """Fail closed before any state is applied: one generation, one stream."""
        step = ck.get("step")
        if not isinstance(step, int) or step < 0:
            raise ValueError(f"latest.pt: bad step {step!r}")
        if ck.get("arch") != self.res.arch:
            raise ValueError("latest.pt was written for a different arch; refusing to load")
        sampler = ck.get("sampler") or {}
        if sampler.get("kind") != self.sampler_kind:
            raise ValueError(f"sampler mismatch: checkpoint {sampler.get('kind')!r}, "
                             f"this run {self.sampler_kind!r}")
        if sampler.get("identity") != self.sampler_identity:
            raise ValueError("sampler identity mismatch (mix, weights, ctx, microbatch, seed or "
                             "corpus size changed); refusing to resume")
        if int(sampler.get("seed", -1)) != self.seed:
            raise ValueError(f"sampler seed mismatch: checkpoint {sampler.get('seed')}, "
                             f"this run {self.seed}")
        pos = ck.get("data_pos")
        names = [m["name"] for m in self.mix]
        if not isinstance(pos, dict) or sorted(pos) != sorted(names):
            raise ValueError(f"latest.pt data_pos {pos!r} does not cover exactly {names}")
        if self.loader.state() is not None and ck.get("data_rng") is None:
            raise ValueError("latest.pt is missing required sampler RNG state")
        engp = os.path.join(out_dir, "engram.pt")
        adp = os.path.join(out_dir, "engram-adam.pt")
        for path, what in ((engp, "engram.pt"), (adp, "engram-adam.pt")):
            if not os.path.exists(path):
                raise ValueError(f"new-format run is missing {what}")
        eng = torch.load(engp, map_location="cpu", weights_only=False, mmap=True)
        adam = torch.load(adp, map_location="cpu", weights_only=False)
        for what, obj in (("engram.pt", eng), ("engram-adam.pt", adam)):
            if int(obj.get("step", -1)) != step:
                raise ValueError(f"mixed checkpoint generation: latest.pt step {step}, "
                                 f"{what} step {obj.get('step')!r}")
        if "opt" not in ck or "model" not in ck:
            raise ValueError("latest.pt is missing dense or optimizer state")

    def save(self, out_dir: str, step: int, archive: bool = False):
        os.makedirs(out_dir, exist_ok=True)
        sd = dense_state(self.raw)
        latest = os.path.join(out_dir, "latest.pt")
        payload = dict(format=FORMAT, model=sd, opt=self.opt.state_dict(),
                       muon=self.muon.state_dict() if self.muon is not None else None,
                       step=step, tokens=step * self.tokens_per_step,
                       data_pos={m["name"]: p for m, p in zip(self.mix, self.loader.pos)},
                       sampler=dict(kind=self.sampler_kind, identity=self.sampler_identity,
                                    seed=self.seed),
                       arch=self.res.arch)
        if self.loader.state() is not None:
            payload["data_rng"] = self.loader.state()
        tmp = latest + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, latest)

        engp = os.path.join(out_dir, "engram.pt")
        tmp = engp + ".tmp"
        torch.save(dict(tables=[t.detach().to("cpu", torch.float16) for t in self.raw.engram.tables],
                        step=step), tmp)
        os.replace(tmp, engp)

        adp = os.path.join(out_dir, "engram-adam.pt")
        tmp = adp + ".tmp"
        torch.save(self.table_adam.state_dict(step), tmp)
        os.replace(tmp, adp)

        if archive:
            tag = f"{step * self.tokens_per_step // 1_000_000}M"
            snap = dict(model=sd, step=step, tokens=step * self.tokens_per_step,
                        data_pos=payload["data_pos"], arch=self.res.arch)
            torch.save(snap, os.path.join(out_dir, f"ckpt-{tag}.pt"))
            torch.save(dict(tables=[t.detach().to("cpu", torch.float16) for t in self.raw.engram.tables],
                            step=step), os.path.join(out_dir, f"engram-{tag}.pt"))

    # -- step ---------------------------------------------------------------
    def train_step(self, step: int, steps: int) -> dict:
        r = self.recipe
        lr = lr_at(step, steps, float(r["lr"]), int(r.get("warmup", 500)),
                   float(r.get("decay_frac", 0.15)), float(r.get("min_lr_frac", 0.1)))
        frac = step / max(1, steps)
        loops = self.raw.cfg.loops if r.get("schedule", "loops") == "loops" or frac >= float(r.get("dense_frac", 0.4)) else 1
        self.raw.active_loops = loops
        qat = frac >= float(r.get("qat_start_frac", 0.8))
        if qat:
            self.raw.enable_qat(True)
            self.raw.set_qat_scale("q15")
        ce = self.plan["cross_entropy"]["variant"].fn
        self.opt.zero_grad(set_to_none=True)
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=True)
        microbatch_losses = []
        t0 = time.time()
        for _ in range(self.res.accum):
            x, y = self.loader.next_batch()
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            with bf16_autocast(self.device):
                logits, aux = self.model(x)
                loss = ce(logits, y, self.res.vocab) + float(r.get("aux_weight", 0.01)) * aux
            (loss / self.res.accum).backward()
            microbatch_losses.append(loss.detach())
        gn = torch.nn.utils.clip_grad_norm_(self.dense_params, float(r.get("clip", 1.0)))
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.step()
        if self.muon is not None:
            self.muon.param_groups[0]["lr"] = float(r.get("muon_lr", 2e-3)) * lr / float(r["lr"])
            self.muon.step()
        self.table_adam.step(float(r.get("engram_lr", 1e-3)) * lr / float(r["lr"]))
        engram_kernels.cache_bump()
        self.step_n = step + 1
        # Transfer once per optimizer step, preserving the Python loss mean.
        *loss_values, grad_norm = torch.stack([*microbatch_losses, gn.detach()]).tolist()
        mean_loss = sum(loss_values) / len(loss_values)
        dt = max(1e-9, time.time() - t0)
        return dict(loss=mean_loss, lr=lr, grad_norm=grad_norm, loops=loops,
                    qat=qat, tok_s=self.tokens_per_step / dt)

    @torch.no_grad()
    def evaluate(self, val_bin: str, n_tokens: int, batch: int = 4) -> dict:
        # Validation stays on the historical short context even when training
        # uses whole 2048-token documents (live recipe: val ctx 512).
        loader = BinLoader(val_bin, int(self.recipe.get("val_ctx", self.res.ctx)), batch, seed=1)
        ce = self.plan["cross_entropy"]["variant"].fn
        was_training = self.raw.training
        self.raw.eval()
        losses, sizes, cnt = [], [], 0
        while cnt < n_tokens:
            x, y = loader.next_batch()
            x, y = x.to(self.device), y.to(self.device)
            with bf16_autocast(self.device):
                logits, _ = self.model(x)
            losses.append(ce(logits, y, self.res.vocab))
            sizes.append(y.numel())
            cnt += y.numel()
        means = torch.stack(losses).tolist() if losses else []
        tot = sum(x * size for x, size in zip(means, sizes))
        if was_training:
            self.raw.train()
        return {"val_ce": tot / max(1, cnt), "tokens": cnt}


# --------------------------------------------------------------------------- run
def repo_commit() -> dict:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / ".git").exists():
            try:
                sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=p, text=True,
                                              timeout=5).strip()
                dirty = bool(subprocess.check_output(["git", "status", "--porcelain"],
                                                     cwd=p, text=True, timeout=5).strip())
                return {"commit": sha, "dirty": dirty, "root": str(p)}
            except (OSError, subprocess.SubprocessError):
                break
    # A host deployment is a commit-pinned copy, not a git checkout: the commit
    # comes from the DEPLOYED-AT.json next to the package.
    for p in here.parents:
        pointer = p / "DEPLOYED-AT.json"
        if pointer.exists():
            try:
                meta = json.loads(pointer.read_text())
                return {"commit": meta.get("commit"), "dirty": None,
                        "root": f"deployed:{p}", "content_sha256": meta.get("content_sha256")}
            except (OSError, ValueError):
                break
    return {"commit": None, "dirty": None, "root": None}


def gpu_meta(profile: dict) -> dict:
    if profile["device"] != "cuda":
        return {"gpu": None, "driver": None, "clocks_sm_mhz": None, "power_w": None}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,power.draw",
             "--format=csv,noheader,nounits"], text=True, timeout=5).strip().splitlines()
        name, driver, clk, pw = [s.strip() for s in out[0].split(",")]
        return {"gpu": name, "driver": driver, "clocks_sm_mhz": clk, "power_w": pw}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {"gpu": None, "driver": None, "clocks_sm_mhz": None, "power_w": None}


def parse_pins(items) -> dict:
    pins = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--pin wants op=variant, got {item!r}")
        op, name = item.split("=", 1)
        pins[op] = name
    return pins


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--mix-json", required=True)
    ap.add_argument("--val-bin", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokens", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="cap the optimizer steps (smoke tests)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pin", action="append", default=[], metavar="OP=VARIANT")
    ap.add_argument("--adopt", default=None,
                    help="comma list of ops whose saved winner may be used "
                         "(default: recipe.adopt_kernels; staged = muon,attention,cross_entropy)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--save-every-tokens", type=int, default=None)
    ap.add_argument("--ckpt-every-tokens", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--val-tokens", type=int, default=None)
    a = ap.parse_args(argv)

    model = C.load_model(a.model)
    profile = C.load_profile(a.profile)
    res = C.Resolved(model, profile)
    mix = json.loads(Path(a.mix_json).read_text())
    steps = (a.tokens or res.recipe.get("tokens", 0)) // res.tokens_per_step
    steps = max(1, steps)
    if a.steps:
        steps = a.steps
    log_every = a.log_every or int(res.recipe.get("log_every", 20))
    save_every = (a.save_every_tokens or int(res.recipe.get("save_every_tokens", 100_000_000))) // res.tokens_per_step
    ckpt_every = (a.ckpt_every_tokens or int(res.recipe.get("ckpt_every_tokens", 500_000_000))) // res.tokens_per_step
    eval_every = (a.eval_every or int(res.recipe.get("eval_every", 10**12))) // res.tokens_per_step
    val_tokens = a.val_tokens or int(res.recipe.get("val_tokens", 262144))

    pins = parse_pins(a.pin)
    adopt = None if a.adopt is None else [x.strip() for x in a.adopt.split(",") if x.strip()]
    plan = R.resolve_plan(res, pins=pins, adopt=adopt)
    os.makedirs(a.out_dir, exist_ok=True)
    eng = Engine(res, plan, mix, seed=a.seed,
                 compile_override=False if a.no_compile else None)
    start = eng.load(a.out_dir, resume=a.resume)

    meta = dict(res.summary(), plan=R.plan_summary(plan), attached=eng.attached,
                uses_muon=eng.uses_muon, resume_kind=eng.resume_kind,
                adopt=sorted(adopt if adopt is not None else res.recipe.get("adopt_kernels", [])),
                torch=torch.__version__, **repo_commit(),
                **gpu_meta(profile), steps=steps, start_step=start,
                mix=[{k: m[k] for k in ("name", "path", "weight")} for m in mix],
                sampler=res.recipe.get("sampler", "mix"),
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    with open(os.path.join(a.out_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("model", "profile", "config_hash", "shape_key",
                                           "accum", "uses_muon", "attached", "commit")}), flush=True)

    stop = {"sig": None}

    def on_signal(signum, _frame):
        stop["sig"] = signum
        print(f"signal {signum}: stopping after this step", flush=True)

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, on_signal)

    prog = open(os.path.join(a.out_dir, "progress.jsonl"), "a")
    run_loss = run_n = 0.0
    t0 = time.time()
    last_save = start
    for step in range(start, steps):
        st = eng.train_step(step, steps)
        run_loss += st["loss"]
        run_n += 1
        tok_n = (step + 1) * res.tokens_per_step
        if (step + 1) % log_every == 0 or stop["sig"] or step + 1 == steps:
            mloss = run_loss / max(1, run_n)
            rec = dict(step=step + 1, tokens=tok_n, loss=mloss, lr=st["lr"],
                       grad_norm=st["grad_norm"], tok_s=round(tok_n / max(1e-9, time.time() - t0), 1),
                       step_tok_s=round(st["tok_s"], 1), loops=st["loops"], qat=st["qat"],
                       wall_s=round(time.time() - t0, 1),
                       updated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
            if profile["device"] == "cuda":
                rec["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                rec["cuda_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
            prog.write(json.dumps(rec) + "\n")
            prog.flush()
            tmp = os.path.join(a.out_dir, "progress.json.tmp")
            with open(tmp, "w") as f:
                json.dump(rec, f, indent=1)
            os.replace(tmp, os.path.join(a.out_dir, "progress.json"))
            print(json.dumps(rec), flush=True)
            run_loss = run_n = 0.0
        if eval_every > 0 and step + 1 < steps and (step + 1) % eval_every == 0:
            ev = eng.evaluate(a.val_bin, val_tokens, batch=int(profile.get("val_batch", 4)))
            ev.update(step=step + 1, tokens=tok_n)
            with open(os.path.join(a.out_dir, f"eval-step{step+1}.json"), "w") as f:
                json.dump(ev, f, indent=1)
        archive = ckpt_every > 0 and (step + 1) % ckpt_every == 0
        if (step + 1) % max(1, save_every) == 0 or archive or stop["sig"] or step + 1 == steps:
            eng.save(a.out_dir, step + 1, archive=archive)
            last_save = step + 1
        if stop["sig"]:
            break
    if last_save != eng.step_n:
        eng.save(a.out_dir, eng.step_n)
    prog.close()
    gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
