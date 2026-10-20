#!/usr/bin/env python3
"""Stage 3 trainer, arm #1: ALM self-distillation of a Qwen3.5 base model onto our 8K tokenizer (plan A.3 row 1).

  teacher  the frozen ORIGINAL model on its own (canonical, 248K) tokenization
  student  the same model with the 8K embedding/head from transfer_init.py (exact rows copied, FVT for the rest),
           LoRA on every linear inside the transformer blocks (attention, DeltaNet projections, MLP) plus a trainable
           embedding table (tied head follows it), trained on our 8K tokenization of the SAME byte windows
  loss     ALM chunk-likelihood matching (alm_loss.py; paper arXiv 2503.20083, tokenkit defaults)
Recipe defaults follow the paper's Use Case 1 / tokenkit configs/cross_tokenizer_distill.yaml: LoRA r = alpha = 64,
tau = 100, gamma = 0.1, AdamW (0.9, 0.95) wd 0.01, grad clip 1.0, lr 1e-5 with warmup then linear decay, windows of
512 student tokens, 64 windows per step. Every number is a starting point for the smoke run, not a tuned value.

Data: a text JSONL ({"text": ...} per line), train docs only. Each doc is NFC-normalised (Qwen's tokenizer NFC-normalises
internally; this keeps both models on identical bytes), cut into windows of N student tokens at character boundaries
(teacher_bpb.student_token_windows), and each window is tokenised by both tokenizers with a leading <|endoftext|>.
Windows whose two token streams do not spell the same bytes (e.g. literal special-token text) are skipped and counted.
The stream position is a pure function of (seed, cursor), so resume reproduces the batches exactly.

Checkpoints hold only trainable tensors + optimizer + cursor (small); resume with --resume auto. A JSON receipt is
rewritten at every checkpoint. Nothing here has been run on a GPU or on Qwen weights: see the run sheet.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import alm_loss as AL  # noqa: E402
from teacher_bpb import student_token_windows  # noqa: E402
from tt_common import load_tokenizer, sha256_file  # noqa: E402


# ---------------------------------------------------------------- LoRA (torch-only; peft is not importable on the Mac)
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # peft default; B = 0 so the student starts as the copy

    def forward(self, x):
        y = self.base(x)
        return y + (((x.to(self.A.dtype) @ self.A.T) @ self.B.T) * self.scale).to(y.dtype)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        w = self.base.weight.float() + self.scale * (self.B @ self.A)
        return w.to(self.base.weight.dtype)


DEFAULT_LORA_RE = r"^(?!.*(visual|mtp))(.*\.)?layers\.\d+\..*"


def apply_lora(model: nn.Module, r: int, alpha: float, pattern: str = DEFAULT_LORA_RE) -> list[str]:
    rx = re.compile(pattern)
    hits = [(n, m) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and rx.match(n) and min(m.in_features, m.out_features) >= r]
    for n, m in hits:
        parent = model.get_submodule(n.rpartition(".")[0]) if "." in n else model
        setattr(parent, n.rpartition(".")[2], LoRALinear(m, r, alpha))
    return [n for n, _ in hits]


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    n = 0
    for name, m in list(model.named_modules()):
        for cn, c in list(m.named_children()):
            if isinstance(c, LoRALinear):
                c.base.weight.copy_(c.merged_weight())
                setattr(m, cn, c.base)
                n += 1
    return n


# ---------------------------------------------------------------- vocabulary replacement
def replace_vocab(model: nn.Module, embed: torch.Tensor, head: torch.Tensor | None = None,
                  dtype: torch.dtype | None = None) -> None:
    """Swap the input table (and head) for the 8K slice. Tied models keep one shared Parameter."""
    old_in, old_out = model.get_input_embeddings(), model.get_output_embeddings()
    tied = old_out is not None and old_out.weight is old_in.weight
    V, d = embed.shape
    dt = dtype or old_in.weight.dtype
    new_in = nn.Embedding(V, d).to(old_in.weight.device, dt)
    new_in.weight.data.copy_(embed)
    model.set_input_embeddings(new_in)
    if tied:
        old_out.weight = new_in.weight
        old_out.out_features = V
    else:
        assert head is not None, "untied model needs a head slice"
        new_out = nn.Linear(d, V, bias=False).to(old_out.weight.device, dt)
        new_out.weight.data.copy_(head)
        model.set_output_embeddings(new_out)
    cfg = getattr(model, "config", None)
    for c in (cfg, getattr(cfg, "text_config", None)):
        if c is not None and hasattr(c, "vocab_size"):
            c.vocab_size = V


# ---------------------------------------------------------------- data stream
class ListSource:
    def __init__(self, texts: list[str]):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def get(self, i: int) -> str:
        return self.texts[i]


class JsonlSource:
    """Random access by line offset so a multi-GB JSONL is never held in memory."""

    def __init__(self, path: str | Path):
        self.path, self.offs = str(path), []
        with open(path, "rb") as f:
            off = 0
            for line in f:
                if line.strip():
                    self.offs.append(off)
                off += len(line)

    def __len__(self):
        return len(self.offs)

    def get(self, i: int) -> str:
        with open(self.path, "rb") as f:
            f.seek(self.offs[i])
            return json.loads(f.readline())["text"]


class WindowStream:
    """Deterministic window iterator: state = (epoch, doc_pos, win_pos) + counters."""

    def __init__(self, source, stok, window_tokens: int, seed: int, min_bytes: int = 16):
        self.src, self.stok, self.wt, self.seed, self.min_bytes = source, stok, window_tokens, seed, min_bytes
        self.epoch, self.doc_pos, self.win_pos = 0, 0, 0
        self._perm_epoch, self._perm = -1, None
        self._doc_key, self._wins = None, []

    def state(self) -> dict:
        return {"epoch": self.epoch, "doc_pos": self.doc_pos, "win_pos": self.win_pos}

    def load(self, st: dict) -> None:
        self.epoch, self.doc_pos, self.win_pos = st["epoch"], st["doc_pos"], st["win_pos"]

    def _doc_windows(self) -> list[str]:
        if self._perm_epoch != self.epoch:
            self._perm = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.src))
            self._perm_epoch = self.epoch
        key = (self.epoch, self.doc_pos)
        if self._doc_key != key:
            text = unicodedata.normalize("NFC", self.src.get(int(self._perm[self.doc_pos])))
            self._wins = [w for w in student_token_windows(text, self.stok, self.wt) if len(w.encode()) >= self.min_bytes]
            self._doc_key = key
        return self._wins

    def next_window(self) -> str:
        while True:
            wins = self._doc_windows()
            if self.win_pos < len(wins):
                w = wins[self.win_pos]
                self.win_pos += 1
                return w
            self.doc_pos, self.win_pos = self.doc_pos + 1, 0
            if self.doc_pos >= len(self.src):
                self.epoch, self.doc_pos = self.epoch + 1, 0


@dataclass
class Counters:
    steps: int = 0
    windows: int = 0
    skipped_misaligned: int = 0
    student_tokens: int = 0
    teacher_tokens: int = 0
    bytes: int = 0
    groups: int = 0
    aligned_bytes: int = 0
    unaligned_bytes: int = 0
    skipped_nonfinite: int = 0


def make_batch(stream: WindowStream, ttok, stok, t_lens, s_lens, t_bos: int, s_bos: int, n: int, ctr: Counters):
    ti, si, als = [], [], []
    while len(ti) < n:
        w = stream.next_window()
        t = [t_bos] + ttok.encode(w, add_special_tokens=False).ids
        s = [s_bos] + stok.encode(w, add_special_tokens=False).ids
        try:
            a = AL.align_sequences(t_lens[np.array(t)], s_lens[np.array(s)])
        except AL.AlignmentError:
            ctr.skipped_misaligned += 1
            continue
        if a.total_bytes != len(w.encode()):
            ctr.skipped_misaligned += 1
            continue
        ti.append(t), si.append(s), als.append(a)
        ctr.windows += 1
        ctr.student_tokens += len(s) - 1
        ctr.teacher_tokens += len(t) - 1
        ctr.bytes += a.total_bytes

    def pad(seqs):
        L = max(map(len, seqs))
        ids = torch.zeros(len(seqs), L, dtype=torch.long)
        mask = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, q in enumerate(seqs):
            ids[i, :len(q)] = torch.tensor(q)
            mask[i, :len(q)] = 1
        return ids, mask
    t_ids, t_mask = pad(ti)
    s_ids, s_mask = pad(si)
    return t_ids, t_mask, s_ids, s_mask, AL.collate_alignments(als, t_ids.shape[1], s_ids.shape[1])


# ---------------------------------------------------------------- schedule
def lr_factor(step: int, total: int, warmup: int, kind: str) -> float:
    """Multiplier for optimizer step index `step` (0-based)."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    if kind == "linear":
        return max(0.0, 1.0 - p)
    if kind == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
    if kind == "wsd":  # stable until 80% of the post-warmup steps, then linear decay
        return 1.0 if p < 0.8 else max(0.0, (1.0 - p) / 0.2)
    raise ValueError(kind)


@dataclass
class Cfg:
    out: str = "alm_run"
    tokens: float = 1e9                 # student tokens
    max_steps: int = 0                  # >0 overrides the step count derived from --tokens
    window_tokens: int = 512
    batch_windows: int = 64             # windows per optimizer step
    micro_batch: int = 8
    lora_r: int = 64
    lora_alpha: float = 64.0
    lora_pattern: str = DEFAULT_LORA_RE
    train_embeddings: bool = True
    lr: float = 1e-5
    embed_lr: float = 0.0               # 0 = same as lr
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.95)
    clip: float = 1.0
    schedule: str = "linear"
    warmup_frac: float = 0.1
    tau: float = 100.0
    gamma: float = 0.1
    debias: bool = True
    diff: str = "binary_kl"
    ce_weight: float = 0.0              # optional hybrid next-token CE on the student's own tokenisation (arm #1: 0)
    bf16: bool = False                  # autocast
    student_dtype: str = "fp32"         # dtype of the frozen student base weights
    grad_ckpt: bool = False
    seed: int = 1996
    log_every: int = 10
    ckpt_every: int = 500
    keep_ckpts: int = 2
    bos_token: str = "<|endoftext|>"
    resume: str = ""                    # "", "auto" or a checkpoint path

    def total_steps(self) -> int:
        return self.max_steps or max(1, math.ceil(self.tokens / (self.batch_windows * self.window_tokens)))


class Trainer:
    def __init__(self, teacher, student, ttok, stok, source, cfg: Cfg, device="cpu", extra_receipt: dict | None = None):
        c = cfg
        if c.micro_batch <= 0 or c.batch_windows % c.micro_batch:
            raise ValueError(f"batch_windows ({c.batch_windows}) must be divisible by micro_batch ({c.micro_batch})")
        self.cfg, self.device = cfg, torch.device(device)
        self.teacher, self.student, self.ttok, self.stok = teacher, student, ttok, stok
        self.extra = extra_receipt or {}
        self.t_lens = AL.token_byte_lengths(ttok, _vocab_rows(teacher))
        self.s_lens = AL.token_byte_lengths(stok, _vocab_rows(student))
        self.t_bmask = AL.boundary_mask(ttok, _vocab_rows(teacher))
        self.s_bmask = AL.boundary_mask(stok, _vocab_rows(student))
        self.t_bos, self.s_bos = ttok.token_to_id(c.bos_token), stok.token_to_id(c.bos_token)
        assert self.t_bos is not None and self.s_bos is not None, f"{c.bos_token} missing from a tokenizer"
        self.stream = WindowStream(source, stok, c.window_tokens, c.seed)
        self.ctr = Counters()
        self.curve: list[dict] = []
        self.step_losses: list[float] = []
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()
        self.lora_names = self._prepare_student()
        self.params = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
        lora = [p for n, p in self.params if n.endswith((".A", ".B"))]
        emb = [p for n, p in self.params if not n.endswith((".A", ".B"))]
        groups = [{"params": lora, "lr": c.lr}] + ([{"params": emb, "lr": c.embed_lr or c.lr}] if emb else [])
        for g in groups:
            g["base_lr"] = g["lr"]
        self.opt = torch.optim.AdamW(groups, betas=c.betas, weight_decay=c.weight_decay,
                                     fused=self.device.type == "cuda")
        self._nonfinite_streak = 0
        self.total = c.total_steps()
        self.warmup = int(c.warmup_frac * self.total)
        self.wall0, self._session_tokens, self._session_tokens0 = None, 0, 0
        self.out = Path(c.out)
        self.out.mkdir(parents=True, exist_ok=True)

    def _prepare_student(self) -> list[str]:
        c, s = self.cfg, self.student
        for p in s.parameters():
            p.requires_grad_(False)
        names = apply_lora(s, c.lora_r, c.lora_alpha, c.lora_pattern)
        if c.train_embeddings:
            s.get_input_embeddings().weight.requires_grad_(True)
            o = s.get_output_embeddings()
            if o is not None:
                o.weight.requires_grad_(True)
        if c.grad_ckpt and hasattr(s, "gradient_checkpointing_enable"):
            s.gradient_checkpointing_enable()
        s.train()
        return names

    # -- one optimizer step
    def _forward_micro(self):
        c = self.cfg
        t_ids, t_mask, s_ids, s_mask, al = make_batch(self.stream, self.ttok, self.stok, self.t_lens, self.s_lens,
                                                      self.t_bos, self.s_bos, c.micro_batch, self.ctr)
        t_ids, t_mask, s_ids, s_mask = (x.to(self.device) for x in (t_ids, t_mask, s_ids, s_mask))
        al = {k: v.to(self.device) for k, v in al.items()}
        amp = torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=c.bf16)
        with torch.no_grad(), amp:
            tl = self.teacher(input_ids=t_ids, attention_mask=t_mask, use_cache=False).logits
            t_main, t_sp = AL.token_stats(tl, t_ids, self.t_bmask.to(self.device))
            del tl
        with amp:
            sl = self.student(input_ids=s_ids, attention_mask=s_mask, use_cache=False).logits
        s_main, s_sp = AL.token_stats(sl, s_ids, self.s_bmask.to(self.device))
        loss, st = AL.alm_loss(t_main, t_sp, s_main, s_sp, al, c.tau, c.gamma, c.debias, c.diff)
        if c.ce_weight:
            m = s_mask.clone()
            m[:, 0] = 0
            loss = loss + c.ce_weight * (-(s_main * m).sum() / m.sum())
        return loss, st

    def step(self) -> dict:
        c = self.cfg
        accum = c.batch_windows // c.micro_batch
        f = lr_factor(self.ctr.steps, self.total, self.warmup, c.schedule)
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * f
        self.opt.zero_grad(set_to_none=True)
        tot, groups, unal, tb = 0.0, 0, 0, 0
        for _ in range(accum):
            loss, st = self._forward_micro()
            if not torch.isfinite(loss).all():
                return self._skip_nonfinite(float("nan"))
            (loss / accum).backward()
            tot += loss.item() / accum
            groups += st.n_groups
            unal += st.unaligned_bytes
            tb += st.total_bytes
            self.ctr.groups += st.n_groups
            self.ctr.aligned_bytes += st.aligned_bytes
            self.ctr.unaligned_bytes += st.unaligned_bytes
        gn = torch.nn.utils.clip_grad_norm_([p for _, p in self.params], c.clip).item()
        if not math.isfinite(gn) or not math.isfinite(tot):
            return self._skip_nonfinite(gn)
        self.opt.step()
        self._nonfinite_streak = 0
        self.ctr.steps += 1
        self.step_losses.append(tot)
        return {"loss": tot, "grad_norm": gn, "lr": self.opt.param_groups[0]["lr"], "groups": groups,
                "unaligned_frac": unal / max(1, tb)}

    def _skip_nonfinite(self, grad_norm: float) -> dict:
        self.ctr.skipped_nonfinite += 1
        self.ctr.steps += 1
        self._nonfinite_streak += 1
        print(f"skipping non-finite step {self.ctr.steps} (loss/grad_norm={grad_norm}); "
              f"consecutive={self._nonfinite_streak}", flush=True)
        if self._nonfinite_streak >= 3:
            self.write_receipt(done=False)
            raise FloatingPointError("3 consecutive optimizer steps had non-finite loss or gradient norm")
        return {"loss": float("nan"), "grad_norm": grad_norm, "lr": self.opt.param_groups[0]["lr"],
                "groups": 0, "unaligned_frac": 0.0, "skipped_nonfinite": True}

    # -- checkpoint / receipt
    def _ckpt_path(self, step: int) -> Path:
        return self.out / f"ckpt_{step:07d}.pt"

    def save(self) -> Path:
        p = self._ckpt_path(self.ctr.steps)
        tmp = p.with_suffix(".tmp")
        torch.save({"params": {n: q.detach().cpu() for n, q in self.params}, "opt": self.opt.state_dict(),
                    "stream": self.stream.state(), "ctr": dataclasses.asdict(self.ctr), "curve": self.curve,
                    "step_losses": self.step_losses, "cfg": dataclasses.asdict(self.cfg)}, tmp)
        os.replace(tmp, p)
        for old in sorted(self.out.glob("ckpt_*.pt"))[:-self.cfg.keep_ckpts]:
            old.unlink()
        self.write_receipt()
        return p

    def load(self, path: str | Path) -> None:
        d = torch.load(path, map_location="cpu", weights_only=False)
        have = dict(self.params)
        assert set(have) == set(d["params"]), "checkpoint trainable set differs from this run"
        with torch.no_grad():
            for n, q in d["params"].items():
                have[n].copy_(q.to(have[n].dtype))
        self.opt.load_state_dict(d["opt"])
        saved_cfg = d.get("cfg", {})
        current_cfg = dataclasses.asdict(self.cfg)
        for key, current in current_cfg.items():
            if key not in ("lr", "embed_lr") and key in saved_cfg and saved_cfg[key] != current:
                print(f"resume cfg differs for {key}: saved={saved_cfg[key]!r} current={current!r}", flush=True)
        for i, group in enumerate(self.opt.param_groups):
            name = "lr" if i == 0 else "embed_lr"
            base_lr = current_cfg[name] or current_cfg["lr"]
            old_lr = group.get("base_lr", group.get("lr"))
            if old_lr != base_lr:
                print(f"resume base_lr differs for {name}: saved={old_lr!r} current={base_lr!r}", flush=True)
            group["base_lr"] = base_lr
        self.stream.load(d["stream"])
        self.ctr = Counters(**d["ctr"])
        self.curve, self.step_losses = d["curve"], d["step_losses"]

    def latest(self) -> Path | None:
        c = sorted(self.out.glob("ckpt_*.pt"))
        return c[-1] if c else None

    def write_receipt(self, done: bool = False) -> None:
        wall = (time.time() - self.wall0) if self.wall0 else 0.0
        dev = self.device
        r = {"done": done, "cfg": dataclasses.asdict(self.cfg), "total_steps_planned": self.total,
             "counters": dataclasses.asdict(self.ctr), "loss_curve": self.curve,
             "wall_seconds_this_session": round(wall, 1),
             "student_tokens_per_s_this_session": round(self._session_tokens / wall, 1) if wall else None,
             "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
             "peak_mem_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else None,
             "torch": torch.__version__, "lora_modules": len(self.lora_names),
             "trainable_params": sum(p.numel() for _, p in self.params), **self.extra}
        (self.out / "receipt.json").write_text(json.dumps(r, indent=1))

    def train(self, until: int = 0) -> dict:
        """Run to the planned step count (or `until` steps, for tests / staged runs)."""
        c = self.cfg
        if c.resume:
            p = self.latest() if c.resume == "auto" else Path(c.resume)
            if p:
                self.load(p)
                print(f"resumed {p} at step {self.ctr.steps}", flush=True)
        self.wall0, self._session_tokens0 = time.time(), self.ctr.student_tokens
        run_loss = []
        stop = min(self.total, until) if until else self.total
        while self.ctr.steps < stop:
            r = self.step()
            if r.get("skipped_nonfinite"):
                continue
            run_loss.append(r["loss"])
            if self.ctr.steps % c.log_every == 0 or self.ctr.steps == stop:
                self._session_tokens = self.ctr.student_tokens - self._session_tokens0
                rec = {"step": self.ctr.steps, "loss": float(np.mean(run_loss)), "lr": r["lr"],
                       "grad_norm": r["grad_norm"], "groups": r["groups"], "unaligned_frac": r["unaligned_frac"],
                       "student_tokens": self.ctr.student_tokens, "t": round(time.time() - self.wall0, 1)}
                self.curve.append(rec)
                run_loss = []
                print(json.dumps(rec), flush=True)
            if c.ckpt_every and self.ctr.steps % c.ckpt_every == 0:
                self._session_tokens = self.ctr.student_tokens - self._session_tokens0
                self.save()
        self._session_tokens = self.ctr.student_tokens - self._session_tokens0
        self.save()
        self.write_receipt(done=self.ctr.steps >= self.total)
        return json.loads((self.out / "receipt.json").read_text())


def _vocab_rows(model) -> int:
    return model.get_input_embeddings().weight.shape[0]


def export_merged(student: nn.Module, out_dir: str | Path, student_tokenizer: str | Path) -> None:
    """Merge LoRA into the base weights and save an HF directory the Stage 2 scorers can load
    (teacher_bpb.py --model-dir OUT --tokenizer OUT/tokenizer.json). UNVERIFIED with the real Qwen3.5 classes."""
    import shutil
    lost_frac = merge_lora_fp32(student)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    student.save_pretrained(out_dir, safe_serialization=True)
    shutil.copy(student_tokenizer, Path(out_dir) / "tokenizer.json")
    receipt_path = Path(out_dir).parent / "receipt.json"
    if receipt_path.exists():
        r = json.loads(receipt_path.read_text())
        r["merge_bf16_lost_frac"] = lost_frac
        receipt_path.write_text(json.dumps(r, indent=1))


@torch.no_grad()
def merge_bf16_lost_fraction(model: nn.Module) -> float:
    """Fraction of LoRA delta elements smaller than half a bf16 ULP at the base weight."""
    lost = total = 0
    for module in model.modules():
        if isinstance(module, LoRALinear):
            base = module.base.weight.detach().float()
            delta = (module.scale * (module.B.float() @ module.A.float())).abs()
            bf = base.to(torch.bfloat16)
            up = torch.nextafter(bf, torch.full_like(bf, float("inf"))).float()
            ulp = (up - bf.float()).abs()
            lost += int((delta < (ulp * 0.5)).sum().item())
            total += delta.numel()
    return lost / total if total else 0.0


@torch.no_grad()
def merge_lora_fp32(model: nn.Module) -> float:
    """Record bf16 loss risk, promote all weights, then merge every LoRA delta in fp32."""
    lost_frac = merge_bf16_lost_fraction(model)
    model.to(dtype=torch.float32)
    merge_lora(model)
    return lost_frac


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", required=True, help="local HF snapshot dir of the ORIGINAL model (pinned revision)")
    ap.add_argument("--init", required=True, help="transfer_init.py output .safetensors (embed [+ head])")
    ap.add_argument("--student-tokenizer", default="experiments/t64_quality/tokenizer.json")
    ap.add_argument("--data", required=True, help="train-docs JSONL with a 'text' field")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train-embeddings", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast")
    ap.add_argument("--export", default="", help="after training, merge LoRA and save an HF dir here")
    d = Cfg()
    for f in dataclasses.fields(Cfg):
        if f.name in ("out", "train_embeddings", "bf16", "betas", "debias", "grad_ckpt"):
            continue
        t = type(getattr(d, f.name))
        ap.add_argument("--" + f.name.replace("_", "-"), type=(float if f.name == "tokens" else t),
                        default=getattr(d, f.name))
    ap.add_argument("--no-debias", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--beta2", type=float, default=0.95)
    a = ap.parse_args()
    cfgd = {f.name: getattr(a, f.name) for f in dataclasses.fields(Cfg)
            if hasattr(a, f.name) and f.name not in ("betas", "debias", "train_embeddings", "bf16", "out")}
    cfg = Cfg(out=a.out, train_embeddings=a.train_embeddings, bf16=a.bf16, debias=not a.no_debias,
              betas=(0.9, a.beta2), **cfgd)

    from safetensors.torch import load_file
    from teacher_bpb import load_hf_causal_lm
    tj = Path(a.teacher) / "tokenizer.json"
    ttok, stok = load_tokenizer(tj), load_tokenizer(a.student_tokenizer)
    sdt = "fp32" if cfg.student_dtype == "fp32" else "bf16"
    teacher = load_hf_causal_lm(a.teacher, "bf16", a.device)
    student = load_hf_causal_lm(a.teacher, sdt, a.device)
    tabs = load_file(a.init)
    torch.manual_seed(cfg.seed)
    replace_vocab(student, tabs["embed"], tabs.get("head"), dtype=torch.float32)
    extra = {"inputs": {"teacher_dir": a.teacher, "teacher_tokenizer_sha256": sha256_file(tj),
                        "student_tokenizer_sha256": sha256_file(a.student_tokenizer),
                        "init_sha256": sha256_file(a.init), "data_sha256": sha256_file(a.data)},
             "status": "UNVERIFIED on real Qwen3.5 until the smoke run reports"}
    src = JsonlSource(a.data)
    tr = Trainer(teacher, student, ttok, stok, src, cfg, a.device, extra)
    rec = tr.train()
    print(json.dumps({k: rec[k] for k in ("gpu", "peak_mem_gb", "wall_seconds_this_session",
                                          "student_tokens_per_s_this_session")}, indent=1))
    if a.export:
        export_merged(student, a.export, a.student_tokenizer)


if __name__ == "__main__":
    main()
