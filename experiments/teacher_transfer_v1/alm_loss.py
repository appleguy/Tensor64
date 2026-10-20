#!/usr/bin/env python3
"""Approximate Likelihood Matching (ALM) loss in PyTorch for byte-level BPE teacher/student pairs (plan Stage 3).

Paper: Minixhofer et al., arXiv 2503.20083 (v4, NeurIPS 2025). Reference code: github.com/bminixhofer/tokenkit
(Apache-2.0, JAX; commit bcacdef): tokenkit/training/losses.py compute_alm_loss, tokenkit/align.py,
tokenkit/utils.py get_space_mask, docs/pytorch_alm_from_scratch.ipynb (naive PyTorch, no debiasing or merging).
No maintained PyTorch library exists, so this is a reimplementation of the tokenkit defaults
(alm_mode = merge_by_space_prob + append_space, binary loss, tau = 100, gamma = 0.1), specialised to our case:
BOTH tokenizers are byte-level BPE, so token boundaries are exact byte offsets and no "byteify" step is needed.

Pipeline for one text window (teacher and student both see [bos] + tokens of the SAME byte string):
  1. align_sequences: byte-length cumsums of both token sequences; the shared cumulative offsets are the chunk
     boundaries (greedy shortest aligned chunks, as in tokenkit get_alignment_indices). Every byte lies in exactly
     one chunk. If the two token streams do not spell the same bytes, AlignmentError (caller skips the window).
  2. token_stats: per-position log p(next token) on the main path and log of the total probability of the
     "boundary" tokens (tokens whose first byte is space / newline / tab, or a special token) = the outcome-debiasing
     term of paper Sec 3.1 (tokenkit append_space).
  3. alm_loss: chunk log-likelihood = sum of main-path token log-probs (+ boundary log-prob of the position after the
     chunk if debias); chunks are merged until the TEACHER's boundary probability >= gamma (paper Sec 3.1 constraint
     c(i,j,k,l); tokenkit merge_by_space_prob); a trailing run that never reaches gamma is dropped and its bytes are
     reported as unaligned. The loss is the binarised f-divergence of the paper's ALM Objective with temperature tau:
         f(p_T^(1/tau) || p_S^(1/tau)) + f(1-p_T^(1/tau) || 1-p_S^(1/tau)),  f = KL  (binary_kl)
     or binary cross-entropy (binary_ce, what tokenkit trains with; same gradient, differs by a teacher-only constant).
     Mean over aligned chunks (tokenkit distill_main_path_numerator/denominator = chunk_count).
Teacher inputs are detached: gradients reach only the student.
Not implemented (not used by the paper for subword->subword transfer, Appendix B): hidden-state alignment loss and
GradMag loss balancing (only one loss component here).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from tt_common import token_bytes

BOUNDARY_BYTES = (0x20, 0x0A, 0x09)  # space, newline, tab (tokenkit space_mask_mode space+tab+newline, + special)


class AlignmentError(ValueError):
    pass


# ---------------------------------------------------------------- tokenizer-side tables
def _special_ids(tok) -> set[int]:
    """Ids of special added tokens: their vocab string is plain ASCII (e.g. '<|endoftext|>'), so it must be
    excluded by flag, not by byte-level decoding; they carry zero text bytes."""
    return {i for i, a in tok.get_added_tokens_decoder().items() if a.special}


def token_byte_lengths(tok, vocab_size: int | None = None) -> np.ndarray:
    """Byte length of every token id (special / non byte-level tokens count 0 bytes). Length = vocab_size."""
    n = vocab_size or tok.get_vocab_size(with_added_tokens=True)
    sp = _special_ids(tok)
    lens = np.zeros(n, dtype=np.int64)
    for i in range(n):
        s = tok.id_to_token(i)
        b = token_bytes(s) if (s is not None and i not in sp) else None
        lens[i] = len(b) if b is not None else 0
    return lens


def boundary_mask(tok, vocab_size: int | None = None, boundary_bytes=BOUNDARY_BYTES, include_special=True) -> torch.Tensor:
    """bool [V]: tokens that start with a boundary byte (paper's set B) or are special tokens."""
    n = vocab_size or tok.get_vocab_size(with_added_tokens=True)
    m = torch.zeros(n, dtype=torch.bool)
    sp = _special_ids(tok)
    for i in range(n):
        s = tok.id_to_token(i)
        if s is None:
            continue
        b = token_bytes(s) if i not in sp else None
        if b is None:
            m[i] = include_special
        elif len(b) and b[0] in boundary_bytes:
            m[i] = True
    return m


# ---------------------------------------------------------------- alignment (CPU)
@dataclass
class ChunkAlignment:
    """Shortest aligned chunks of one window. Position 0 is the shared bos (own chunk id -1)."""
    t_chunk: np.ndarray   # [Tt] chunk id of every teacher position (-1 for bos)
    s_chunk: np.ndarray   # [Ts]
    t_last: np.ndarray    # [C] last teacher position of each chunk
    s_last: np.ndarray    # [C]
    chunk_bytes: np.ndarray  # [C]
    total_bytes: int
    unaligned_bytes: int = 0  # filled by alm_loss stats, not here (alignment itself is exact)

    @property
    def n_chunks(self) -> int:
        return len(self.chunk_bytes)


def align_sequences(t_lens: np.ndarray, s_lens: np.ndarray) -> ChunkAlignment:
    """t_lens/s_lens: byte length per token position, INCLUDING the bos at position 0 (length 0)."""
    t_end = np.cumsum(t_lens)
    s_end = np.cumsum(s_lens)
    total = int(t_end[-1]) if len(t_end) else 0
    if total != (int(s_end[-1]) if len(s_end) else 0):
        raise AlignmentError(f"byte totals differ: teacher {total} vs student {int(s_end[-1])}")
    shared = np.intersect1d(t_end[1:], s_end[1:])  # sorted unique shared cumulative offsets (>0 for non-empty text)
    shared = shared[shared > 0]
    if len(shared) == 0 or shared[-1] != total:
        raise AlignmentError("no shared final boundary")
    t_chunk = np.searchsorted(shared, t_end, side="left").astype(np.int64)
    s_chunk = np.searchsorted(shared, s_end, side="left").astype(np.int64)
    t_chunk[0] = -1
    s_chunk[0] = -1
    C = len(shared)
    t_last = np.full(C, -1, dtype=np.int64)
    s_last = np.full(C, -1, dtype=np.int64)
    for pos in range(1, len(t_chunk)):
        t_last[t_chunk[pos]] = pos
    for pos in range(1, len(s_chunk)):
        s_last[s_chunk[pos]] = pos
    if (t_last < 0).any() or (s_last < 0).any():
        raise AlignmentError("a chunk has no token on one side")
    return ChunkAlignment(t_chunk, s_chunk, t_last, s_last, np.diff(np.concatenate([[0], shared])), total)


def collate_alignments(aligns: list[ChunkAlignment], t_len: int, s_len: int) -> dict[str, torch.Tensor]:
    B, C = len(aligns), max((a.n_chunks for a in aligns), default=0)
    t_chunk = torch.full((B, t_len), -1, dtype=torch.long)
    s_chunk = torch.full((B, s_len), -1, dtype=torch.long)
    t_last = torch.full((B, max(C, 1)), -1, dtype=torch.long)
    s_last = torch.full((B, max(C, 1)), -1, dtype=torch.long)
    cb = torch.zeros(B, max(C, 1), dtype=torch.long)
    for i, a in enumerate(aligns):
        t_chunk[i, :len(a.t_chunk)] = torch.from_numpy(a.t_chunk)
        s_chunk[i, :len(a.s_chunk)] = torch.from_numpy(a.s_chunk)
        t_last[i, :a.n_chunks] = torch.from_numpy(a.t_last)
        s_last[i, :a.n_chunks] = torch.from_numpy(a.s_last)
        cb[i, :a.n_chunks] = torch.from_numpy(a.chunk_bytes)
    return {"t_chunk": t_chunk, "s_chunk": s_chunk, "t_last": t_last, "s_last": s_last, "chunk_bytes": cb}


# ---------------------------------------------------------------- model-side statistics
def token_stats(logits: torch.Tensor, ids: torch.Tensor, bmask: torch.Tensor, pos_chunk: int = 128):
    """Returns (main_lp [B,T], space_lp [B,T]) in fp32.
    main_lp[:, t] = log p(ids[t] | ids[:t]) for t >= 1 (0 at t = 0).
    space_lp[:, t] = log sum_{e in B} p(e | ids[:t+1]), the boundary mass after position t (<= 0).
    Positions are processed in slices so the fp32 copy of a [B, T, 248K] teacher logit tensor is never materialised.
    """
    B, T, V = logits.shape
    bidx = bmask[:V].nonzero().squeeze(-1).to(logits.device)
    tgt = torch.cat([ids[:, 1:], ids.new_zeros(B, 1)], dim=1)
    lse_l, tgt_l, sp_l = [], [], []
    for s in range(0, T, pos_chunk):
        x = logits[:, s:s + pos_chunk].float()
        lse = torch.logsumexp(x, -1)
        lse_l.append(lse)
        tgt_l.append(x.gather(-1, tgt[:, s:s + pos_chunk, None]).squeeze(-1))
        sp_l.append(torch.logsumexp(x.index_select(-1, bidx), -1) if len(bidx) else torch.full_like(lse, -1e4))
    lse, tg, sp = torch.cat(lse_l, 1), torch.cat(tgt_l, 1), torch.cat(sp_l, 1)
    main = torch.zeros(B, T, dtype=lse.dtype, device=lse.device)
    main[:, 1:] = (tg - lse)[:, :-1]
    return main, (sp - lse).clamp(max=0.0)


# ---------------------------------------------------------------- the loss
def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """log(1 - exp(x)) for x < 0 (stable)."""
    return torch.where(x < -math.log(2.0), torch.log1p(-torch.exp(x)), torch.log(-torch.expm1(x)))


def binary_divergence(log_pt: torch.Tensor, log_ps: torch.Tensor, tau: float, kind: str = "binary_kl",
                      eps: float = 1e-6) -> torch.Tensor:
    """Per-chunk binarised divergence of the paper's ALM Objective. Inputs: chunk LOG-probabilities (<= 0)."""
    a = log_pt.float() / tau - eps
    b = log_ps.float() / tau - eps
    ce = -(torch.exp(a) * b + (-torch.expm1(a)) * _log1mexp(b))
    if kind == "binary_ce":
        return ce
    if kind == "binary_kl":
        ent = -(torch.exp(a) * a + (-torch.expm1(a)) * _log1mexp(a))
        return ce - ent
    raise ValueError(kind)


@dataclass
class AlmStats:
    n_chunks_shortest: int = 0
    n_groups: int = 0
    aligned_bytes: int = 0
    unaligned_bytes: int = 0
    total_bytes: int = 0
    extra: dict = field(default_factory=dict)


def _chunk_sums(tok_lp: torch.Tensor, chunk: torch.Tensor, C: int) -> torch.Tensor:
    """sum token log-probs per chunk id -> [B, C]; chunk id -1 (bos / pad) ignored."""
    B = tok_lp.shape[0]
    idx = chunk.clamp(min=0)
    vals = tok_lp * (chunk >= 0)
    return torch.zeros(B, C, dtype=tok_lp.dtype, device=tok_lp.device).scatter_add_(1, idx, vals)


def alm_loss(t_main, t_space, s_main, s_space, al: dict, tau: float = 100.0, gamma: float = 0.1,
             debias: bool = True, diff: str = "binary_kl") -> tuple[torch.Tensor, AlmStats]:
    """t_*: teacher [B,Tt] (detached here), s_*: student [B,Ts]; al: collate_alignments output (same device)."""
    t_main, t_space = t_main.detach(), t_space.detach()
    C = al["t_last"].shape[1]
    valid = al["t_last"] >= 0                                          # [B, C] shortest chunks
    t_lp = _chunk_sums(t_main, al["t_chunk"], C)
    s_lp = _chunk_sums(s_main, al["s_chunk"], C)
    t_sp = t_space.gather(1, al["t_last"].clamp(min=0))
    s_sp = s_space.gather(1, al["s_last"].clamp(min=0))
    # merge shortest chunks until the teacher boundary probability >= gamma (gamma <= 0: no merging)
    closed = valid & (t_sp.exp() >= gamma) if gamma > 0 else valid
    n_closed = closed.sum(1, keepdim=True)                             # [B,1]
    gid = closed.long().cumsum(1) - closed.long()                      # group id of each chunk (exclusive count)
    kept = valid & (gid < n_closed)                                    # trailing unclosed run is dropped
    gid = gid.clamp(max=C - 1)
    zeros = lambda ref: torch.zeros_like(ref)                          # noqa: E731
    g_t = zeros(t_lp).scatter_add_(1, gid, t_lp * kept)
    g_s = zeros(s_lp).scatter_add_(1, gid, s_lp * kept)
    if debias:
        g_t = g_t + zeros(t_sp).scatter_add_(1, gid, t_sp * closed)
        g_s = g_s + zeros(s_sp).scatter_add_(1, gid, s_sp * closed)
    gvalid = torch.arange(C, device=gid.device)[None, :] < n_closed
    per = binary_divergence(g_t.clamp(max=0.0), g_s.clamp(max=0.0), tau, diff)
    n = gvalid.sum()
    loss = (per * gvalid).sum() / n.clamp(min=1)
    cb = al["chunk_bytes"]
    st = AlmStats(n_chunks_shortest=int(valid.sum()), n_groups=int(n), total_bytes=int(cb.sum()),
                  aligned_bytes=int((cb * kept).sum()))
    st.unaligned_bytes = st.total_bytes - st.aligned_bytes
    return loss, st
