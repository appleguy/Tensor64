"""Sparse top-32 KD loss for the D640 student (t-train.10.6 decisions).

loss = CE + lam * KD, KD only with kd=True (off == pure CE).
KD at a position needs (a) strictly 1:1 alignment (teacher token start is a student token start;
misaligned positions get CE only) and (b) teacher candidates that project exactly onto one student
token (`proj[teacher_id]`, -1 = no exact 1-token projection). The projected mass is renormalized
(q) and scored as sum q*(log q - log p_student); the term is scaled by the exact projected mass,
so a position whose top-32 mostly fails to project, or carries little captured mass, counts
little. The top-32 is never treated as the full teacher distribution; `stats` reports captured
mass m, exact mass, unprojected remainder (m - exact) and the uncaptured tail (1 - m).
"""
import torch
import torch.nn.functional as F


def sparse_kd_loss(logits, targets, teacher_ids, teacher_lp, proj, aligned,
                   lam=1.0, kd=False, ignore_index=-100):
    """logits [N,V]; targets [N]; teacher_ids/teacher_lp [N,K]; proj [Vt] long; aligned [N] bool."""
    ce = F.cross_entropy(logits.float(), targets, ignore_index=ignore_index)
    if not kd:
        return ce, {'ce': float(ce), 'kd': 0.0}
    valid = targets != ignore_index
    p = teacher_lp.float().exp()
    sid = proj[teacher_ids]
    ok = sid >= 0
    pe = torch.where(ok, p, torch.zeros_like(p))
    m = p.sum(1)
    exact = pe.sum(1)
    use = valid & aligned & (exact > 0)
    logp = F.log_softmax(logits.float(), dim=-1)
    lps = logp.gather(1, sid.clamp(min=0))
    q = pe / exact.clamp(min=1e-30).unsqueeze(1)
    kl = (q * (torch.log(q.clamp(min=1e-30)) - lps)).masked_fill(~ok, 0.0).sum(1)
    w = torch.where(use, exact, torch.zeros_like(exact))
    kd_term = (w * kl).sum() / valid.sum().clamp(min=1)
    n = use.sum().clamp(min=1)
    stats = {'ce': float(ce), 'kd': float(kd_term), 'kd_positions': int(use.sum()),
             'captured_mass': float((m * use).sum() / n),
             'exact_mass': float((exact * use).sum() / n),
             'unprojected': float(((m - exact) * use).sum() / n),
             'tail': float(((1 - m).clamp(min=0) * use).sum() / n)}
    return ce + lam * kd_term, stats
