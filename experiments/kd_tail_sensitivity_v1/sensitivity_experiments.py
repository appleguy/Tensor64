"""T-73 (ANALYTIC): synthetic student/teacher cases for the top32+tail bucket objective.

Everything here is synthetic and deterministic: no cache rows, no model scoring, no real
teacher logits. Full-vocabulary teacher completions are explicit ANALYTIC devices used only
to show that true CE depends on within-tail allocation while the bucket objective does not.

Cases:
  1. Same cached (top32) mass, different within-tail student allocations (A-D, plus E):
     bucket loss, cached-id gradients and aggregate tail gradient must be identical;
     true CE against fixed synthetic completions must differ.
  2. Fixed student, different teacher tail completions consistent with the same (q, t):
     bucket loss must be identical; true CE must differ.
  3. Limiting cases: t=0 (reduces to CE against embedded 32-point teacher), large tail
     t=0.5, concentrated-missing-token contrast (student mass ~0 where teacher tail concentrates).
  4. Reference vs pinned torch kd_term (loss + autograd gradient) and finite-difference
     cross-check of the analytic gradient.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
_root = _here.parent.parent
for pth in (str(_here), str(_root)):
    if pth not in sys.path:
        sys.path.insert(0, pth)

import kd_tail_ref as ref  # noqa: E402
from experiments.t64_quality.kd_loss_v1 import kd_term  # noqa: E402
import torch  # noqa: E402

V = 16384          # student vocab from the pinned manifest
C = np.arange(32)  # cached ids (symbolic)
M, N2 = 100, 200   # synthetic focus ids outside C
NON = np.setdiff1d(np.arange(V), C)
P_CACHED = 0.9     # student mass on cached ids (tau = 0.1)


def teacher_q(t: float) -> np.ndarray:
    w = 2.0 ** (-C / 8.0)
    return (1.0 - t) * w / w.sum()


def student_p(alloc: str) -> np.ndarray:
    w = 2.0 ** (-C / 5.0)
    p = np.zeros(V, dtype=np.float64)
    p[C] = P_CACHED * w / w.sum()
    rest = 1.0 - P_CACHED
    if alloc == "A_uniform":
        p[NON] = rest / len(NON)
    elif alloc == "B_concentrated":
        p[M] = rest - 0.001
        p[np.setdiff1d(NON, [M])] = 0.001 / (len(NON) - 1)
    elif alloc == "C_split":
        p[M] = p[N2] = (rest - 0.002) / 2.0
        p[np.setdiff1d(NON, [M, N2])] = 0.002 / (len(NON) - 2)
    elif alloc == "D_mostly_one":
        p[M] = rest - 0.011
        p[np.setdiff1d(NON, [M])] = 0.011 / (len(NON) - 1)
    elif alloc == "E_missing_token":
        p[M] = 0.0001
        p[np.setdiff1d(NON, [M])] = (rest - 0.0001) / (len(NON) - 1)
    else:
        raise ValueError(alloc)
    assert abs(p.sum() - 1.0) < 1e-14
    return p


def torch_case(lg64: np.ndarray, q: np.ndarray, t: float):
    lg = torch.tensor(lg64, dtype=torch.float32).reshape(1, 1, V).requires_grad_(True)
    y = torch.zeros(1, 1, dtype=torch.int64)
    ti = torch.tensor(C, dtype=torch.int64).reshape(1, 1, 32)
    qt = torch.tensor(q, dtype=torch.float32).reshape(1, 1, 32)
    tt = torch.tensor([t], dtype=torch.float32).reshape(1, 1)
    v = torch.ones(1, 1, dtype=torch.bool)
    loss = kd_term(lg, y, ti, qt, tt, v)
    loss.backward()
    return float(loss.item()), lg.grad.reshape(-1).detach().numpy()


def case(lg: np.ndarray, q: np.ndarray, t: float, name: str) -> dict:
    loss_ref = float(ref.bucket_loss64(lg, q, t, C))
    grad_ref = ref.bucket_grad64(lg, q, t, C)
    grad_fd = ref.finite_diff_grad64(lg, q, t, C)
    loss_t, grad_t = torch_case(lg, q, t)
    return {
        "name": name, "t": t,
        "loss_ref": loss_ref, "loss_torch": loss_t,
        "loss_abs_diff": abs(loss_ref - loss_t),
        "grad_max_abs_diff_ref_torch": float(np.abs(grad_ref - grad_t).max()),
        "grad_fd_max_abs_diff": float(np.abs(grad_ref - grad_fd).max()),
        "grad_sum_shift_invariance": float(grad_ref.sum()),
        "conservation": {
            "student_softmax_sum_minus_1": float(softmax_sum_err(lg)),
            "teacher_q_sum_plus_t_minus_1": abs(float(q.sum()) + t - 1.0),
        },
    }


def softmax_sum_err(lg: np.ndarray) -> float:
    return float(ref.softmax64(lg).sum() - 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    out = {"task": "T-73", "evidence": "ANALYTIC", "label": "UNCLEAN",
           "vocab": V, "cached_ids": [int(C[0]), int(C[-1])], "focus_ids": [M, N2],
           "student_cached_mass": P_CACHED, "cases": [], "checks": {}, "residuals": [
               "synthetic students/teachers only; no real teacher logits exist in or are invented for the cache",
               "true-CE numbers use explicit synthetic full-vocabulary completions (ANALYTIC device)",
               "no KD-quality or teacher-quality claim",
           ]}

    # --- 1. same cached mass, different within-tail student allocations ---------------
    base_t = 0.05
    q = teacher_q(base_t)
    completions = {k: ref.make_teacher_completion(q, base_t, C, V, k)
                   for k in ("uniform", "concentrated", "split")}
    students = {}
    for alloc in ("A_uniform", "B_concentrated", "C_split", "D_mostly_one", "E_missing_token"):
        p = student_p(alloc)
        lg = np.log(p)
        students[alloc] = p
        c = case(lg, q, base_t, f"student_{alloc}")
        c["true_ce"] = {k: ref.ce_full64(p, tv) for k, tv in completions.items()}
        c["true_ce_grad_at_focus_M"] = {k: float((p - tv)[M]) for k, tv in completions.items()}
        c["bucket_grad_at_focus_M"] = float(ref.bucket_grad64(lg, q, base_t, C)[M])
        c["aggregate_noncached_grad"] = float(ref.bucket_grad64(lg, q, base_t, C)[NON].sum())
        out["cases"].append(c)

    abcd = [c for c in out["cases"] if c["name"] in
            ("student_A_uniform", "student_B_concentrated", "student_C_split", "student_D_mostly_one")]
    out["checks"]["same_top32_bucket_loss_max_spread"] = max(c["loss_ref"] for c in abcd) - min(c["loss_ref"] for c in abcd)
    gc = [ref.bucket_grad64(np.log(students[a]), q, base_t, C)[C]
          for a in ("A_uniform", "B_concentrated", "D_mostly_one")]
    out["checks"]["same_top32_cached_grad_max_diff"] = float(np.abs(gc[0] - gc[1]).max())
    out["checks"]["same_top32_cached_grad_max_diff_2"] = float(np.abs(gc[0] - gc[2]).max())
    agg = [c["aggregate_noncached_grad"] for c in abcd]
    out["checks"]["same_top32_agg_tail_grad_max_spread"] = max(agg) - min(agg)
    ce_vals = [c["true_ce"]["concentrated"] for c in abcd]
    out["checks"]["same_top32_true_ce_spread_conc_teacher"] = max(ce_vals) - min(ce_vals)

    # --- 2. fixed student, different teacher completions ------------------------------
    pA = students["A_uniform"]
    lgA = np.log(pA)
    tcase = {}
    for k, tv in completions.items():
        tcase[k] = {"true_ce": ref.ce_full64(pA, tv),
                    "true_ce_grad_at_focus_M": float((pA - tv)[M]),
                    "bucket_loss_ref": float(ref.bucket_loss64(lgA, q, base_t, C))}
    out["checks"]["teacher_side_bucket_loss_max_spread"] = max(v["bucket_loss_ref"] for v in tcase.values()) - min(v["bucket_loss_ref"] for v in tcase.values())
    out["checks"]["teacher_side_true_ce"] = {k: v["true_ce"] for k, v in tcase.items()}
    out["cases"].append({"name": "fixed_student_A_teacher_side", "t": base_t, "detail": tcase})

    # --- 3. limiting cases ------------------------------------------------------------
    for t_lim in (0.0, 0.5):
        q_l = teacher_q(t_lim)
        out["cases"].append(case(lgA, q_l, t_lim, f"limit_t{t_lim}_student_A"))
    q0 = teacher_q(0.0)
    p_embed = np.zeros(V); p_embed[C] = q0
    ce_embed = ref.ce_full64(pA, p_embed)
    out["checks"]["t0_bucket_loss_minus_embedded_ce"] = float(ref.bucket_loss64(lgA, q0, 0.0, C)) - ce_embed
    out["checks"]["t0_grad_minus_p_minus_qembed_max"] = float(np.abs(ref.bucket_grad64(lgA, q0, 0.0, C) - (pA - p_embed)).max())

    # concentrated-missing-token contrast under the concentrated completion
    pB, pE = students["B_concentrated"], students["E_missing_token"]
    tv = completions["concentrated"]
    out["checks"]["missing_token"] = {
        "teacher_mass_at_M": float(tv[M]),
        "student_B_mass_at_M": float(pB[M]), "student_E_mass_at_M": float(pE[M]),
        "bucket_grad_at_M_B": float(ref.bucket_grad64(np.log(pB), q, base_t, C)[M]),
        "bucket_grad_at_M_E": float(ref.bucket_grad64(np.log(pE), q, base_t, C)[M]),
        "true_ce_grad_at_M_B": float((pB - tv)[M]),
        "true_ce_grad_at_M_E": float((pE - tv)[M]),
        "true_ce_B": ref.ce_full64(pB, tv), "true_ce_E": ref.ce_full64(pE, tv),
    }

    out["max_ref_torch_loss_diff"] = max(c["loss_abs_diff"] for c in out["cases"] if "loss_abs_diff" in c)
    out["max_ref_torch_grad_diff"] = max(c["grad_max_abs_diff_ref_torch"] for c in out["cases"] if "grad_max_abs_diff_ref_torch" in c)
    out["max_fd_diff"] = max(c["grad_fd_max_abs_diff"] for c in out["cases"] if "grad_fd_max_abs_diff" in c)

    (args.out / "sensitivity_results_T-73.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("checks", "max_ref_torch_loss_diff", "max_ref_torch_grad_diff", "max_fd_diff")}, indent=2))


if __name__ == "__main__":
    main()
