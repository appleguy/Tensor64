#!/usr/bin/env python3
"""SYNTHETIC/TOY only: analytic 128-class KD losses and gradients. CPU+NumPy."""
from __future__ import annotations
import argparse
import json
import numpy as np


def softmax(z):
    a = np.exp(z - np.max(z))
    return a / a.sum()


def kl(p, q):
    return float(np.sum(p * (np.log(p) - np.log(q))))


def teacher_distribution(v=128):
    # Three head modes plus a sizeable Zipf tail. All numbers SYNTHETIC.
    x = np.arange(1, v + 1, dtype=np.float64)
    tail = (x[3:] - 2.0) ** (-1.08)
    tail = tail / tail.sum()
    p = np.zeros(v, dtype=np.float64)
    p[:3] = (0.24, 0.19, 0.13)
    p[3:] = 0.44 * tail
    np.testing.assert_allclose(p.sum(), 1.0, atol=1e-12)
    return p


def loss_grad(name, z, p, top):
    q = softmax(z)
    mask = np.zeros(len(p), dtype=bool)
    mask[top] = True
    pm, qm = p[mask].sum(), q[mask].sum()
    if name == 'full_fkl':
        loss = kl(p, q)
        grad = q - p
    elif name == 'bucket_fkl':
        pt = 1.0 - pm
        qt = 1.0 - qm
        loss = float(np.sum(p[mask] * (np.log(p[mask]) - np.log(q[mask]))) + pt * (np.log(pt) - np.log(qt)))
        grad = q - p * mask
        grad[~mask] -= pt * q[~mask] / qt
    elif name == 'renorm_topk':
        # Legacy cautionary control: condition BOTH p and q on top-k.
        a, b = p[mask] / pm, q[mask] / qm
        loss = kl(a, b)
        grad = np.zeros(len(q), dtype=np.float64)
        grad[mask] = b - a
    elif name == 'full_rkl':
        ratio = np.log(q) - np.log(p)
        loss = float(np.sum(q * ratio))
        grad = q * (ratio - loss)
    else:
        raise ValueError(name)
    return loss, grad


def finite_difference(name, z, p, top, eps=1e-5):
    f, g = loss_grad(name, z, p, top)
    # Probe selected head/tail logits and an arbitrary direction.
    rng = np.random.default_rng(4401)
    vectors = [np.eye(len(z))[i] for i in (0, 2, 5, 20, 92)]
    vectors.append(rng.normal(size=len(z)) / np.sqrt(len(z)))
    for v in vectors:
        lp = loss_grad(name, z + eps * v, p, top)[0]
        lm = loss_grad(name, z - eps * v, p, top)[0]
        num = (lp - lm) / (2 * eps)
        ana = float(g @ v)
        if not np.isclose(num, ana, atol=2e-7, rtol=2e-5):
            raise AssertionError((name, num, ana))
    return True


def run_case(case, p, top, steps, learning_rate):
    q0 = p.copy()
    if case == 'starved_tail':
        q0[:3] *= 3.8
        q0[3:] *= .34 * np.linspace(.6, 1.4, len(p) - 3)
    elif case == 'starved_head':
        q0[:3] *= .32
        q0[3:] *= 2.0 * np.linspace(1.5, .5, len(p) - 3)
    else:
        raise ValueError(case)
    q0 /= q0.sum()
    z0 = np.log(q0)
    names = ('full_fkl', 'bucket_fkl', 'renorm_topk', 'full_rkl')
    out = {'case': case, 'teacher_topk_mass': round(float(p[top].sum()), 7),
           'teacher_tail_mass': round(float(1-p[top].sum()), 7), 'runs': []}
    for name in names:
        z = z0.copy()
        _, g0 = loss_grad(name, z, p, top)
        gfull = loss_grad('full_fkl', z, p, top)[1]
        row = {'loss': name,
               'initial_gradient_l2_error_vs_full': round(float(np.linalg.norm(g0-gfull)), 7),
               'initial_tail_gradient_l1': round(float(np.abs(g0[np.setdiff1d(np.arange(len(p)), top)]).sum()), 7),
               'trajectory': []}
        for t in range(steps + 1):
            if t in (0, steps//4, steps):
                q = softmax(z)
                row['trajectory'].append({
                    'step':t, 'student_topk_mass':round(float(q[top].sum()), 7),
                    'student_tail_mass':round(float(1-q[top].sum()), 7),
                    'full_forward_kl':round(kl(p, q), 7),
                    'full_reverse_kl':round(kl(q, p), 7),
                    'student_entropy_nats':round(float(-np.sum(q*np.log(q))), 7)})
            if t < steps:
                _, grad = loss_grad(name, z, p, top)
                z -= learning_rate * grad
        out['runs'].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=120)
    ap.add_argument('--lr', type=float, default=2.0)
    args = ap.parse_args()
    if not (1 <= args.steps <= 1000 and 0 < args.lr <= 5):
        ap.error('bounded CPU experiment: steps 1..1000 and lr in (0, 5]')
    p = teacher_distribution()
    top = np.argsort(p)[-8:]
    z = np.log(p) + np.linspace(-1, 1, len(p))
    tests = {name:finite_difference(name,z,p,top) for name in
             ('full_fkl','bucket_fkl','renorm_topk','full_rkl')}
    data = {'label':'SYNTHETIC/TOY: not teacher inference or 90M training',
            'vocab':len(p), 'topk':len(top), 'steps':args.steps,
            'learning_rate':args.lr, 'finite_difference_gradient_checks':tests,
            'cases':[run_case('starved_tail',p,top,args.steps,args.lr),
                     run_case('starved_head',p,top,args.steps,args.lr)]}
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
