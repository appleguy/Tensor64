#!/usr/bin/env python3
"""Independent canonical full-prefix K/V, early carry, final hidden and logits checks."""
import hashlib
import json
import torch
from decoder import ATOL, RTOL, CONTEXT, Graph, sha_tensor
from run_fixtures import HERE, configuration, prompt
from experiments.t64_quality import t64cs_hybrid as hybrid


@torch.no_grad()
def check(g, ids, state):
    assert len(ids) <= CONTEXT
    m = g.model
    original = hybrid.attention
    original_source = None if m.lookahead is None else m.lookahead.set_source
    captured, sources, final = [], [], []

    def attention(*args, **kwargs):
        out, kv = original(*args, **kwargs)
        captured.append(tuple(t.clone() for t in kv))
        return out, kv

    def source(ctx, x):
        sources.append(m.lookahead.early_norm(x).clone())
        return original_source(ctx, x)

    hook = m.final_norm.register_forward_hook(lambda module, inputs, output: final.append(output.clone()))
    hybrid.attention = attention
    if m.lookahead is not None:
        m.lookahead.set_source = source
    try:
        logits = m(torch.tensor([ids]))[0]
    finally:
        hybrid.attention = original
        if m.lookahead is not None:
            m.lookahead.set_source = original_source
        hook.remove()
    checks = []

    def compare(name, actual, expected):
        assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
        assert torch.allclose(actual, expected, atol=ATOL, rtol=RTOL), name
        checks.append(dict(component=name, max_abs_error=float((actual - expected).abs().max()),
                           exact_bits=sha_tensor(actual) == sha_tensor(expected)))

    t = 0
    for gi, loops in enumerate(g.cfg.group_loop_counts):
        for r in range(loops):
            for layer in range(g.cfg.n_physical_layers):
                k, v = captured[t]
                if not g.cfg.kv_share_loops or r == 0:
                    key = g.key(gi, r, layer)
                    stored_k, stored_v = state.rings[key]
                    compare(key + '/K', stored_k[:, :, :len(ids)], k)
                    compare(key + '/V', stored_v[:, :, :len(ids)], v)
                t += 1
    compare('final_hidden', state.final, final[-1][:, -1:])
    compare('last_logits', state.logits, logits[:, -1:])
    if sources:
        compare('early_carry', state.early, sources[0][:, -1:])
    assert int(state.logits.argmax(-1)) == int(logits[:, -1:].argmax(-1))
    return dict(positions=len(ids), components=checks, exact_greedy=True, atol=ATOL, rtol=RTOL)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    output = []
    for profile, lengths in [('arch_a_graph', [1, 7, 248, 255, 256]),
                             ('unshared_per_step', [7, 255, 256]),
                             ('current', [7, 255, 256]),
                             ('arch_width', [7, 255, 256])]:
        g = Graph(configuration(profile), 176)
        s = g.initial()
        ids = prompt(max(lengths), g.cfg.vocab_size)
        for j, token in enumerate(ids, 1):
            s = g.step(s, token)
            if j in lengths:
                result = check(g, ids[:j], s)
                result['profile'] = profile
                output.append(result)
    result = dict(status='PASS', claim_class='HOST_SYNTHETIC_UNCLEAN',
                  full_prefix_state_checks=output,
                  note='Nonexact canonical-shape diagnostic; transaction comparisons remain byte exact.')
    path = HERE / 'canonical-state-results.json'
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status='PASS', cases=len(output),
                         components=sum(len(x['components']) for x in output), output=str(path))))


if __name__ == '__main__':
    main()
