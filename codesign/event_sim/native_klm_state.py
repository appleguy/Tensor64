"""Stress S5's GDN-2 one-stripe working set and stored precision at c128.

A local full-matrix FP32 result supplies the reference, using exactly
the prior FLA-checked equations and fixture. No learned weights are used.
"""
import json
import numpy as np

from .gdn2_tick import HEAD_DIM, HEADS, SHAPE, decode, errors, fixture

STRIPE = 8


def in_place(state, q, k, value, log_decay, erase, write):
    """Finish each independent eight-value stripe before touching the next.

    The matrix read for the current output uses full precision. Only the
    state retained for the next token is narrowed for the half-store lane.
    """
    read = np.empty(SHAPE, np.float32)
    tile = np.empty((HEAD_DIM, STRIPE), np.float32)
    scale = np.float32(1 / np.sqrt(HEAD_DIM))
    for h in range(HEADS):
        damp = np.exp(log_decay[h])
        bk, query = erase[h] * k[h], scale * q[h]
        for start in range(0, HEAD_DIM, STRIPE):
            axis = slice(start, start + STRIPE)
            target = state[h, :, axis]
            np.multiply(target, damp[:, None], out=tile)
            v = write[h, axis] * value[h, axis] - np.einsum("k,kv->v", bk, tile)
            # Keep the full damped stripe live until
            # the erase reduction and resulting rank-one correction are known.
            for j in range(HEAD_DIM):
                tile[j] += k[h, j] * v
            read[h, axis] = np.einsum("k,kv->v", query, tile)
            target[:] = tile
    return read, state


def trial(kind):
    x,signals,weights = fixture(kind)
    # Two independent documents, each within capacity. Reuse the first
    # 32 rows for a short measurement as well as the 128-row endpoint.
    lengths = (128,32)
    exact, final, _ = decode(x,signals,weights,lengths)
    cases = {}
    for key, opts in {
        "in_place":dict(update=in_place),
        "half_conv":dict(ring_dtype=np.float16,update=in_place),
        "half_store":dict(state_dtype=np.float16,ring_dtype=np.float16,update=in_place),
        **{f"fixed_q{n}":dict(frac=n,ring_dtype=np.float16) for n in range(8,16)}
    }.items():
        out, state, clips = decode(x,signals,weights,lengths,**opts)
        fresh, last, _ = decode(x[128:],signals[128:],weights,(32,),**opts)
        assert np.array_equal(out[128:],fresh) and np.array_equal(state[1],last[0])
        if key == "in_place":
            np.testing.assert_allclose(out,exact,rtol=1e-5,atol=1e-5)
            np.testing.assert_allclose(state,final,rtol=1e-5,atol=1e-5)
        _, _, only = decode(x,signals,weights,(128,),**opts) if "frac" in opts else (None,None,{})
        cases[key] = dict(first32=errors(out[:32], exact[:32]), first128=errors(out[:128], exact[:128]),
                          last32=errors(out[96:128], exact[96:128]), fresh32=errors(fresh, exact[128:]),
                          first_state=errors(state[0], final[0]), fresh_state=errors(last[0], final[1]),
                          reset_exact=True,
                          clips128=dict(only), clips_all=dict(clips))
    return dict(reference_peak=float(np.max(np.abs(final[0]))), cases=cases)


def run():
    return dict(evidence="HOST-SYNTHETIC", positions=[128,32], stripe_bytes=STRIPE*HEAD_DIM*4,
                reference="Local full-matrix FP32. Signed paths use wide integer dots.",
                fixtures={name:trial(name) for name in ("varied","retentive")})


if __name__ == "__main__":
    print(json.dumps(run(),sort_keys=True))
