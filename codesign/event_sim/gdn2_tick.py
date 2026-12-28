"""Host precision trial and N64 service screen for one cached H1 GDN2 mixer."""
from collections import Counter

import numpy as np

from .h1_k1_tick import FLA_SOURCE, HEAD_DIM, HEADS, VISITS, WIDTH

SHAPE = (HEADS, HEAD_DIM)
STATE_SHAPE = (*SHAPE, HEAD_DIM)
Q15 = 1 << 15
OUTPUT_SHIFT = 7
POSITIONS = (512, 257)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def unit(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-6)


def fixed_update(state, q, k, value, log_decay, erase, write, frac, clips):
    """Eight value lanes per stripe, signed 16-bit state and wide dot accumulation.

    Damping, the write residual and the stored state round to nearest with ties
    toward positive infinity. The final dot remains wide until conversion.
    """
    scale = 1 << frac

    def narrow(data, stage):
        clips[stage] += int(np.count_nonzero((data < -32768) | (data > 32767)))
        return data.clip(-32768, 32767)

    def q15(x):
        return narrow(np.floor(x * Q15 + 0.5).astype(np.int64), "input")

    a, key, query, bk = (q15(x) for x in (np.exp(log_decay), k, q, erase * k))
    wv = narrow(np.floor(write * value * scale + 0.5).astype(np.int64), "write_value")
    # Reshape the value axis to preserve the independent groups of eight lanes.
    cells = state.reshape(HEADS, HEAD_DIM, HEAD_DIM // 8, 8).astype(np.int64)
    damped = (cells * a[:, :, None, None] + Q15 // 2) >> 15
    old = np.sum(damped * bk[:, :, None, None], axis=1, dtype=np.int64)
    residual = narrow((wv.reshape(old.shape) * Q15 - old + Q15 // 2) >> 15, "residual")
    next_state = narrow(damped + ((key[:, :, None, None] * residual[:, None] + Q15 // 2) >> 15), "state")
    out = np.sum(next_state * query[:, :, None, None], axis=1, dtype=np.int64)
    out = ((out + (1 << (OUTPUT_SHIFT - 1))) >> OUTPUT_SHIFT).astype(np.int32)
    output_scale = (Q15 >> OUTPUT_SHIFT) * scale * np.sqrt(np.float32(HEAD_DIM))
    return (out.reshape(SHAPE).astype(np.float32) / output_scale,
            next_state.reshape(STATE_SHAPE).astype(np.int16))


def float_update(state, q, k, value, log_decay, erase, write):
    damped = state.astype(np.float32) * np.exp(log_decay)[..., None]
    residual = write * value - np.einsum("hk,hkv->hv", k * erase, damped)
    next_state = damped + k[..., None] * residual[:, None]
    read = np.einsum("hk,hkv->hv", q / np.sqrt(np.float32(HEAD_DIM)), next_state)
    return read, next_state


def decode(inputs, signals, weights, lengths, *, state_dtype=np.float32, ring_dtype=np.float32,
           frac=None, update=float_update):
    """Replay the post-projection mixer, restarting both caches at each document."""
    taps, a_log, dt_bias, gain = weights
    outputs, final, clips = [], [], Counter()
    start = 0
    for length in lengths:
        ring = np.zeros((3, 3, *SHAPE), dtype=ring_dtype)
        state = np.zeros(STATE_SHAPE, dtype=np.int16 if frac is not None else state_dtype)
        for index in range(start, start + length):
            # The live input is FP32; only the three retained inputs are narrowed.
            current = inputs[index]
            mixed = taps[-1] * current + np.sum(taps[:-1] * ring, axis=0)
            ring[:2] = ring[1:3]
            ring[2] = current
            q, k, v = mixed * sigmoid(mixed)
            f, b, w, out_gate = signals[index]
            log_decay = -np.exp(a_log)[:, None] * np.logaddexp(0, f + dt_bias)
            args = (unit(q), unit(k), v, log_decay, sigmoid(b), sigmoid(w))
            if frac is None:
                read, state = update(state, *args)
                state = state.astype(state_dtype, copy=False)
            else:
                read, state = fixed_update(state, *args, frac, clips)
            norm = read / np.sqrt(np.mean(read * read, axis=-1, keepdims=True) + 1e-5)
            outputs.append(norm * gain * sigmoid(out_gate))
        final.append(state.astype(np.float32) / ((1 << frac) if frac is not None else 1))
        start += length
    return np.stack(outputs), np.stack(final), clips


def upstream(inputs, signals, weights, lengths, reference):
    """Call the published FLA CPU reference with independently prepared inputs."""
    import torch
    from torch.nn import functional as F

    taps, a_log, dt_bias, gain = map(torch.from_numpy, weights)
    kernels = taps.reshape(4, 3 * WIDTH).T.contiguous().unsqueeze(1)
    outputs, final = [], []
    start = 0
    for length in lengths:
        end = start + length
        seq = torch.from_numpy(inputs[start:end]).reshape(length, 3 * WIDTH).T.unsqueeze(0)
        qkv = F.conv1d(F.pad(seq, (3, 0)), kernels, groups=3 * WIDTH)
        q, k, v = F.silu(qkv.transpose(1, 2).reshape(1, length, 3, *SHAPE)).unbind(2)
        f, b, w, out_gate = torch.from_numpy(signals[start:end]).unbind(1)
        log_decay = -torch.exp(a_log)[:, None] * F.softplus(f + dt_bias)
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
        read, state = reference(q, k, v, log_decay[None], b.sigmoid()[None], w.sigmoid()[None],
                                output_final_state=True)
        out = F.rms_norm(read, (HEAD_DIM,), gain, 1e-5) * out_gate.sigmoid()
        outputs.append(out.squeeze(0).numpy())
        final.append(state.squeeze(0).numpy())
        start = end
    return np.concatenate(outputs), np.stack(final)


def fixture(case):
    """Synthetic post-projection vectors, with one coherent low-erase stress arm."""
    rng = np.random.default_rng(73)

    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    count = sum(POSITIONS)
    qkv = normal(count, 3, *SHAPE) * 0.65
    signals = normal(count, 4, *SHAPE) * 0.75
    taps = normal(4, 3, *SHAPE) * 0.12
    taps[-1] += 0.85
    a_log = np.log(rng.uniform(1, 4, HEADS).astype(np.float32))
    dt = normal(*SHAPE) * 0.35 - 4.0
    if case == "retentive":
        dt -= 4.0
        qkv[:, 1] = 0.92 * qkv[0, 1] + 0.08 * qkv[:, 1]
        qkv[:, 2] = 0.9 * qkv[0, 2] + 0.1 * qkv[:, 2]
        signals[:, 1] -= 5.0
    gain = 1 + normal(HEAD_DIM) * 0.10
    return qkv, signals, (taps, a_log, dt, gain)


def errors(actual, expected):
    delta = actual.astype(np.float64) - expected
    return {"max_abs": float(np.max(np.abs(delta))),
            "relative_rms": float(np.linalg.norm(delta.ravel()) / np.linalg.norm(expected.ravel()))}


def precision(reference):
    results = {}
    for case in ("varied", "retentive"):
        inputs, signals, weights = fixture(case)
        expected, expected_state = upstream(inputs, signals, weights, POSITIONS, reference)
        arms = {"fp32": {}, "fp16_ring": {"ring_dtype": np.float16},
                "fp16_cache": {"state_dtype": np.float16, "ring_dtype": np.float16},
                **{f"fixed_q{frac}": {"frac": frac, "ring_dtype": np.float16} for frac in (9, 12, 13, 14)}}
        for name, options in arms.items():
            out, state, clips = decode(inputs, signals, weights, POSITIONS, **options)
            offset = POSITIONS[0]
            fresh, fresh_state, _ = decode(inputs[offset:], signals[offset:], weights, POSITIONS[1:], **options)
            if not (np.array_equal(out[offset:], fresh) and np.array_equal(state[-1], fresh_state[-1])):
                raise AssertionError(f"Reset leaked retained state in {case}/{name}")
            results.setdefault(case, {})[name] = {
                "output": errors(out, expected), "final_state": errors(state, expected_state),
                "last32_first_document_output": errors(out[offset - 32:offset], expected[offset - 32:offset]),
                "reset_exact": True, "saturation": dict(clips),
                "reference_state_peak": float(np.max(np.abs(expected_state))),
            }
        fp32 = results[case]["fp32"]
        if (fp32["output"]["relative_rms"] > 5e-6 or fp32["output"]["max_abs"] > 1e-4
                or fp32["final_state"]["max_abs"] > 2e-5):
            raise AssertionError(f"FP32 recurrence disagrees with the upstream oracle in {case}: {fp32}")
    return results


def cost():
    entries = HEADS * HEAD_DIM * HEAD_DIM
    cpu_mhz, rsp_mhz, count_mhz = 93.75, 62.5, 46.875
    fp_muls = 4 * entries
    fp_adds = 3 * entries - 2 * WIDTH
    cpu_core_ms = (5 * fp_muls + 3 * fp_adds) / cpu_mhz / 1000
    coeff_bytes = (3 * WIDTH * 4 + WIDTH + HEADS + HEAD_DIM) * 4
    ring_read, ring_write = 3 * 3 * WIDTH, 3 * WIDTH
    # Four taps per Q/K/V convolution, Q/K and output reductions, gate/decay
    # application and buffer conversions. LUT service is a sensitivity inclusive
    # of index, lookup and interpolation, not an implemented kernel.
    common_fp_cycles = 5 * (12 + 10) * WIDTH + 3 * (9 + 5) * WIDTH
    lut_queries = 7 * WIDTH
    common_min, common_max = [(common_fp_cycles + lut_queries * cycles) / cpu_mhz / 1000
                              for cycles in (16, 48)]
    read_rate, write_rate = 38.70, 22.04

    def cpu_io_ms(read, write):
        return (read / read_rate + write / write_rate) / 1000

    cpu_state_ms = cpu_io_ms(entries * 4, entries * 4)
    cpu_prep_io = cpu_io_ms(coeff_bytes + ring_read * 4, ring_write * 4)
    # Sensitivity for a value strip resident in cache. Charge the four core
    # scratch loads/stores plus addressing, issue and bypass overhead per cell.
    cpu_local = [entries * cycles / cpu_mhz / 1000 for cycles in (6, 14)]
    cpu = [cpu_core_ms + cpu_state_ms + cpu_prep_io + shared + local
           for shared, local in zip((common_min, common_max), cpu_local)]

    stripe = HEAD_DIM * 8 * 2  # One 64-key × eight-value stripe, S16.
    stripes = entries // (HEAD_DIM * 8)
    vector_in, vector_out = 5 * WIDTH * 2, WIDTH * 4  # Q, K, bK, decay, wV and Q-scaled output.
    def rsp_direct_us(size):
        return (126.8 + 0.1127 * size) / count_mhz

    one_kib_state = 2 * stripes * rsp_direct_us(stripe) / 1000
    vectors = HEADS * (rsp_direct_us(vector_in // HEADS) + rsp_direct_us(vector_out // HEADS)) / 1000
    api_state = stripes * stripe * (1 / 36.3 + 1 / 38.5) / 1000
    rsp_math_floor = entries // 8 * 5 / rsp_mhz / 1000
    rsp_core_lo, rsp_core_hi = [(entries // 8) * cycles / rsp_mhz / 1000 for cycles in (12, 24)]
    rsp_prep_io = cpu_io_ms(coeff_bytes + ring_read * 2, ring_write * 2)
    rsp = [common_min + rsp_prep_io + rsp_core_lo + one_kib_state + vectors,
           common_max + rsp_prep_io + rsp_core_hi + api_state + vectors]
    blocks = sum(mixer == "GDN2" for _, mixer in VISITS["H1"])
    return {
        "label": "SIM-UNVALIDATED service sensitivities, excluding projections and contention",
        "blocks": blocks, "state_entries_per_block": entries, "cpu_fp32_state_bytes_per_block": 4 * entries,
        "rsp_fixed_state_bytes_per_block": 2 * entries,
        "cpu_fp32_matrix_rw_bytes_all_blocks": 2 * 4 * entries * blocks,
        "rsp_fixed_matrix_rw_bytes_all_blocks": 2 * 2 * entries * blocks,
        "cpu_fp32_matrix_arithmetic_ms": cpu_core_ms,
        "cpu_fp32_matrix_read_write_proxy_ms": cpu_state_ms,
        "cpu_fp32_matrix_local_issue_sensitivity_ms": cpu_local,
        "cpu_common_compute_lut_ms": [common_min, common_max],
        "cpu_fp32_prep_read_write_proxy_ms": cpu_prep_io,
        "rsp_dmem_stripe_bytes": stripe, "rsp_dmem_stripes": stripes,
        "rsp_fixed_vector_dma_bytes": vector_in + vector_out,
        "rsp_fixed_matrix_dma_proxy_ms": [one_kib_state, api_state],
        "rsp_fixed_vector_dma_proxy_ms": vectors,
        "rsp_fixed_vector_issue_floor_ms": rsp_math_floor,
        "rsp_fixed_matrix_compute_sensitivity_ms": [rsp_core_lo, rsp_core_hi],
        "rsp_fixed_cpu_prep_read_write_proxy_ms": rsp_prep_io,
        "cpu_fp32_one_complete_mixer_ms": cpu, "cpu_fp32_all_nine_serial_ms": [m * blocks for m in cpu],
        "rsp_fixed_one_complete_mixer_ms": rsp, "rsp_fixed_all_nine_serial_ms": [m * blocks for m in rsp],
    }


if __name__ == "__main__":
    import argparse
    import json
    import sys
    import torch

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference-stdin", action="store_true", required=True,
                     help="read the reviewed FLA GDN2 naive CPU reference source from stdin")
    cli.parse_args()
    scope = {}
    exec(compile(sys.stdin.read(), f"fla-{FLA_SOURCE}/naive.py", "exec"), scope)
    torch.set_num_threads(1)
    with torch.inference_mode():
        report = precision(scope["naive_recurrent_gdn2"])
    print(json.dumps({"fla_revision": FLA_SOURCE, "document_lengths": POSITIONS,
                      "precision": report, "cost": cost()}, indent=2, allow_nan=False))
