"""Pinned production DEV BPB stop rule; never substitutes a partial DEV."""
import math

POSITIONS = (500_000_000, 1_500_000_000)
TOKENIZER = '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c'
DEV = 'd4110072779f5d012dc03a423f6931706f8a508fcd1f1ea36a079590f98a113c'
DEV_BYTES = 'cf677590ead29279e35b74da86aebf9d14890ee757ff458ff60e2ec7e646cbcc'


def validate_rule(rule):
    if (not isinstance(rule, dict) or rule.get('schema') != 't64-g2b-dev-trajectory-v1'
            or rule.get('mode') != 'fallback-relative' or rule.get('positions') != list(POSITIONS)
            or rule.get('max_1500m_over_500m') != 0.97 or rule.get('tokenizer_sha256') != TOKENIZER
            or rule.get('dev_manifest_sha256') != DEV or rule.get('dev_utf8_sha256') != DEV_BYTES
            or rule.get('reference_runs') != [] or rule.get('reference_values') is not None):
        raise ValueError('G2-B trajectory rule differs from frozen fallback')
    return rule


def validate_state(state, tokens):
    if not isinstance(state, dict) or set(state) != {str(p) for p in POSITIONS if tokens >= p}:
        raise ValueError('G2-B trajectory checkpoint state does not match positions')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in state.values()):
        raise ValueError('G2-B trajectory checkpoint has invalid BPB')
    if len(state) == 2 and state[str(POSITIONS[1])] > 0.97 * state[str(POSITIONS[0])]:
        raise ValueError('G2-B trajectory checkpoint violates frozen bound')


def observe(state, position, bpb):
    if position not in POSITIONS or type(bpb) not in (int, float) or not math.isfinite(bpb) or bpb <= 0:
        raise ValueError('G2-B trajectory BPB must be finite and positive')
    previous = state.get(str(POSITIONS[0]))
    if position == POSITIONS[1] and (previous is None or bpb > 0.97 * previous):
        raise ValueError('G2-B DEV BPB trajectory did not improve by at least 3%')
    state[str(position)] = bpb
