#!/usr/bin/env python3
"""ANALYTIC Tick issue estimate for one Q6 32x512 position block."""
from __future__ import annotations

from pathlib import Path
import types
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
# Load only the selected issue-estimator modules. The broader event_sim package
# imports SimPy for unrelated replay code; rsp.py itself does not need it.
for name, path in (
    ('codesign', ROOT / 'codesign'),
    ('codesign.pipeline', ROOT / 'codesign/pipeline'),
    ('codesign.event_sim', ROOT / 'codesign/event_sim'),
):
    package = types.ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package
from codesign.pipeline.parameters import RSPParameters
from codesign.pipeline.rsp import RSPInstruction, decode, simulate_rsp

SOURCE = Path(__file__).with_name('rsp_multipos_q6_reuse.S')
BRANCHES = {'b', 'beq', 'bne', 'beqz', 'bnez', 'bgtz', 'bgez', 'bltz', 'blez',
            'j', 'jal', 'jr', 'jalr'}


def macros(text: str) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        fields = line.strip().split()
        if fields and fields[0] == '.macro':
            current = fields[1]
            result[current] = []
        elif fields and fields[0] == '.endm':
            current = None
        elif current is not None:
            result[current].append(line)
    return result


def scratch_address(position: int) -> list[str]:
    if position == 0:
        return ['beqz s5, .Ldot_primary', 'nop', 'li t6, MP_DOT']
    return ['beqz s5, .Ldot_primary', 'nop', 'addiu t0, s5, -1', 'sll t0, t0, 5',
            'sll t1, s1, 7', 'addu t6, t0, t1', 'addiu t6, MP_ACT',
            'b .Ldot_address_done', 'nop']


def expand(name: str, table: dict[str, list[str]], position: int = 0) -> list[str]:
    result = []
    for raw in table[name]:
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        if line == 'reused_dot_address':
            result.extend(scratch_address(position))
        elif line in table:
            result.extend(expand(line, table, position))
        else:
            result.append(line)
    return result


def instructions(lines: list[str]):
    """Count branch issue slots as scalar NOPs; branch bubbles are added below."""
    cleaned = []
    for line in lines:
        fields = line.split(None, 1)
        op = fields[0].lower() if fields else ''
        cleaned.append('nop' if op in BRANCHES else line)
    return decode('\n'.join(cleaned))


def count_core(m: int, candidate: bool):
    text = SOURCE.read_text()
    table = macros(text)
    body: list[str] = []
    common_start = ['li t0, MP_CONSTS', 'lqv $v24, 0, 0x00, t0', 'lqv $v25, 0, 0x10, t0',
                    'lqv $v26, 0, 0x20, t0', 'lqv $v27, 0, 0x30, t0', 'ctc2 zero, COP2_CTRL_VCO']
    count_taken = 0
    if not candidate:
        for _position in range(m):
            body.extend(common_start)
            for _row in range(4):
                body.extend(['vxor $v31, $v31, $v31', 'li t0, MP_DOT',
                             'sqv $v31, 0, 0x00, t0', 'sqv $v31, 0, 0x10, t0', 'li s4, 0'])
                for _slice in range(4):
                    body.extend(['sll t0, s3, 8', 'sll t1, s4, 6', 'addu t8, t0, t1', 'addiu t8, MP_WEIGHT'])
                    body.extend(expand('load_unpack', table))
                    body.extend(expand('dot_and_accumulate', table))
                    body.extend(['addiu s4, 1', 'slti t0, s4, 4', 'bnez t0, .Lcolumn_slice', 'nop'])
                # Source correction is copied unchanged from the pinned baseline.
                start = text.index('    /* D -= 8*sum(X)')
                end = text.index('    addiu s3, 1', start)
                body.extend(text[start:end].splitlines())
                body.extend(['addiu s3, 1', 'slti t0, s3, 4', 'bnez t0, .Lrow_group', 'nop'])
                count_taken += 3 + 12
            body.extend(['addiu s5, 1', 'bne s5, s1, .Lreuse_position', 'nop'])
            count_taken += 1
        count_taken -= 1  # Final M-position branch is not taken.
    else:
        body.extend(common_start)
        for _row in range(4):
            body.extend(['vxor $v31, $v31, $v31', 'move s5, zero'])
            for position in range(m):
                body.extend(scratch_address(position))
                body.extend(['sqv $v31, 0, 0x00, t6', 'sqv $v31, 0, 0x10, t6',
                             'addiu s5, 1', 'bne s5, s1, .Lreuse_clear', 'nop'])
                count_taken += 1
            count_taken -= 1
            body.append('li s4, 0')
            for _slice in range(4):
                body.extend(['sll t0, s3, 8', 'sll t1, s4, 6', 'addu t8, t0, t1', 'addiu t8, MP_WEIGHT'])
                body.extend(expand('load_unpack', table))
                for position in range(m):
                    body.extend(expand('dot_decoded_for_position', table, position))
                    body.extend(['addiu s5, 1', 'bne s5, s1, .Lreuse_positions', 'nop'])
                    count_taken += 1
                count_taken -= 1
                body.extend(['addiu s4, 1', 'slti t0, s4, 4', 'bnez t0, .Lreuse_slices', 'nop'])
                count_taken += 3
            for position in range(m):
                body.extend(expand('correct_reused_position', table, position))
                body.extend(['addiu s5, 1', 'bne s5, s1, .Lreuse_corrections', 'nop'])
                count_taken += 1
            count_taken -= 1
            body.extend(['addiu s3, 1', 'slti t0, s3, 4', 'bnez t0, .Lreuse_rows', 'nop'])
            count_taken += 3
        # Every executed scratch-address macro has exactly one taken branch.
        count_taken += 24 * m
    cleaned = []
    for line in body:
        fields = line.split(None, 1)
        if not fields:
            continue
        cleaned.append('nop' if fields[0].lower() in BRANCHES else line)
    parsed = decode('\n'.join(cleaned))
    seq = tuple(RSPInstruction(item.instruction, (index * 4) % 4096)
                for index, item in enumerate(parsed))
    reports = {}
    for pairing in ('conservative_v1', 'ares_registers_v1'):
        result = simulate_rsp(seq, RSPParameters(), pairing=pairing)
        reports[pairing] = result.cycles + count_taken
        reports[pairing + '_stalls'] = result.stalls
        reports[pairing + '_uncertain_hazards'] = len(result.hazards)
    return len(seq), count_taken, reports


def main() -> None:
    print('ANALYTIC / UNCLEAN; not a calibration or hardware timing result')
    print('Ticks = (issue-model cycles + source-counted taken-branch bubbles) * 8 K-groups * 0.75 Count/RSP')
    print('Branch op slots are scalar NOPs in the RSP model; exact taken-branch bubbles are added from the unrolled loops.')
    for m in (2, 4):
        baseline = count_core(m, False)
        candidate = count_core(m, True)
        print(f'M={m} baseline_instructions={baseline[0]} candidate_instructions={candidate[0]}')
        for pairing in ('conservative_v1', 'ares_registers_v1'):
            base_cycles = baseline[2][pairing]
            cand_cycles = candidate[2][pairing]
            saved_total = round((base_cycles - cand_cycles) * 8 * 0.75)
            saved_per_position = saved_total / m
            ideal = round(2304 * (1 - 1 / m))
            print(f'  {pairing}: baseline_cycles={base_cycles} candidate_cycles={cand_cycles} '
                  f'saved_count_ticks_total_M_positions={saved_total} '
                  f'saved_count_ticks_per_position={saved_per_position:.1f} '
                  f'ideal_per_position={ideal} fraction={saved_per_position/ideal:.4f} '
                  f'base_stalls={baseline[2][pairing+"_stalls"]} '
                  f'candidate_stalls={candidate[2][pairing+"_stalls"]} '
                  f'uncertain_hazards={baseline[2][pairing+"_uncertain_hazards"]}/'
                  f'{candidate[2][pairing+"_uncertain_hazards"]}')
    print('M=8: 0 Count ticks predicted; candidate dispatches to baseline A because 224 B extra scratch > 64 B layout gap.')


if __name__ == '__main__':
    main()
