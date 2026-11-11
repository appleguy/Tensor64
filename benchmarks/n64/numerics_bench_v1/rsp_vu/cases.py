"""RSP VU timing body generator; host-only, not a physical timing result.

Bodies are straight-line words for eventual embedding in a stopwatch harness.
Keep fixtures/setup and halt outside the timed body. Same-length NOP bodies
provide instruction-count controls, not a model of VU pipeline effects.
"""
from dataclasses import dataclass

FUNCTIONS = {'vmulf': 0x00, 'vmulu': 0x01, 'vmudl': 0x04,
             'vmudm': 0x05, 'vmudn': 0x06, 'vmudh': 0x07,
             'vmacf': 0x08, 'vmacu': 0x09, 'vmadl': 0x0c,
             'vmadm': 0x0d, 'vmadn': 0x0e, 'vmadh': 0x0f,
             'vsar': 0x1d, 'vrcp': 0x30, 'vrsq': 0x34}


def vector(op, vd, vs, vt, element=0):
    if op not in FUNCTIONS or not all(0 <= x < 32 for x in (vd, vs, vt)) or not 0 <= element < 16:
        raise ValueError('invalid vector instruction')
    return 0x4a000000 | element << 21 | vt << 16 | vs << 11 | vd << 6 | FUNCTIONS[op]


@dataclass(frozen=True)
class Case:
    name: str
    body: tuple[int, ...]
    control: tuple[int, ...]


def cases(repeats=128):
    if not 1 <= repeats <= 512:
        raise ValueError('body must fit IMEM with room for harness')
    result = []
    for op in FUNCTIONS:
        # VSAR has defined ACC slice selectors 8..10, not normal vector operands.
        elements = (8, 9, 10) if op == 'vsar' else (0,)
        for element in elements:
            for chain in ((False,) if op in ('vsar', 'vrcp', 'vrsq') else (False, True)):
                # VSAR reads ACC and divider operations use scalar-lane fields;
                # neither is a normal vector-register dependency chain.
                special = op in ('vsar', 'vrcp', 'vrsq')
                body = tuple(vector(op, 4 if chain else 4 + (i % 8),
                                    0 if special else 4 if chain else 1, 2, element)
                             for i in range(repeats))
                name = f'{op}_e{element}_{"dependent" if chain else "stream"}'
                result.append(Case(name, body, (0,) * len(body)))
    return result
