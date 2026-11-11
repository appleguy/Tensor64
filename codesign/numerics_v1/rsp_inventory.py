"""Lexically inventory RSP assembly source, not dynamic assembled execution."""
from collections import defaultdict
from pathlib import Path
import re

RUNTIME = Path('benchmarks/n64/g3_champ16k_runtime_v1')
# Explicit mnemonics prevent comments, macros and labels from becoming ops.
VECTOR = set('vmadh vmudl vmudm vmudn vmudh vmadm vmadn vmulf vmacf vand vor vxor vadd vaddc vsub vsubc vlt vmrg vsar'.split())
VECTOR_MEMORY = set('lqv lpv sqv'.split())
SCALAR = set('li move addiu lw sw sll jal bnez beqz mtc2 addu srl ctc2 bne andi jr lhu sra mfc0 b sltiu addi ori subu'.split())
INSTRUCTION = re.compile(r'^\s+([a-z][a-z0-9]*)\b')
BLOCK = re.compile(r'/\*.*?\*/', re.S)


def scan(root):
    result = []
    for path in sorted((root / RUNTIME).glob('*.S')):
        text = BLOCK.sub(lambda m: ''.join('\n' if c == '\n' else ' ' for c in m.group()), path.read_text())
        groups = defaultdict(list)
        for line_no, line in enumerate(text.splitlines(), 1):
            code = line.split('#', 1)[0]
            match = INSTRUCTION.match(code)
            if match and match.group(1) in VECTOR | VECTOR_MEMORY | SCALAR:
                groups[match.group(1)].append(line_no)
        for op, lines in sorted(groups.items()):
            classification = ('vector arithmetic' if op in VECTOR else
                              'vector memory' if op in VECTOR_MEMORY else 'scalar / transfer / pseudo')
            result.append({'file': str(path.relative_to(root)), 'opcode': op, 'class': classification,
                           'source_occurrences': len(lines), 'lines': lines,
                           'unit': 'RSP VU' if op in VECTOR else 'UNKNOWN',
                           'format': 'UNKNOWN', 'operand_location': 'UNKNOWN',
                           'count_per_token': None, 'cost': 'UNPRICED'})
    return result
