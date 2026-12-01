"""Make the report's matrix a single landscape PDF, with no third-party packages."""
from pathlib import Path
import re
import textwrap
import unicodedata

ROOT = Path(__file__).resolve().parent
text = (ROOT / 'minimal-matrix.md').read_text()
rows = [[cell.strip() for cell in line.strip('|').split('|')]
        for line in text.splitlines() if line.startswith('|')]
rows = [row for row in rows if not all(re.fullmatch(r'[-: ]+', c) for c in row)]
assert len(rows) == 9 and all(len(r) == 5 for r in rows)

def ascii_text(value):
    for old, new in {'→': '->', '∥': '||', '×': 'x', '≥': '>=',
                     '—': '-', '–': '-', '’': "'"}.items():
        value = value.replace(old, new)
    return unicodedata.normalize('NFKD', value).encode('ascii', 'replace').decode()

def escape(value):
    return ascii_text(value).replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

width, height, margin = 842, 595, 28
cols = [84, 166, 180, 230, 126]
assert sum(cols) == width - 2 * margin
font = 7.6
while True:
    wrapped = [[textwrap.wrap(ascii_text(c), max(8, int((w-10)/(font*.65)))) or ['']
                for c, w in zip(row, cols)] for row in rows]
    leading = font * 1.22
    row_heights = [max(map(len, row)) * leading + 10 for row in wrapped]
    if sum(row_heights) <= 425:
        break
    font -= .1
    assert font >= 6.4, 'Matrix no longer fits legibly on one page'

ops = []
def label(x, y, size, value, bold=False):
    ops.append(f'BT /F{2 if bold else 1} {size:.2f} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm ({escape(value)}) Tj ET')

label(margin, 565, 16, 'SCO-155: Minimal overlap experiment matrix', True)
label(margin, 548, 8.5, 'JUDGMENT / PHYS PROPOSAL - conditional on kernel correctness and separate Lead console admission.')
label(margin, 535, 8.5, 'No hardware run authorized here. Read report.md for ownership, address, timing and statistical contracts.')
label(margin, 522, 8, 'P = PI DMA; D = SP DMA train; C = resident compute; R_A/R_S = production shared/matched-serial commands.')
y = 509
for i, (row, rh) in enumerate(zip(wrapped, row_heights)):
    ops.append(f'{"0.90 0.94 0.97" if i == 0 else "1 1 1"} rg {margin} {y-rh:.2f} {sum(cols)} {rh:.2f} re f')
    ops.append('0.2 0.25 0.3 RG 0.35 w 0 0 0 rg')
    x = margin
    for cell, cw in zip(row, cols):
        ops.append(f'{x:.2f} {y-rh:.2f} {cw} {rh:.2f} re S')
        for j, line in enumerate(cell):
            label(x + 5, y - font - 4 - j * leading, font, line, i == 0)
        x += cw
    y -= rh
assert y >= 84
label(margin, 66, 8, 'r = 8 pilot outer blocks, then fixed confirmation normally >=20, sized from paired variance and multiplicity.')
label(margin, 53, 8, 'Balance launch order and buffer-role layout over four blocks. Inner DMA iterations are not independent samples.')
label(margin, 40, 8, 'N matches descriptors/submit/wait without PI/SP data DMA or MACs. No independent review. Research/advice only.')
stream = ('\n'.join(ops)+'\n').encode('ascii')
objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
           b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
           f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>'.encode(),
           b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
           b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>',
           f'<< /Length {len(stream)} >>\nstream\n'.encode()+stream+b'endstream']
result = bytearray(b'%PDF-1.4\n')
offsets = [0]
for i, obj in enumerate(objects, 1):
    offsets.append(len(result))
    result += f'{i} 0 obj\n'.encode() + obj + b'\nendobj\n'
xref = len(result)
result += f'xref\n0 {len(objects)+1}\n0000000000 65535 f \n'.encode()
for pos in offsets[1:]:
    result += f'{pos:010d} 00000 n \n'.encode()
result += f'trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'.encode()
(ROOT / 'minimal-matrix.pdf').write_bytes(result)
print(f'Created one-page PDF: {len(result)} bytes; font {font:.1f} pt; table bottom y={y:.1f}')
