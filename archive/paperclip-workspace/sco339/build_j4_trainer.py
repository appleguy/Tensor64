"""Produce a separately pinned J4 trainer; fail closed if its source differs."""
import ast
import hashlib
from pathlib import Path

src = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/train_t64cs.py')
out = Path(__file__).with_name('UNCLEAN_j4_train_v1.py')
data = src.read_bytes()
if hashlib.sha256(data).hexdigest() != '6d9cddf4916b232f9c39451f74da3764e7cf55809b2b0b6b2f55b85f69e2b97d':
    raise ValueError('source trainer hash mismatch')
text = data.decode('utf-8')
def replace(old, new):
    global text
    if text.count(old) != 1:
        raise ValueError('expected exactly one source anchor: ' + old[:60])
    text = text.replace(old, new, 1)

replace('REPO_ROOT = Path(__file__).resolve().parents[2]',
        "REPO_ROOT = Path(r'E:\\Tensor64\\sco165\\source_v2')")
replace('        vp = self.root / "val.npz"\n        vz = np.load(vp) if vp.exists() else {}\n',
        '        # J4: never open replay validation; selection scoring is separate.\n        vz = {}\n')
replace('        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)',
        '''        if kd_step_stats is not None:
            # Abort before optimizer update if no effective teacher targets, or loss is nonfinite.
            vals = kd_step_stats.detach()
            if step_kd_lambda <= 0 or not bool(torch.isfinite(vals).all()) or vals[2].item() <= 0 or vals[1].item() <= 0:
                raise RuntimeError(f"UNCLEAN J4: missing or invalid teacher contribution at update {step + 1}")
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)''')
replace('            rec.update(validate(model, sampler, device, args.val_seqs, 16))',
        '            # J4: no replay validation, including at final step.')
replace('        opt.step()\n        if prof is not None:',
        '''        if not bool(torch.isfinite(gnorm.detach())) or int(nf_dev.item()) > 0:
            raise FloatingPointError(f"UNCLEAN J4: nonfinite loss or gradient at update {step + 1}")
        opt.step()
        if prof is not None:''')
ast.parse(text)
with out.open('x', encoding='utf-8', newline='\n') as f:
    f.write(text)
print(hashlib.sha256(out.read_bytes()).hexdigest(), out)
