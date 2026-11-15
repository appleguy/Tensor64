#!/bin/bash
# Mac Pro: one review cooldown on a RunPod Secure 4090 pod via t64pod (kind "experiment"), so GPU2's live run never pauses.
# usage: pod_cooldown.sh <ckpt: local path or wrx80:/path> <label> <C updates>     prints "<results dir> <source ckpt>"
# env: POD_EXECUTE=1 launches (spends; owner-approved ~$1 per review), else pin + no-spend quote only (exit 3).
#      WATCH_CMD  starts the independent watcher for $JOB (t64pod/README "Independent WRX80 watcher"); run just before launch.
# Source: canonical repo at the run's code commit (POD_INPUTS/source_sha, 6748f8c8 for both runs) plus its uncommitted trainer
# files (POD_INPUTS/overlay), mix, tokenizer and architecture (D512: pod-inputs, D640: pod-inputs-d640); checkpoints stay on
# the pod's container disk (/root), only final.pt returns. t64pod deletes the pod and volume and keeps receipts on NVM.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LABEL=$2 C=$3
IN=${POD_INPUTS:-/Volumes/NVM/Tensor64-Private/working/b-913l8-review/pod-inputs}  # per run: mix/ overlay/ tokenizer.json architecture.json source_sha trainer
S=/Volumes/NVM/AI_Agent_Runtime/state/runpod
T=/Volumes/NVM/Tensor64-Private/working/t64pod/bin/mac-m2-ultra/t64pod
TP=$(cd "$HERE/../../../cloud_probe/t64pod" && pwd)
CK=$IN/ckpt/$LABEL.pt
case $1 in
  *:*) [ -f "$CK" ] || { scp -q "$1" "$CK.part" && mv "$CK.part" "$CK"; } ;;
  *) CK=$1 ;;
esac
mkdir -p "$IN/review" && cp "$HERE/cooldown.sh" "$IN/review/cooldown.sh"
MIXD=mix WEIGHTS=fineweb=0.17,tinystories=0.53,instruct=0.30
[ "${BRANCH:-}" != anneal ] || { MIXD=mix-anneal; WEIGHTS=$(cat "$IN/anneal_weights"); }  # instruction-anneal branch inputs
JOB=${POD_JOB:-b913l8-cd-$(echo "$LABEL${BRANCH:+-$BRANCH}" | tr 'A-Z' 'a-z')-$(date -u +%m%d%H%M)}
python3 - "$IN" "$CK" "$C" "$JOB" "$(cat "$IN/source_sha")" "$(cat "$IN/trainer")" "$MIXD" "$WEIGHTS" > "$S/$JOB-input.json" <<'PYEOF'
import json, sys
from pathlib import Path
inp, ck, C, job, src, trainer, mixd, weights = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), *sys.argv[4:9]
A = lambda p, d, r: {'path': str(p), 'destination': d, 'sha256': 'filled by pin', 'role': r}
assets = [A(inp / 'tokenizer.json', 'tokenizer/tokenizer.json', 'tokenizer'), A(inp / 'architecture.json', 'data/architecture.json', 'metadata'),
          A(ck, 'data/ckpt/source.pt', 'metadata'), A(inp / 'review/cooldown.sh', 'data/review/cooldown.sh', 'metadata')]
for f in sorted((inp / mixd).iterdir()):
    assets.append(A(f, 'data/' + f.name, 'train' if f.name.startswith('train_') else 'validation' if f.name.startswith('val_') else 'metadata'))
for f in sorted((inp / 'overlay').rglob('*.py')):
    assets.append(A(f, 'data/overlay/' + str(f.relative_to(inp / 'overlay')), 'metadata'))
W = '/workspace/t64'
print(json.dumps({
    'name': job, 'kind': 'experiment', 'label': 'REVIEW-COOLDOWN', 'training_positions': 0,
    'train_seconds': max(1200, int(C * 131072 / 30000) + 900), 'setup_seconds': 1500, 'transfer_seconds': 1200, 'teardown_seconds': 300,
    'disk_gb': 80, 'volume_gb': 40, 'disk_usd_per_gb_month': '0.10', 'volume_usd_per_gb_month': '0.07',
    'egress_allowance_usd': '0.50', 'fees_allowance_usd': '1.00',
    'cost_terms_evidence': 'runpod.io/pricing Secure Cloud per-second, verified in t64pod quote; terms as for g2b-quote',
    'cost_terms_verified': True, 'max_job_usd': '4', 'repo': '/Volumes/NVM/AI_Coding_Projects/Tensor64',
    'source_sha': src, 'image': 'runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404',
    'gpu_preferences': ['NVIDIA GeForce RTX 4090'],
    'command': ['bash', f'{W}/data/review/cooldown.sh', f'{W}/data/ckpt/source.pt', '/root/cooldown', str(C), '.', f'{W}/data',
                f'{W}/tokenizer/tokenizer.json', f'{W}/data/architecture.json', 'cuda', f'{W}/results', trainer, weights],
    'assets': assets}, indent=1))
PYEOF
"$T" pin --arm "$S/$JOB-input.json" --output "$S/$JOB-pinned.json" >&2
( cd "$TP" && "$T" quote --arm "$S/$JOB-pinned.json" --measurements measurements.json --verify-inputs ) >&2
[ -n "${POD_EXECUTE:-}" ] || { echo "quoted $JOB only; POD_EXECUTE=1 (with WATCH_CMD) launches it" >&2; exit 3; }
[ -z "${WATCH_CMD:-}" ] || bash -c "$WATCH_CMD" >&2
( cd "$TP" && "$T" run --arm "$S/$JOB-pinned.json" --measurements measurements.json --job "$JOB" --execute ) >&2
R=/Volumes/NVM/Tensor64-Private/working/t64pod/$JOB/results
[ -f "$R/final.pt" ] || { echo "no final.pt in $R" >&2; exit 1; }
echo "$R $CK"
