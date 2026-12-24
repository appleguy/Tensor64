#!/bin/bash
# Claude Sonnet 5.6 (tensor64-training-infra). Next-model launch, unattended. Usage on wrx80:
#     /srv/wNVM/t64/longrun-qk-20261223/launch3/launch.sh RUNDIR      (RUNDIR holds next.json; see README.md)
# Submits itself to Slurm, builds the arm, trains every stage in next.json. Saves every 2048 updates to Optane and
# resumes from the last save (code frozen into RUNDIR/code, one job per RUNDIR), so a reboot (Slurm requeue) or a second launch of the same RUNDIR just continues.
set -eo pipefail
export PATH=/usr/bin:/bin
R=/srv/wNVM/t64/longrun-qk-20261223
D=$(/usr/bin/realpath "${1:?usage: launch.sh RUNDIR}")
if [ -z "${SLURM_JOB_ID:-}" ]; then
  [ -f "$D/next.json" ] || { echo "no $D/next.json" >&2; exit 2; }
  exec sbatch --job-name="nm-$(basename "$D")" --gres=gpu:4090:1 --cpus-per-task=16 --mem="${MEM:-96G}" --time=UNLIMITED --requeue \
    --open-mode=append --comment=t64-mlflow:Tensor64-N1-continuation --output="$D/slurm.out" --error="$D/slurm.err" \
    ${SBATCH_EXTRA:-} "$R/launch3/launch.sh" "$D"
fi
exec 8>"$D/.run.lock"; /usr/bin/flock -n 8 || { echo "RUNDIR already running: $D" >&2; exit 3; }
guard() { /usr/bin/python3 -I -B -c 'import json, os, re, sys
# argv: <SLURM_JOB_GPUS> <SLURM_STEP_GPUS> <slots json> <proc table dir> <dev dir>. Prints "<uuid> <lock>" for the ONE slot the scheduler assigned; any doubt -> exit 97.
# SLURM_JOB_GPUS is the GRES index = position of the File= line in gres.conf (measured: job 150 on File=/dev/nvidia1 reports 0), NOT the device minor; so slot list order == gres.conf order.
# Independent proof of the mapping: under ConstrainDevices the job can open exactly its own /dev/nvidiaN; that device must be the chosen slot'"'"'s minor and no other slot'"'"'s.
vals = {v for v in sys.argv[1:3] if v}   # job and step assignments may not conflict; the more specific one cannot silently lose
g, slots, root = (vals.pop() if len(vals) == 1 else ""), json.loads(sys.argv[3]), sys.argv[4]; dev = sys.argv[5]   # root is an argument, never read from the job environment
def die(m): sys.stderr.write("n1s slot guard: " + m + "\n"); sys.exit(97)
if not re.fullmatch(r"[0-9]+", g): die(f"missing or ambiguous scheduler GPU assignment {g!r}")
minor = {}
for d in sorted(os.listdir(root)):   # the driver'"'"'s own minor<->UUID table; independent of listing, nvidia-smi index and launch order
    t = open(os.path.join(root, d, "information")).read()
    m, u = re.search(r"Device Minor:\s*(\d+)", t), re.search(r"GPU UUID:\s*(GPU-\S+)", t)
    if not (m and u): die(f"unreadable {d}")
    if int(m.group(1)) in minor or u.group(1) in minor.values(): die("duplicate minor or UUID in the driver table")
    minor[int(m.group(1))] = u.group(1)
for s in slots:   # configured identity must match the hardware for EVERY slot, not only the chosen one
    if minor.get(s["minor"]) != s["uuid"]: die(f"slot minor {s['"'"'minor'"'"']} is {minor.get(s['"'"'minor'"'"'])}, config says {s['"'"'uuid'"'"']}")
if int(g) >= len(slots): die(f"scheduler GPU index {g} is outside the {len(slots)} configured slots")
hit = slots[int(g)]
openable = []
for s in slots:
    try: os.close(os.open(os.path.join(dev, f"nvidia{s['"'"'minor'"'"']}"), os.O_RDWR | os.O_CLOEXEC)); openable.append(s["minor"])
    except OSError: pass
if openable != [hit["minor"]]: die(f"device cgroup exposes minors {openable}, scheduler index {g} means minor {hit['"'"'minor'"'"']}")
print(hit["uuid"], hit["lock"])
' "${SLURM_JOB_GPUS:-}" "${SLURM_STEP_GPUS:-}" '[{"minor": 1, "uuid": "GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9", "lock": "/srv/wNVM/t64/4090-1-training.lock"}, {"minor": 0, "uuid": "GPU-2032d9d2-0a99-8395-db50-f6351549c1e2", "lock": "/srv/wNVM/t64/4090-0-training.lock"}]' /proc/driver/nvidia/gpus /dev; }
SLOT=$(guard)
PIN=${SLOT%% *}; LOCK=${SLOT#* }
[ "$(/usr/bin/nvidia-smi --id="$PIN" --query-gpu=uuid --format=csv,noheader)" = "$PIN" ] || { echo "n1s: device identity check failed for $PIN" >&2; exit 97; }
export CUDA_VISIBLE_DEVICES="$PIN" KERAS_BACKEND=torch PYTHONPATH=$R/pkg-launch:/srv/wNVM/t64/n1-stack/mcore-site-0.21.0 PYTHONDONTWRITEBYTECODE=1 KERAS_HOME=/srv/wNVM/t64/n1-stack/run/cache/keras MPLCONFIGDIR=/srv/wNVM/t64/n1-stack/run/cache/mpl TRITON_CACHE_DIR=/srv/wNVM/t64/n1-stack/run/cache/triton TORCHINDUCTOR_CACHE_DIR=/srv/wNVM/t64/n1-stack/run/cache/inductor TORCH_EXTENSIONS_DIR=/srv/wNVM/t64/n1-stack/run/cache/torchext XDG_CACHE_HOME=/srv/wNVM/t64/n1-stack/run/cache/xdg CUDA_CACHE_PATH=/srv/wNVM/t64/n1-stack/run/cache/nv TMPDIR=/srv/wNVM/t64/n1-stack/run/cache/tmp
unset PYTHONPATH
mkdir -p /srv/wNVM/t64/n1-stack/run/cache/keras /srv/wNVM/t64/n1-stack/run/cache/mpl /srv/wNVM/t64/n1-stack/run/cache/triton /srv/wNVM/t64/n1-stack/run/cache/inductor /srv/wNVM/t64/n1-stack/run/cache/torchext /srv/wNVM/t64/n1-stack/run/cache/xdg /srv/wNVM/t64/n1-stack/run/cache/nv /srv/wNVM/t64/n1-stack/run/cache/tmp
exec 9>>"$LOCK"; /usr/bin/flock -w 900 9
[ "$(guard)" = "$SLOT" ] || { echo "n1s: slot revalidation after lock failed" >&2; exit 97; }
/usr/bin/mountpoint -q /srv/qwen-optane || { echo "/srv/qwen-optane is not mounted" >&2; exit 98; }
C=$D/code
if [ ! -d $C ]; then
  [ ! -e "$D/code.new" ] || mv "$D/code.new" "$D/code.stale.$SLURM_JOB_ID"; mkdir "$D/code.new"
  cp -a $R/pkg-launch3 "$D/code.new/pkg-launch"; cp -a $R/work $R/conv "$D/code.new/"; cp -a $R/launch3 "$D/code.new/launch2"
  cp /srv/wNVM/t64/mlflow/mlflow_hook.py /srv/wNVM/t64/mlflow/lineage.py "$D/code.new/pkg-launch/training/"   # one source of the MLflow hook, frozen per run
  mv "$D/code.new" $C
fi
# one recovery folder per RUNDIR; Lightning's temp copy of a save goes there too, not to wNVM
RECOVERY_ROOT=/srv/qwen-optane/t64-ckpt/$(printf %s "$D" | sha256sum | cut -c1-10); export RECOVERY_ROOT
export TMPDIR=$RECOVERY_ROOT/tmp; mkdir -p $TMPDIR; find "$TMPDIR" -maxdepth 1 -type f -name 'tmp*' -delete
export PYTHONPATH=$C/pkg-launch:/srv/wNVM/t64/n1-stack/mcore-site-0.21.0 T64_MLFLOW_EXPERIMENT="Tensor64 N1 continuation" PREFETCH=1
PY=/srv/wNVM/t64/n1-stack/venv-train/bin/python
# pinned data set named by next.json ("data"), default the four-domain set
DATA=/srv/wNVM/t64/compass/$($PY -I -c 'import json,sys
n=json.load(open(sys.argv[1])).get("data","mcore-c512-v1")
sys.exit("unknown data set") if n not in ("mcore-c512-v1","mcore-c512-v2-chat","mcore-c512-v2-chatfacts") else print(n)' "$D/next.json")
unset TORCH_COMPILE_DISABLE TENSOR64_ROLE TENSOR64_COMPARISON TENSOR64_CONTROL_RUN_ID   # nothing inherited from the submitting shell
# control-reuse declaration, optional keys of next.json: role (control|treatment|diagnostic), comparison, control_run_id
eval "$($PY -I -c 'import json,shlex,sys
n=json.load(open(sys.argv[1]))
for k in ("role","comparison","control_run_id"):
    if n.get(k): print(f"export TENSOR64_{k.upper()}={shlex.quote(str(n[k]))}")' "$D/next.json")"
# disk, checked before the arm is built (a child copies its parent checkpoint there). Bytes. One save = table rows x row floats x 12
# (weights, m, v) + 2 GB for the rest (more for PKM > 256). Rows as in model.py BANKS.
# Optane holds previous + pending + temp. wNVM keeps one checkpoint and one export (rows x floats x 4 + 1 GB) a stage, plus one checkpoint of overwrite margin.
read -r need_o need_w <<<"$($PY -I -c 'import json,sys
a=json.load(open(sys.argv[1])); n=json.load(open(sys.argv[2])); e=dict(a["env"])
for k,v in n["env"].items(): e.pop(k,None) if v is None else e.update({k:str(v)})
rows=(1<<22)+3*(1<<int(e.get("T64_ENGRAM_O3_BITS",20)))+4*(1<<int(e.get("T64_ENGRAM_O4_BITS",18)))
w=int(e.get("T64_ENGRAM_WIDTH",32))+(32 if e.get("T64_ENGRAM_SITE2")=="own" else 0)
k=max(1,(int(e.get("T64_PKM",0))+255)//256)
s=rows*w*12+2*10**9*k; x=rows*w*4+10**9*k
print(3*s+10*10**9, (s+x)*len(n["looks"])+s+20*10**9)' /srv/wNVM/t64/mainrun-20261220/arm/resolved.json "$D/next.json")"
have() { echo $(( $(df --output=avail -B1 "$1" | tail -n1 | tr -d " ") + $(du -s -B1 "$2" 2>/dev/null | cut -f1 || echo 0) )); }
[ "$(have /srv/qwen-optane $RECOVERY_ROOT)" -ge "$need_o" ] || { echo "need $need_o bytes on /srv/qwen-optane" >&2; exit 98; }
mkdir -p "$D/run"
[ "$(have /srv/wNVM "$D/run")" -ge "$need_w" ] || { echo "need $need_w bytes on /srv/wNVM" >&2; exit 98; }
[ -d "$D/arm" ] || $PY -B $C/launch2/make_arm.py "$D"
(cd "$D" && sha256sum --status -c next.sha256) || { echo "next.json changed since the arm was built; use a new RUNDIR" >&2; exit 4; }
# a prebuilt or edited arm must still read the pinned data, with no splice or distillation overlay
$PY -I -c 'import json,sys; a=json.load(open(sys.argv[1])); d=a["data"]
n=json.load(open(sys.argv[3])); f=n.get("finish")
want=json.load(open(f+"/splice.json")) if f else None
sys.exit(0 if d.get("path")==sys.argv[2] and d.get("splice")==want and "distillation" not in a else "arm data is not the pinned set and finish overlay")' "$D/arm/resolved.json" "$DATA" "$D/next.json"
cd $C/pkg-launch
rm -f "$D/run/FAILED" "$D/run/all.done" "$D/run/test.passed"
# a receipt only skips a stage if it, its checkpoint and its export verify against this arm. Never call fit on a bad one: it would clean the survivors.
receipt_ok() { $PY -B -c 'import sys; from pathlib import Path
from training.identity import check_arm, check_data
from training.recovery import validate_terminal_receipt
a = check_arm(Path(sys.argv[1])); f = check_data(Path(sys.argv[2]), a["resolved"])
sys.exit(validate_terminal_receipt(Path(sys.argv[3]), step=int(sys.argv[4]), run_id=a["run_id"], resolved_sha=a["resolved_sha"], data_digest=f.get("data_digest", f["manifest_sha"])) is None)' "$D/arm" "$DATA" "$1" "$2"; }
looks=$($PY -I -c 'import json,sys; r=json.load(open(sys.argv[1])); b=(r.get("lineage") or {}).get("parent_step"); print("P" if b else "F", *r["looks"])' "$D/arm/resolved.json")
prev=0
read -r kind looks <<<"$looks"
for L in $looks; do
  d=$D/run/train$L
  # a child's first look is its parent checkpoint; a finished stage has a verified receipt
  if [ $kind = P ] && [ $prev = 0 ]; then prev=$L; continue; fi
  # prune.py removed this finished stage's checkpoint; nothing to verify or resume from
  if [ -f $d/pruned.txt ] && [ -f $d/receipt.json ]; then prev=$L; continue; fi
  if [ -e $d/receipt.json ] || [ -L $d/receipt.json ]; then
    receipt_ok $d $L && { [ ! -f $d/files.sha256 ] || (cd $d && sha256sum --status -c files.sha256); } && { prev=$L; continue; }
    echo "INVALID-RECEIPT $L $(date): $d left as is; inspect before rerunning" | tee "$D/run/FAILED" >&2; exit 5
  fi
  mkdir -p $d; RES=""
  if [ $prev != 0 ]; then
    [ -f $d/steps.jsonl ] || { cp $D/run/train$prev/steps.jsonl $d/steps.tmp && mv $d/steps.tmp $d/steps.jsonl; }
    RES="--resume $D/run/train$prev/checkpoints/step-$(printf %08d $prev).ckpt"
  fi
  for try in 1 2 3; do
  $PY -B -m training.fit --world 1 --arm-dir $D/arm --output $d $RES --l1 $C/work/trainer_core/l1 --data "$DATA" --stop-after $L && break
  echo "STAGE-FAILED $L try $try $(date)"
  if [ $try = 3 ]; then echo "train$L $(date)" > "$D/run/FAILED"; exit 1; fi
  sleep 300
  done
  # checkpoint and trace bytes, checked before this stage is skipped or resumed from
  (cd $d && sha256sum checkpoints/step-$(printf %08d $L).ckpt steps.jsonl > files.tmp && mv files.tmp files.sha256)
  prev=$L
done
echo done > $D/run/all.done
