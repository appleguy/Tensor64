"""CPU-only target-EOS prevalence audit on pinned original SCO-165 training replay.

Training-role metadata only. No raw text/token arrays leave the source,
no GPU calls, and no assertion that EOS rarity is the unique generation cause.
"""
from __future__ import annotations
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np

X_SHA="ce4d5c81b6aa329936eb5940c9717186bb44621ee449fd502ce117c3b1ff7dc0"
Y_SHA="27272cfac658637a055632d521292a15ba12acaaafe3d5d55a964c68feb9e5a6"
EOS=0;PAD=1;J4_MICROBATCHES=381*16;J4_POSITIONS=381*16*32*256
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for part in iter(lambda:f.read(32*1024*1024),b""):h.update(part)
 return h.hexdigest()

def inspect(x,y,j4_updates=381):
 if x.shape!=y.shape or len(y.shape)!=3 or y.shape[1:]!=(32,256):
  raise ValueError("replay X/Y shapes do not match original student 32x256 microbatch")
 if y.shape[0]<j4_updates*16 or y.dtype!=np.uint16 or x.dtype!=np.uint16:
  raise ValueError("target shape/dtype insufficient for J4 replay")
 ys=0;y_pad=0;xs=0;per_update=[]
 for batch in range(0,len(y),16):
  sub=y[batch:batch+16]
  ys+=int(np.count_nonzero(sub==EOS))
  y_pad+=int(np.count_nonzero(sub==PAD))
  xs+=int(np.count_nonzero(x[batch:batch+16]==EOS))
 for update in range(j4_updates):
  sub=y[update*16:(update+1)*16]
  per_update.append(int(np.count_nonzero(sub==EOS)))
 return {
   "full_replay_microbatches":len(y),"full_replay_targets":int(y.size),
   "full_replay_eos0_targets":ys,"full_replay_eos0_fraction":ys/y.size,
   "full_replay_pad1_targets":y_pad,"full_replay_x_eos0":xs,
   "candidate_J4_microbatches":j4_updates*16,"candidate_J4_positions":j4_updates*16*32*256,
   "candidate_J4_eos0_targets":sum(per_update),
   "candidate_J4_eos0_fraction":sum(per_update)/J4_POSITIONS,
   "candidate_J4_updates_with_zero_eos":sum(n==0 for n in per_update),
   "candidate_J4_min_eos_per_update":min(per_update),
   "candidate_J4_median_eos_per_update":statistics.median(per_update),
   "candidate_J4_max_eos_per_update":max(per_update),
 }

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--replay-root",type=Path,required=True)
 p.add_argument("--output",type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise FileExistsError("target count receipt already exists")
 x=a.replay_root/"x.npy";y=a.replay_root/"y.npy"
 if sha(x)!=X_SHA or sha(y)!=Y_SHA:raise ValueError("source replay hashes changed")
 xx=np.load(x,mmap_mode="r");yy=np.load(y,mmap_mode="r")
 result=inspect(xx,yy)
 result.update({
   "schema":"tensor64-original-16K-EOS0-train-replay-prevalence-v1",
   "x_source_sha256":X_SHA,"y_source_sha256":Y_SHA,
   "role":"original SCO-165 train-role, not selection/C1",
   "student_eos_id":EOS,"student_pad_id":PAD,
   "no_raw_token_rows_or_text_written":True,
   "no_gpu_or_model_runtime_used":True,
   "not_an_explanation_of_all_generation_failure":True,
   "not_a_clean_data_certification":True,
   "do_not_mix_8K_checkpoint_or_source_stats":True,
 })
 with a.output.open("x",encoding="utf8") as f:json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
 if json.loads(a.output.read_text(encoding="utf8"))!=result:raise IOError("readback failure")
 print("ORIGINAL_16K_EOS_TRAIN_TARGET_COUNT",json.dumps({
   "all_targets":result["full_replay_targets"],
   "eos0_targets":result["full_replay_eos0_targets"],
   "eos_fraction":result["full_replay_eos0_fraction"],
   "j4_targets":result["candidate_J4_eos0_targets"],
   "j4_zero_eos_updates":result["candidate_J4_updates_with_zero_eos"],
   "receipt_sha256":sha(a.output)},sort_keys=True),flush=True)
if __name__=="__main__":main()
