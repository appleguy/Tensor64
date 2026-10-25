#!/usr/bin/env python3
"""CPU-only Tensor64 measured G2 fixed-NLL quality predictor. No private assets."""
import csv, json, math, hashlib, os, pathlib, tempfile
import numpy as np
ROOT=pathlib.Path("/Volumes/NVM/AI_Coding_Projects/Tensor64")
OUT=pathlib.Path(__file__).resolve().parent
# Measured scores exactly as printed in cited repo notes; no interpolation.
# Format: id, exact 4-decimal NLL, steps, groups, layers, loops,
# FFN, large Engram v2, LR2e3, seed, source file and named section.
R=[
("G2W1_X0_s1996",3.2981,4960,1,3,4,1024,0,0,1996,"2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val"),
("G2W1_X0_s1997",3.2925,4960,1,3,4,1024,0,0,1997,"2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val"),
("G2W1_C3p_3x2x2",3.2086,4960,3,2,2,1024,0,0,1996,"2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val"),
("G2W1_COMBOnoC4",3.1752,4960,3,2,2,1024,1,0,1996,"2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val"),
("G2W1_COMBO_C4",3.1596,4960,3,2,2,1344,1,0,1996,"2026-10-20_g2_val_fixed_rescore_receipt_v1.md §Fixed G2 val"),
("G2W2_X0_s1996",3.1783,21360,1,3,4,1024,0,0,1996,"ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE VERDICT"),
("G2W2_X0_s1997",3.1739,21360,1,3,4,1024,0,0,1997,"ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE VERDICT"),
("G2W2_COMBOnoC4_s1996",3.0155,21360,3,2,2,1024,1,0,1996,"ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE VERDICT"),
("G2W2_COMBO_C4_s1996",2.9914,21360,3,2,2,1344,1,0,1996,"ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE VERDICT"),
("G2W2_COMBO_C4_s1997",2.9940,21360,3,2,2,1344,1,0,1997,"ULTRA_DECISION_LEDGER.md §G2 2.8B WAVE COMBO SEED SPREAD"),
("L18d_A2_s1996",3.1511,4960,3,2,2,1344,1,1,1996,"2026-10-20_training_perf_program_v1.md §L18d"),
("L18d_A7_s1997",3.1489,4960,3,2,2,1344,1,1,1997,"ULTRA_DECISION_LEDGER.md §L18d SEED 1997 VERDICT"),
("CDB1_G4_s1996",3.1254,4960,4,2,2,1344,1,1,1996,"ULTRA_DECISION_LEDGER.md §CDB1 VERDICT"),
("CDB2_G3L3_s1996",3.1532,4960,3,2,3,1344,1,1,1996,"ULTRA_DECISION_LEDGER.md §CDB2 VERDICT"),
("CDB3_G5_s1996",3.0990,4960,5,2,2,1344,1,1,1996,"ULTRA_DECISION_LEDGER.md §CDB3 VERDICT"),
("CDB3_G5_s1997",3.1051,4960,5,2,2,1344,1,1,1997,"2026-10-21_capacity_evidence_report_chatgpt_v1.md §I; ledger CDB3 seed1997"),
]
HOLD=["G2W1_C3p_3x2x2","G2W2_COMBOnoC4_s1996","CDB1_G4_s1996","CDB2_G3L3_s1996","G2W2_X0_s1997"]
N0=4960*131072
def core(d,g,p,f,v=8192): return v*d + g*p*(2*d*8*64+2*d*2*64+3*d*f)
DATA=[]
for id,y,steps,g,p,l,f,en,lr,seed,src in R:
    source="docs/research_notes/"+src
    assert (ROOT/source.split(" §")[0].split(";")[0]).exists(),source
    DATA.append(dict(id=id,loss_nats=y,tokens_seen=steps*131072,vocab=8192,
       width=512,groups=g,layers=p,loops=l,effective_steps=g*p*l,ffn=f,
       architecture="dense",engram_v2_rows="12x" if en else "1.5x",
       optimizer_lr=.002 if lr else .001,seed=seed,
       dense_matrix_embed_params=core(512,g,p,f),
       source=source,evidence="MEASURED-HOST-GPU G2 fixed general NLL seed1996 n1024"))
assert len(DATA)==16 and len(set(HOLD))==5
TRAIN=[r for r in DATA if r["id"] not in HOLD]
TEST=[next(r for r in DATA if r["id"]==id) for id in HOLD]
assert len(TRAIN)==11
AUDIT=[
("A2_3B_dense",2.8857,2999975936,"2026-10-22_a2_3b_fixedset_verdict_v1.md §fixed-set","upcycle and distinct schedule"),
("A2_3B_MoE",2.8607,2999975936,"2026-10-22_a2_3b_fixedset_verdict_v1.md §fixed-set","one seed, upcycled sparse arm"),
("CDB3_10B",2.8097,10000007168,"2026-10-23_cdb3_10b_fixedset_review_v1.md §Registered fixed set","different data mix and cooling"),
("MoE_200M_legacy",3.4756,200015872,"2026-10-20_moe_l7b_paired_200m_receipt_v1.md §Results","different W5E score instrument"),
("MoE_200M_static",3.4727,200015872,"2026-10-20_moe_l7b_paired_200m_receipt_v1.md §Results","different W5E score instrument")]
AUDIT=[dict(id=id,loss_nats=y,tokens_seen=t,source="docs/research_notes/"+src,reason=why,fit_excluded=True) for id,y,t,src,why in AUDIT]
for r in AUDIT: assert (ROOT/r["source"].split(" §")[0]).exists()
# Model coefficients identifiable only for measured 8K/512 dense family.
FEATS=["log(core_matrix_embed_P)","log(tokens_seen)","Engram_v2_12x","lr2e3"]
def f(r):return np.array([math.log(r["dense_matrix_embed_params"]/20529000),
  math.log(r["tokens_seen"]/N0),int(r["engram_v2_rows"]=="12x"),int(r["optimizer_lr"]==.002)])
X=np.stack([f(x) for x in TRAIN]);mu=X.mean(0);sd=X.std(0);sd[sd<1e-12]=1.
Y=np.array([r["loss_nats"] for r in TRAIN])
def solve(indices):
    z=(X[indices]-mu)/sd; a=np.column_stack((np.ones(len(indices)),z))
    return np.linalg.solve(a.T@a+np.diag([0,.02,.02,.02,.02]),a.T@Y[indices])
def predict(r,b):return float(np.r_[1.,(f(r)-mu)/sd]@b)
b=solve(np.arange(len(TRAIN)))
loo=[abs(predict(TRAIN[i],solve(np.array([j for j in range(len(TRAIN)) if i!=j])))-TRAIN[i]["loss_nats"]) for i in range(len(TRAIN))]
rad=float(max(.06,sorted(loo)[math.ceil(.9*len(loo))-1]))
scored=[]
for r in TEST:
    p=predict(r,b)
    scored.append(dict(id=r["id"],observed_nll=r["loss_nats"],predicted_nll=p,error_nll=p-r["loss_nats"],
      abs_error_nll=abs(p-r["loss_nats"]),inside_train_only_band=abs(p-r["loss_nats"])<=rad,
      recurrence_outside_fit=r["loops"]==3))
mae=float(np.mean([r["abs_error_nll"] for r in scored]))
rmse=float(np.sqrt(np.mean([r["abs_error_nll"]**2 for r in scored])))
maxe=float(max(r["abs_error_nll"] for r in scored))
# Candidate geometry single-axis changes except MoE family contrast.
C=[
("X0_G1_P3_L4_F1024_V8",512,1,3,4,1024,8192,"dense",2799697920),
("D2_F1344_V8",512,2,2,2,1344,8192,"dense",2799697920),
("D3_SMALLENGRAM_F1024_V8",512,3,2,2,1024,8192,"dense",2799697920),
("D3_F1024_V8",512,3,2,2,1024,8192,"dense",2799697920),
("D3_F1344_V8",512,3,2,2,1344,8192,"dense",2799697920),
("D4_F1344_V8",512,4,2,2,1344,8192,"dense",2799697920),
("D5_F1344_V8",512,5,2,2,1344,8192,"dense",2799697920),
("D3_L3_F1344_V8",512,3,2,3,1344,8192,"dense",2799697920),
("D5_F1472_V8",512,5,2,2,1472,8192,"dense",2799697920),
("D5_F1344_V12",512,5,2,2,1344,12288,"dense",2799697920),
("D5_F1344_V16",512,5,2,2,1344,16384,"dense",2799697920),
("D5_W576_F1344_V8",576,5,2,2,1344,8192,"dense",2799697920),
("A2_MOE10_F640_V8",512,5,2,2,704,8192,"MoE_top1_10x640",2999975936),
("D5_F1344_V8_T10B",512,5,2,2,1344,8192,"dense",10000007168)]
PRED=[]
for id,w,g,p,l,ffn,v,arch,t in C:
    supported=(w==512 and v==8192 and arch=="dense" and (l==2 or id=="X0_G1_P3_L4_F1024_V8") and ffn in (1024,1344) and g in (1,2,3,4,5) and t<=2799697920)
    r=dict(dense_matrix_embed_params=core(w,g,p,ffn,v),tokens_seen=t,engram_v2_rows="1.5x" if id in ("X0_G1_P3_L4_F1024_V8","D3_SMALLENGRAM_F1024_V8") else "12x",optimizer_lr=.001 if id=="X0_G1_P3_L4_F1024_V8" else .002)
    value=predict(r,b) if supported else None
    extra=(.10 if g==2 else .04 if g in (4,5) else .06 if id=="D3_SMALLENGRAM_F1024_V8" else .02 if id=="X0_G1_P3_L4_F1024_V8" else 0)
    reasons=[]
    if w!=512:reasons.append("width_not_measured")
    if v!=8192:reasons.append("vocabulary_not_measured")
    if ffn not in (1024,1344):reasons.append("FFN_out_of_fit")
    if l!=2 and id!="X0_G1_P3_L4_F1024_V8":reasons.append("recurrence_not_identifiable")
    if g==2:reasons.append("new_two_group_geometry_interpolated")
    if id=="D3_SMALLENGRAM_F1024_V8":reasons.append("crossed_token_and_engram_axes")
    if id=="X0_G1_P3_L4_F1024_V8":reasons.append("existing_X0_geometry_2p8B_but_lr_not_matched")
    if arch!="dense":reasons.append("MoE_not_identifiable")
    if t>2799697920:reasons.append("tokens_beyond_fit")
    PRED.append(dict(id=id,width=w,groups=g,layers_per_group=p,loops=l,effective_depth=g*p*l,ffn=ffn,
       vocab=v,architecture=arch,tokens_seen=t,core_matrix_embed_params_ANALYTIC=core(w,g,p,ffn,v),
       prediction_nll=value,interval_nll=[max(0,value-rad-extra),value+rad+extra] if supported else None,
       uncertainty="empirical_train_only_LOO_band_plus_hypothesis_group_margin" if supported else "UNIDENTIFIABLE",
       extrapolations=reasons,priority=("first" if id in ("D5_F1344_V8","D4_F1344_V8") else
         "followup" if id in ("D3_F1344_V8","D3_F1024_V8") else "not_yet")))
csvpath=ROOT/"docs/research_notes/2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv"
with csvpath.open() as h:
    reader=csv.DictReader(h); assert "ms_token" in reader.fieldnames and "unique_params" in reader.fieldnames
    assert next(reader)["status"]=="EXTRAPOLATED"
doc=dict(date="2026-10-25",schema="T64-SOL13-quality-frozen-v1",classification="CPU-ONLY ANALYTIC",
 source_csv=dict(path=str(csvpath.relative_to(ROOT)),sha256=hashlib.sha256(csvpath.read_bytes()).hexdigest(),usage="CANDIDATE GEOMETRY ONLY; NEVER QUALITY TRAINING LABELS"),
 instrument="MEASURED-HOST-GPU G2-val seed1996 1024 seq/family general NLL nats/token",
 data=DATA,excluded_measured_runs=AUDIT,
 fit=dict(features=FEATS,coefficients=b.tolist(),mean=mu.tolist(),sd=sd.tolist(),ridge_alpha=.02,
  seed_width_vocab_identifiability="Only width512 vocab8192: coefficients for vocabulary, width and MoE UNIDENTIFIABLE",
  parameter_denominator="ANALYTIC matrices-plus-tied embedding only; Engram lookup capacity separate",
  train_rows=[r["id"] for r in TRAIN],holdout_rows=HOLD),
 heldout=dict(scored_BEFORE_candidates=scored,mae_nll=mae,rmse_nll=rmse,max_abs_error=maxe,
  train_LOO_interval_halfwidth=rad,coverage=sum(r["inside_train_only_band"] for r in scored)/len(scored),
  interval_warning="Train-only empirical sensitivity, NOT guaranteed statistical coverage"),
 candidate_predictions=PRED,known_limits="10B mix changed; width/vocab/MoE no fit. 90M at 4B-10B and 200M at 8B-20B HYPOTHESIS grids, never observed saturation.")
def write(name,contents):
    p=OUT/name;fd,tmp=tempfile.mkstemp(dir=OUT,prefix=name+".tmp.")
    try:
        with os.fdopen(fd,"wb") as z:z.write(contents);z.flush();os.fsync(z.fileno())
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
frozen_name="2026-10-25_student_quality_predictor_frozen_v1.json"
binary=(json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
write(frozen_name,binary)
digest=hashlib.sha256(binary).hexdigest()
write("SHA256SUMS",(digest+"  "+frozen_name+"\n").encode())
def md_table(headers,rows):
    return "| "+" | ".join(headers)+" |\n|"+"|".join(["---"]*len(headers))+"|\n"+"".join("| "+" | ".join(map(str,row))+" |\n" for row in rows)
run_md="# MEASURED-HOST-GPU G2 fixed-set runs: exact recorded labels\n\n"
run_md+=md_table(["Run","Tokens","Vocab","Core P ANALYTIC","NLL","Partition","Repo source"],[
    (r["id"],r["tokens_seen"],r["vocab"],r["dense_matrix_embed_params"],str(r["loss_nats"]),
      "HOLDOUT" if r["id"] in HOLD else "FIT",r["source"]) for r in DATA])
run_md+="\n## MEASURED-HOST-GPU excluded from fit for protocol changes\n\n"
run_md+=md_table(["Run","Tokens","NLL","Reason","Source"],[
     (r["id"],r["tokens_seen"],str(r["loss_nats"]),r["reason"],r["source"]) for r in AUDIT])
write("measured_runs.md",run_md.encode())
hold_md="# Holdout: evaluated before any candidate predictions\n\n"
hold_md+=md_table(["Run","Actual","Predicted","Error pred-actual","Abs error","In train-LOO band?","Extrapolation"],[
   (r["id"],f'{r["observed_nll"]:.4f}',f'{r["predicted_nll"]:.6f}',f'{r["error_nll"]:+.6f}',f'{r["abs_error_nll"]:.6f}',
     r["inside_train_only_band"],"3-loop outside fit" if r["recurrence_outside_fit"] else "none") for r in scored])
hold_md+=f"\nANALYTIC MAE={mae:.6f}, RMSE={rmse:.6f}, max abs={maxe:.6f} nats/token. Train-only LOO interval halfwidth={rad:.6f}; heldout coverage={sum(r['inside_train_only_band'] for r in scored)}/5. Shared data/seed and correlated runs make this a limited test, not a statistical guarantee.\n"
write("heldout_validation.md",hold_md.encode())
note="# Tensor64 SOL13 student quality predictor: lane M\n\n"
note+=f"**Freeze** SHA-256 {digest} for {frozen_name}; deterministic CPU script student_quality_predictor_v1.py. No repo or frozen-file edit, GPU, cloud, WRX, console or private asset access.\n\n"
note+=f"## Heldout first\n11 fitted MEASURED-HOST-GPU G2 fixed-set rows; 5 named holdout scores; trained ridge alpha 0.02 fixed before holdout. Target general NLL nats per token, same fixed G2 val seed1996 n1024/family. Predictors are log dense matrix+embedding P (ANALYTIC per experiments/t64_quality/t64cs_hybrid.py §footprint_report), log student exposures, Engram v2 12x indicator, and LR2e-3 indicator. Heldout **MAE {mae:.6f}; RMSE {rmse:.6f}; max {maxe:.6f}; train-LOO band {rad:.6f}; coverage {sum(r['inside_train_only_band'] for r in scored)}/5**. Full actual/predicted/error table heldout_validation.md; all runs/tokens/vocab/results/sources measured_runs.md.\n\n"
note+="**Code-level accounting correction:** experiments/t64_quality/t64cs_hybrid.py lines 407-411 construct EngramV2 when engram_v2 is specified even though use_engram=false; forward at 593-594 or 656-657 executes it. The model fits its table-size indicator separately; 805M table entries are not ordinary dense compute parameters. Width512 and vocabulary8192 are constant in every fitted run, so their effects, and MoE effect, are UNIDENTIFIABLE. The 3-loop row appears only in holdout. The two-group geometry is interpolated and receives an explicit HYPOTHESIS extra uncertainty margin. LR protocol changed between cohorts. This regression is associative, not causal.\n\n"
note+="## Frozen predictions (model supported where numerical; unsupported deliberately null)\n\n"
note+=md_table(["ID","GxPxL / width / FFN / V / family","Tokens","Prediction and interval","Extrapolation"],[
 (c["id"],f'{c["groups"]}x{c["layers_per_group"]}x{c["loops"]} / {c["width"]} / {c["ffn"]} / {c["vocab"]} / {c["architecture"]}',
  c["tokens_seen"],f'{c["prediction_nll"]:.6f} [{c["interval_nll"][0]:.6f},{c["interval_nll"][1]:.6f}]' if c["prediction_nll"] is not None else "UNIDENTIFIABLE (null)",
  ", ".join(c["extrapolations"]) or "within observed model feature ranges") for c in PRED])
note+="\nNumerical intervals = ANALYTIC train-only LOO bands + HYPOTHESIS shape-transfer margin (0.02, 0.04, 0.06, or 0.10 nats as indicated by the generator), NOT 95% coverage. No interval manufactured for unmeasured width/vocab/MoE/FFN/long-token effects. Even supported 4-group and 5-group 2.8B are cross-axis group x token generalization rather than literal matched observations. No latency inference or SIM-SUM edits. The source capacity CSV only defines candidate geometry, not quality training labels. HYPOTHESIS exposure grids (90M: 4B-10B; 200M: 8B-20B) from docs/research_notes/2026-10-25_token_budget_full_report_chatgpt_v1.md §2/§10 are not fitted saturation points; both extend far beyond 2,799,697,920 fitted maximum.\n\n"
note+="## Decision / most valuable missing data\nPre-register first (when owner lifts the pause) a matched paired-seed 8K width512 F1344 dense **4x2x2 vs 5x2x2** comparison at 2.8B student exposures, same optimizer, data mix and G2 fixed evaluation; evaluate shared-byte-span BPB and MC600, plus Tick feasibility independently. Next F1024 vs F1344 at 3x2x2 with identical token budget. Do not rank 12K/16K, width576, F1472, 3-loop or MoE from null predictions. Avoid the KD stage2 and Nemotron smoke until explicitly unpaused.\n\n"
note+="Missing high-information measurements: (1) matched-tokenizer BPB 8/12/16K; (2) width512 vs576 controlled; (3) same-depth F1024/1344/1472 and 2-vs-3 loops; (4) MoE-vs-dense matched initialization, training and paired seeds; (5) multi-budget 650M/2.8B/10B run with identical curriculum, QAT/cooling and sources; (6) Engram-v2 trained-on vs muted lookup with same checkpoints. The 3B MoE one-seed gain 2.8607 vs 2.8857 is an upcycle result, not a transferable sparse coefficient; 10B CDB3 2.8097 changed the source mix (2026-10-22_a2_3b_fixedset_verdict_v1.md §fixed-set; 2026-10-23_cdb3_10b_fixedset_review_v1.md §Registered fixed set; 2026-10-21_cdb3_long_run_spec_v1.md §Recipe).\n\n"
note+="## RESULT\nBuilt: executable deterministic script; 16 exact G2 measured rows plus 5 excluded measured rows, 5-row heldout table, JSON freeze with 14 candidate geometries, note and SHA256SUMS. Evidence paths in measured_runs.md and frozen JSON. UNKNOWN vocabulary/width/MoE response, 10B same-mix slope, true width-specific head behavior, independent 3-loop gain. Recommendation: only narrow paired dense depth trial first; t64-codesign may commit frozen JSON unchanged.\nSTATUS: DONE\n"
write("predictor_note.md",note.encode())
print(json.dumps(dict(sha=digest,fit=len(TRAIN),holdout=len(TEST),MAE=mae,RMSE=rmse,max_error=maxe,band=rad,covered=sum(r["inside_train_only_band"] for r in scored),predictions=[(r["id"],r["prediction_nll"],r["interval_nll"]) for r in PRED]),indent=2))
