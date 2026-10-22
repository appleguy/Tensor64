"""Pass-0 main-thread check points (ms from TOKEN_BEG) from hold traces, tokens 1-3: RSP_WAIT_END (rule rsp_callbacks) and
RSP_WAIT_END + STAGE_BEG (rule stage_boundaries); hold L1 (last PI_COMPLETE before the job) and hold job ms. MEASURED-PHYS."""
import csv, json, statistics as st, sys
TPM = 46875.0
SRC = {
 "g3l2": [f"/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures/{c}/trace/p5_sd8_hold_steady.csv" for c in
          ("20261022T065418Z_g3l2_s1_retry", "20261022T070013Z_g3l2_s2_strict", "20261022T070520Z_g3l2_s3_strict")],
 "g4l2": [f"/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6_sol10/captures/{c}/trace/p5_sd8_hold_steady.csv" for c in
          ("20261022T071027Z_g4l2_s1_strict", "20261022T071646Z_g4l2_s2_strict", "20261022T072305Z_g4l2_s3_strict")],
 "g5l2_real": [f"/Volumes/NVM/Tensor64-Private/working/heldout_x5_v6/captures_sol11_g5l2/{c}/trace/p5_sd8_hold_steady.csv" for c in
          ("20261021-131408_s1_real_g5l2", "20261021-132451_s2_real_g5l2")]}
out = {}
for b, paths in SRC.items():
    cb, sb, l1, job, pe = [], [], [], [], []
    for p in paths:
        ev = [(int(r["t_ticks"]), r["type"], r["arg"]) for r in csv.DictReader(open(p))]
        toks = [t for t, ty, _ in ev if ty == "TOKEN_BEG"]
        for i in (1, 2, 3):
            t0, t1 = toks[i], (toks[i + 1] if i + 1 < len(toks) else 1 << 62)
            te = [(t - t0) / TPM for t, ty, a in ev if t0 <= t < t1 and ty == "PASS_END" and a == "0"]
            p0 = te[0]
            jb = [(t - t0) / TPM for t, ty, _ in ev if t0 <= t < t1 and ty == "SD_JOB_BEG"][0]
            je = [(t - t0) / TPM for t, ty, _ in ev if t0 <= t < t1 and ty == "SD_JOB_END"][0]
            cb.append([(t - t0) / TPM for t, ty, _ in ev if t0 <= t < t1 and ty == "RSP_WAIT_END" and (t - t0) / TPM < p0])
            sb.append(sorted(set(cb[-1]) | {(t - t0) / TPM for t, ty, _ in ev if t0 <= t < t1 and ty == "STAGE_BEG" and (t - t0) / TPM < p0}))
            l1.append(max((t - t0) / TPM for t, ty, _ in ev if t0 <= t < t1 and ty == "PI_COMPLETE" and (t - t0) / TPM < jb))
            job.append(je - jb); pe.append(p0)
    for name, lst in (("rsp_callbacks", cb), ("stage_boundaries", sb)):
        n = {len(x) for x in lst}
        assert len(n) == 1, (b, name, n)
    med = lambda L: [round(st.median(col), 3) for col in zip(*L)]
    out[b] = {"rsp_callbacks_ms": med(cb), "stage_boundaries_ms": med(sb),
              "hold_L1_ms": {"median": round(st.median(l1), 3), "min": round(min(l1), 3), "max": round(max(l1), 3)},
              "hold_job_ms": {"median": round(st.median(job), 3), "min": round(min(job), 3), "max": round(max(job), 3)},
              "pass0_end_ms": round(st.median(pe), 3), "n_tokens": len(l1), "sources": paths}
json.dump({"schema": "tensor64.x5v6.sd_check_points.v1", "label": "MEASURED-PHYS", "generator": "codesign/tools/extract_sd_check_points_v1.py", "note": "pass-0 main-thread check points (ms from TOKEN_BEG, index-wise median over tokens 1-3 of each hold capture); hold_L1 = last PI_COMPLETE before the SD job; hold_job = SD_JOB_BEG..END", "tables": out}, open(sys.argv[1], "w"), indent=1)
for b, v in out.items():
    w = [x for x in v["rsp_callbacks_ms"] if 20 < x]
    s = [x for x in v["stage_boundaries_ms"] if 28 < x]
    print(b, "n_cb", len(v["rsp_callbacks_ms"]), "n_sb", len(v["stage_boundaries_ms"]), "cb>20", w, "sb>28", s[:8],
          "L1", v["hold_L1_ms"], "job", v["hold_job_ms"], "p0end", v["pass0_end_ms"])
