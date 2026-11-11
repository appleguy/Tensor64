from pathlib import Path
import subprocess,shutil,time,re,json,statistics,hashlib
root=Path("/Volumes/NVM/Tensor64-Private/working/neural-life-v22-dual-issue-ares-20261022")
root.mkdir(exist_ok=True)
for name,rom in (("original","neural_life_rsp_vec2_v20_probe.z64"),
                 ("dual","neural_life_rsp_v22_dual_probe.z64")):
 src=Path(rom).resolve();out=root/name;out.mkdir(exist_ok=True);shutil.copy2(src,out/src.name)
 with (out/"ares.log").open("w") as f:
  p=subprocess.Popen(["/Applications/ares.app/Contents/MacOS/ares","--system","Nintendo 64","--no-file-prompt","--setting","Audio/Driver=None","--setting","Video/Driver=Metal","--setting","Video/Blocking=false","--setting","Video/ThreadedRenderer=true","--setting","Nintendo64/ExpansionPak=true",src.name],cwd=out,stdout=f,stderr=subprocess.STDOUT)
  time.sleep(8);p.terminate();p.wait(timeout=5)
 s=(out/"ares.log").read_text(errors="replace")
 cases=[tuple(map(int,v)) for v in re.findall(r"LIFE_RSP,CASE,index=(\d+),[^\n]*errors=(\d+),[^\n]*ticks=(\d+)",s)]
 numbers=[t for i,e,t in cases]
 result={"name":name,"sha":hashlib.sha256(src.read_bytes()).hexdigest(),
         "cases":len(cases),"zero_errors":len(cases)==16 and all(e==0 for i,e,t in cases),
         "pass":"LIFE_RSP,PASS" in s,"crashes":s.count("T64BENCH,CRASH"),
         "median_ticks":statistics.median(numbers) if numbers else None,
         "mean_ticks":statistics.mean(numbers) if numbers else None}
 (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
 print(json.dumps(result),flush=True)
