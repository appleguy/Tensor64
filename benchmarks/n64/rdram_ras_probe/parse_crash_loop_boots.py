import re,sys,json,statistics as st
log=open(sys.argv[1]).read().splitlines()
boots=[];cur=None
for l in log:
    if "T64RAS,START" in l: cur={"steps":[],"crash":[],"iso":None,"meta":None}; boots.append(cur); continue
    if cur is None: continue
    m=re.search(r"T64RAS,(BASE|STEP_\w+|COMBO_\w+),chip=(\d+),fields=([^,]+),ras=(\w+),rb=(\w+),full=(\d),mm=(\d+),mm_cached=(\d+),dwell_mm=(\d+),pi_bad=(\d+).*?pass=(\d)(?:,t_hit=(\d+),t_miss=(\d+),t_fill_miss=(\d+),t_fill_seq=(\d+),t_sp64k=(\d+))?",l)
    if m:
        g=m.groups(); cur["steps"].append(dict(tag=g[0],fields=g[2],ras=g[3],rb=g[4],full=int(g[5]),mm=int(g[6]),dwell=int(g[8]),pi_bad=int(g[9]),ok=int(g[10]),
            t=[int(x) if x else None for x in g[11:16]]))
    if "T64RAS,ISO" in l: cur["iso"]=l.split("T64RAS,ISO,")[1]
    if "T64RAS,META" in l: cur["meta"]=re.search(r"ri_refresh=(\w+)",l).group(1)
    if "CRASH:" in l: cur["crash"].append(l.split("CRASH: ")[1][:90])
print("boots",len(boots))
print("iso distinct",set(b["iso"] for b in boots))
print("ri_refresh",{k:sum(1 for b in boots if b["meta"]==k) for k in set(b["meta"] for b in boots)})
base=[b["steps"][0]["t"] for b in boots if b["steps"] and b["steps"][0]["tag"]=="BASE"]
names=["t_hit","t_miss","t_fill_miss","t_fill_seq","t_sp64k"]
bm=[st.median(x[i] for x in base) for i in range(5)]
print("BASE medians",dict(zip(names,bm)), "n",len(base))
rows={}
for b in boots:
    for s in b["steps"][1:]:
        if s["tag"].startswith("COMBO"): continue
        rows.setdefault((s["tag"],s["fields"]),[]).append(s)
allok=True; dev=[]
for k,v in rows.items():
    ok=sum(x["ok"] and x["mm"]==0 for x in v); allok&=ok==len(v)
    miss=st.median(x["t"][1] for x in v); dev.append((miss/bm[1]-1)*100)
    print(k, f"pass {ok}/{len(v)} miss_med {miss} ({(miss/bm[1]-1)*100:+.3f}%)")
print("all single steps pass",allok,"miss dev range %+.3f..%+.3f %%"%(min(dev),max(dev)))
combos=[s for b in boots for s in b["steps"] if s["tag"].startswith("COMBO")]
print("COMBO lines logged",len(combos),[ (c["tag"],c["fields"],c["mm"],c["dwell"],c["pi_bad"]) for c in combos][:5])
print("crashes",sum(len(b["crash"]) for b in boots), set(c[:60] for b in boots for c in b["crash"]))
