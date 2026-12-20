import sys,json,re
log=sys.argv[1]; tok=sys.argv[2] if len(sys.argv)>2 else "0"
d=json.load(open("/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/opus-peer-20261218/sched-k32x3keep0-r51.5-measured-m32.json"))["nodes"]
st={};en={};rd={}
for l in open(log):
    if l.startswith("N"+tok+","):
        for f in l.strip().split(",")[1:]:
            i,s,e,r=map(int,f.split(":")); st[i]=s;en[i]=e;rd[i]=r
import collections
busy=collections.Counter(); first={}; 
for i,x in enumerate(d):
    if i in st: busy[x["kind"]]+=en[i]-st[i]
print("busy_us by kind",dict(busy)); print("planned_dur by kind",{k:sum(x["dur_us"] for x in d if x["kind"]==k) for k in busy})
# slip: actual start - planned start
sl=[(st[i]-x["planned_us"],i,x["kind"]) for i,x in enumerate(d) if i in st]
for q in (0,100,300,500,800,1000,1183):
    print(q,d[q]["kind"],"planned",d[q]["planned_us"],"actual",st[q],en[q])
# load actual vs planned duration
ld=[(en[i]-st[i],x["dur_us"]) for i,x in enumerate(d) if x["kind"]=="load" and i in st]
print("load mean actual/planned",sum(a for a,_ in ld)/len(ld),sum(b for _,b in ld)/len(ld))
pr=[(en[i]-st[i],x["dur_us"]) for i,x in enumerate(d) if x["kind"]=="pair" and i in st]; print("pair mean",sum(a for a,_ in pr)/len(pr),sum(b for _,b in pr)/len(pr))
rs=[(en[i]-st[i],x["dur_us"]) for i,x in enumerate(d) if x["kind"]=="rsp" and i in st]; print("rsp mean",sum(a for a,_ in rs)/len(rs),sum(b for _,b in rs)/len(rs))
