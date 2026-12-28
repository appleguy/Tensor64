"""Physical SP, PI and host component panels, before any model replay.

All differences use the same generation, arm, and immediate neighbor. The
preparation cost of a reusable input is outside the SP consumer. A V6H
stream includes its own preparation and first read. Neither observation
identifies free CPU cycles or otherwise transferable PI service.
"""
import json
from statistics import median
import sys

HZ = 46875000
C = HZ / 1000
PINS = {
    "tinybrain-q4-bands": "13012e627f65026a34f5b04f4a876c8fda8cd7c39b9817d78cbe9f78187d14a9",
    "tinybrain-stage-fast": "bf44790bc24e7dcfba93e5a2585e6191212658c139b1844d31a4ff7aa54c33dd",
    "tinybrain-staging": "89326766856a1aa71bc28cdbc9446562ce87e9b94ad22b7751da31f3ed0bba5b",
    "tinybrain-answer": "d8dc36260a886b4ffc9bb67f6bdbd8c1c775a9e7bd1c2abb1ad755dcbf6fd329",
    "tinybrain-answer-serial": "2ea5e973243361722344f42a2871632698e776966be1b4c981770e2be797724f",
    "tinybrain-answer-overlap": "06b2e5da1cbbb1baef9bc79c907d848095f5600d868ab4d9fb7b234bfa90bd93",
    "tinybrain-answer-q4": "8911be6b52a3b711b0b47b05a40c9d0f77617d63cdbfd2751fda82f1f2865af8",
    "tinybrain-answer-fast": "6708210d8ab80ddced9cc17055e28821b84fb3163c0d7c6d9a4af7e8d5cccd79",
    "v6-qkv-wide": "fc8dbc83507c6a97a3875821054df4d30e9ca6a965d169aeb8bfc68427c38dfc",
    "v6-qkv-reduce": "cc5443a0a35460041632b7bda06920551b94af3470c7f4bdd4648347448bf62a",
    "haidass-vocab-sum": "a707b0efe92cbf5b75d52cd0e6c82eeeb0810a375c6ebf9fca3ddbb571de1b9b",
    "haidass-h6-window": "e44e770c3485307a7dff841f3494352fcb80ede387797c81715d4bd7415f04b1",
    "v6-qkv-context": "60379945eb0889a4f809ea80d9b7544f8721de4227814cd41d20474fd4d14823",
    "v6-qkv-distribution": "379bd71bf3981a7b7093b2f7bd8aedea864ed04863ed80fffe017aebfe82d84d",
    "v6-qkv-concurrent": "5016466593cf627eb634e4aab79209216916d4d250d62c39416e69cdc508c0aa",
    "haidass-vocab-pipeline": "e20c1ce08df73407ffe0f62abbc2189d6cffbf6d1b18d9c2715d7510bd8e6f06",
    "v6-qkv-layer": "5bac7913f48cc0df8492099b4cffd22012c2383bc41731d5897fc7661b650051",
    "haidass-vocab-window": "a0bf68b88df11a7b31065b6df63bc8c55b4534835658c720111999b829edc6f3",
    "v6-qkv-owned": "7d0be84a70549c9639986d77257d1ad7aa15bbd6b372d7aab5c92c43c2b3a7ed",
    "v6-qkv-train-scheduled": "7d67fa8c1249c91dc6dd568244c916f78d73def7404fc8b5462ffe3e76963aec",
    "v6-value-exact-pair": "d1d77f5808154d10c4ab3fb8e2a7d71d75c7f862e8bae66012ef81ca0c44a0a3",
    "v6-qkv-train": "492df3f2fefc1cca837201069f13a3dcf7c6e3aedd47d32752dbcec4166dfbf2",
    "v6-logical-order": "8e131d6138aff9ff317856e2a39b0388eb9f1c137405cb1e2c8ec24d05c91217",
    "v6-rank-transition": "2fe90e449b4d44dfdc54d39ddf932191dd35f87b52e348b9ba3af17d89fa88f1",
    "v6-hint-landing": "573b694c0ad1b5aa460d39bcc94977fa3d4b1c39d8e15d09c9f20e96b1509d02",
    "v6-activation-carry": "106137c38e3847bb51493b9857a387b33ca899d5364daf2ad33063fcc56e1269",
    "haidass-qkv-reuse": "2743135e375d564e6a52e05265dc152035e73b97bbab8d27a893017b5baa068c",
    "v6-head-signed-stream": "eadabda3a2b201a4149d16d1feeb772cfe631f50966153f018bbfe059ef1dc93",
    "v6-head-sd": "32f7057950e8c29b04be7bc63e1c3eabe771380f877b61190e6803bb493635e3",
    "v6-head-pipeline": "20120fec75aff7054cf6894ef5d15c137ee28a8108df144efccb3bac7777533d",
    "v6-value-pipeline": "9062bd80f7394d7356710e4ad9ebe2a28ce5a46b09679cd9fa9157f0fde805e3",
    "haidass-prefix-panel": "e296fc3e9f27637f7ba3a99b1d05d9073f3094727b038948655bbdc8f0b204c6",
    "haidass-prefix-row": "d27865855978a53126146b78e89097d40a61a70e48791f165853a5e1f7461f63",
    "v6-value-ordered": "8b03f1b613d4caa0b893604a064a44f3cc771bc58776130bc523b06e856648dc",
    "v6-value-block": "7576f4ba4271e2be39ad550fd4b7a80ad305970d40bf80e145d5cac32203585c",
    "v6-value-exact32": "ec9d821b7aaa1ac8aa79484f55d5a2736bff64f4aed4228a869a7450931c126e",
    "v6-value-prompt": "1b983192034ea59076528c0a955dd67adab6368b05ea323c753e973cb7b90b12",
    "v6-value-decode": "c7d4e9f15a9886f076a4af1cd9a7ccec6ab73c9d0e638db3d51fe169b2b52c32",
    "v6-value-multi": "8ae597685813b99db66ceeea28c89687268e19c6025d0bd7a22de46694fca12c",
    "haidass-acc-active": "0f4a811e83796a1869bd91c348c14f86d2ed5f91ad77a89139d83e07063ef583",
    "v6-router-hint": "93a53ed8b4337e799b8d0c9c989e997538c6d0374f733e80e09a5ee3e1636585",
    "v6-router-layout": "2c4c051a33559d165829048aec0888bc4952ddb602e63c32b18220aa4d2d5c41",
    "haidass-acc-family": "f3951e89be59eacd6c73a4843163ff29a9f4cf1758edfafd3f2f126e314b36ba",
    "v6-early-router": "c15553c338a6ba05a25e5dfea3b63b63798d2a587a17418dc48f7a5b1b1dec2f",
    "haidass-acc": "d0ab7eb23e52f7e83e15a793bcc944a0eef0da907d530e98b8cdcb9972644b01",
    "v6-consumer-stream": "41e21f55b7a88e78daa11bc0d5d13ff1b3412c764286727e08358c9b69887a25",
    "v6-head-bounded": "370c381988f6ee250005f73285f43a3eb5c2af76797979e2935b7f0421434856",
    "v6-head-scales": "aed57fd3730f22cfe63fd7765dbaf2a70054c64c1f8fb89719153721fe827f76",
    "v6-head-dual": "4b13d95a30baa23966f990162e6fdf959d610eacdc321a9eda6f6efe5621bb7a",
    "v6-bank-pi": "c6dd9537be8700fa2f1264a15e7990296cc5f9bcd5630fa80f83bd586e1eabe0",
    "v6-scale-real": "5fe7b2053f8259f705dfd8fe08cc08c3d011826ea7fe070bc1f3211bf2afac0d",
    "v6-prefill-pair": "11a0d9fb95a9efea10f3935d29567de6e412bbda0bd0e33478f879cee7f7c531",
    "v6-signed-pi": "d4d6b6998131181966c34536ff28378b5647238d3d5f0516bb6674e77979cac4",
    "v6-body-scale": "04a5986f8d0659a9893b50b2785f7b2e08501950f240b006de796fea84030302",
    "v6-value-q8": "7801eeab49a3a0ec5c43e628d0423b0e69a0743eec213e75b292f0e176bf340b",
    "v6-value-rsp": "806a69067847fb7faca8e5a3d00b9a8319d9cbae52727a8fe2a5c71c635b110b",
    "v6-value-a12": "42766ff24166abad0aa7db447f0b1749ec2a5859a28f3d3d49d81aebc83f9e04",
}
PAIRS = ((0,1),(3,2),(5,4),(6,7))


def validated(receipt):
    mode = receipt.get("target")
    r = receipt["result"]
    if (mode not in PINS or receipt.get("state") != mode or receipt.get("status") != "complete"
            or receipt.get("evidence") != "physical-capture" or not r.get("timing_usable")
            or not receipt.get("readback_verified") or not receipt.get("sram_before")
            or receipt.get("sram_before") != receipt.get("sram_after")
            or receipt.get("rom_zhash") != PINS[mode]):
        raise ValueError("expected a complete matched Image C physical receipt")
    return mode,r


def deltas(rows,terms,pairs,skip=1):
    out = []
    for i,(left,right) in enumerate(pairs):
        a,b = rows[left],rows[right]
        out.append(dict(ids=[a["id"],b["id"]], included=i>=skip,
                        **{name:a[name]-b[name] for name in terms}))
    steady = out[skip:]
    return dict(pairs=out,
                median={k:median(p[k] for p in steady) for k in terms},
                all_median={k:median(p[k] for p in out) for k in terms},
                ranges={k:[min(p[k] for p in steady),max(p[k] for p in steady)] for k in terms})


def bank_panel(r):
    rows = r["cases"]
    if len(rows)!=20 or r["terminal"]!="V6S,END,cases=20,errors=0":
        raise ValueError("incomplete SP bank panel")
    by_shape,metrics,savings = {},{},{}
    for name,first,arms in (("gate4",0,"sddsdssd"),("dn4",8,"sddsdssd"),("dn6",16,"ssss")):
        panel=rows[first:first+len(arms)]
        for j,(row,arm) in enumerate(zip(panel,arms,strict=True)):
            stamp=row["stamp"]
            ts=[stamp[k] for k in ("start","prime_end","tail_start","end")]
            if (row["arm"]!=arm or row["shape"]!=name or row["id"]!=first+j
                    or row["warm"]!=int(j==0) or stamp["id"]!=row["id"]
                    or [row[k] for k in ("prime","body","tail")] !=
                       [(b-a)%2**32 for a,b in zip(ts,ts[1:])]
                    or row["wall"]!=(ts[-1]-ts[0])%2**32
                    or sum(row[k] for k in ("prime","body","tail"))!=row["wall"]
                    or any(row[k]!=panel[0][k] for k in ("in","out","tiles","launches","acts"))):
                raise ValueError("invalid mirrored bank window")
        item = by_shape[name] = dict(cases=panel,prep=r["preparation"][name])
        for arm in sorted(set(arms)):
            steady = [p["wall"] for p in panel[2 if len(panel)==8 else 1:] if p["arm"]==arm]
            metrics[name+"_"+arm+"_median_count"] = median(steady)
        if name!="dn6":
            item.update(deltas(panel,("wall","prime","body","tail"),PAIRS))
            gain = savings[name] = item["median"]["wall"]
            metrics[name+"_saved_count"]=gain
            metrics[name+"_saved_us"]=gain*1e6/HZ
            metrics[name+"_positive_pairs"]=sum(p["wall"]>0 for p in item["pairs"] if p["included"])
    return dict(details=by_shape,metrics=metrics,bank_savings=savings,dmem=r["dmem"],
                estimator="Steady median single minus double across three pairs per Q4 shape. First pair separate.",
                scope="Resident 64-row inputs, PI idle. No dual-bank Q6, PI contention, preparation or token timing.")


def head_panel(r,scales):
    rows = r["cases"]
    count = 20 if scales else 10
    if (r["terminal"]!=f"V6H,END,mode=image_c,cases={count},errors=0,restored=1"
            or len(rows)!=count or len(r["profiles"])!=count+30 or r["transport"]["bad"]
            or r["transport"]["bytes"]!=2142000):
        raise ValueError("failed or incomplete Q6 panel")
    groups={"whole":[]}
    metrics={}
    if scales:
        if r["alias"]["bad"] or not r["alias"]["changed"]:
            raise ValueError("stale scales")
        groups["scales"]=[]
        metrics.update(claim_count=r["claim"]["count"], alias_changed=r["alias"]["changed"])
    for i,row in enumerate(rows):
        n=i//2 if scales else i
        profile=r["profiles"][i]
        if (row["id"]!=i or row["arm"]!="abbabaabtt"[n]
                or row["total"]!=(row["end"]-row["start"])%2**32 or not profile["ok"]
                or profile["window"]<row["total"] or not row["check"]["ok"]):
            raise ValueError("missing a valid Q6 measurement")
        if row["arm"]!="t" and (row["rows"]!=1664 or row["bytes"]!=1048320):
            raise ValueError("different Q6 comparison workloads")
        if scales:
            row=dict(row,cache_count=row["cache"]["cache_count"])
            if row["cache_count"]>row["pi_open"]:
                raise ValueError("duplicate cache work")
        groups[row.get("policy","whole")].append(row)
    panels={}
    terms=("total","pi_open","pi_join","work","select","prep","residual")
    if scales:
        terms+=("cache_count",)
    for name,group in groups.items():
        # Eight ordered windows, no explicit warm-up. Preserve the first pair
        # in the primary and omit it in the sensitivity.
        pairs=((0,1),(3,2),(5,4),(6,7))
        item=panels[name]=deltas(group,terms,pairs,skip=0)
        item["without_first"]=deltas(group,terms,pairs)["median"]
        item["cases"]=group
        metrics[name+"_saved_1664_ms"]=item["median"]["total"]/C
        metrics[name+"_positive_pairs"]=sum(p["total"]>0 for p in item["pairs"])
        for arm in "abt":
            part=[x for x in group if x["arm"]==arm]
            metrics[f"{name}_{arm}_median_count"]=median(x["total"] for x in part)
    cache={}
    if scales:
        for arm in "abt":
            sample=[x for x in rows if x["arm"]==arm]
            a=[x for x in groups["whole"] if x["arm"]==arm]
            b=[x for x in groups["scales"] if x["arm"]==arm]
            if any(abs(x["id"]-y["id"])!=1 for x,y in zip(a,b,strict=True)):
                raise ValueError("unpaired maintenance observations")
            cache[arm]=deltas(a+b,terms,[(i,i+len(a)) for i in range(len(a))],skip=0)
            metrics[arm+"_cache_saved_ms"]=cache[arm]["median"]["total"]/C
    return dict(details=panels,metrics=metrics,cache=cache,claim=r.get("claim"),alias=r.get("alias"),
                transport=r["transport"],profiles=r["profiles"],
                estimator="Paired whole elapsed Count, 128 minus 104 rows per band, four adjacent 1664-row pairs.",
                scope="Physical equal-row readout with first PI, selection and final drain. Separate 72-row cold sample.")


def dual_panel(r):
    """Identify the wall effect of dual SP banks in the same 104-row PI stream."""
    if (r["terminal"]!="V6H,END,mode=image_c,cases=16,errors=0,restored=1"
            or len(r["cases"])!=16 or len(r["profiles"])!=46
            or not all(p["ok"] for p in r["profiles"]) or r["transport"]["bad"]
            or r["transport"]["bytes"]!=2142000 or r["alias"]["bad"] or not r["alias"]["changed"]):
        raise ValueError("invalid bounded dual Q6 measurement")
    metrics=dict(claim_count=r["claim"]["count"],alias_changed=r["alias"]["changed"],
                 init_setup=r["init"]["setup"])
    terms=("total","pi_open","pi_join","work","select","prep","residual")
    details={}
    for shape,first,rows,n in (("b",0,1664,8),("t",8,72,4),("c",12,104,4)):
        group=r["cases"][first:first+n]
        for j,row in enumerate(group):
            sp=row["sp_time"]
            dual="sddsdssd"[j]=="d"
            if (row["id"]!=first+j or row["arm"]!=shape or row["rows"]!=rows
                    or row["sp"]!=("dual" if dual else "single") or row["policy"]!="scales"
                    or row["bands"]!=row["cmds"] or row["cmds"]!=(16 if shape=="b" else 1)
                    or row["bytes"]!=rows*630 or row["cache"]["lines"]!=rows*3//8
                    or row["total"]!=(row["end"]-row["start"])%2**32
                    or sum(row[k] for k in terms[1:])!=row["total"]
                    or row["total"]>r["profiles"][first+j]["window"] or not row["check"]["ok"]
                    or row["guard"]["bad"] or sp["wait_valid"]!=int(dual)
                    or sp["drain"]!=row["drain"] or row["cache"]["cache_count"]>row["pi_open"]):
                raise ValueError("different workloads or inconsistent dual-bank times")
        item=details[shape]=deltas(group,terms,PAIRS[:n//2],skip=0)
        item["cases"]=group
        metrics[shape+"_saved_ms"]=item["median"]["total"]/C
        metrics[shape+"_positive_pairs"]=sum(p["total"]>0 for p in item["pairs"])
        for arm in ("single","dual"):
            by_arm=[x for x in group if x["sp"]==arm]
            metrics[shape+"_"+arm+"_ms"]=median(x["total"] for x in by_arm)/C
        metrics[shape+"_dual_wait_ms"]=median(x["sp_time"]["wait"] for x in group if x["sp"]=="dual")/C
    return dict(details=details,metrics=metrics,claim=r["claim"],alias=r["alias"],
                init=r["init"],profiles=r["profiles"],transport=r["transport"],
                estimator="Adjacent single minus dual SP elapsed across mirrored pairs with matched PI.",
                scope="Physical equal 1664-row streams and standalone 72 and 104 rows. "
                      "SP completion wait exists only in dual and is included in work.")


def active_panel(r):
    """Compare matched SP banks within the four adjacent balanced blocks.

    Only the consumer work moves into the calendar. 'tail' includes the
    rest of the transfer and must not be added to a modeled PI wire.
    """
    if (r["terminal"]!="V6B,END,mode=image_c,cases=56,errors=0,restored=1"
            or len(r["cases"])!=56 or len(r["profiles"])!=56
            or not all(p["ok"] for p in r["profiles"])):
        raise ValueError("incomplete matched PI/consumer panel")
    details,clocks,metrics={},{},{}
    terms=("issue","work","tail","total")
    order="si sa da di di da sa si da di si sa sa si di da".split()
    for shape,start,size in (("gate4",0,28416),("up4",16,28416),("dn4",32,18944),("dn6",48,26880)):
        arms=order if shape!="dn6" else "si sa sa si sa si si sa".split()
        sample=r["cases"][start:start+len(arms)]
        for j,((bank,arm),c) in enumerate(zip(arms,sample,strict=True)):
            if ((c["shape"],c["id"],c["arm"],c["bank"],c["bytes"],c["warm"])!=
                    (shape,start+j,arm,bank,size if arm=="a" else 0,int(j!=0))
                    or c["issue"]+c["work"]+c["tail"]!=c["total"] or not c["check"]["ok"]
                    or c["prime"]+c["body"]+c["drain"]!=c["work"]):
                raise ValueError("changed bytes, arm, or unclosed bank timing")
        groups=4 if shape!="dn6" else 2
        def pair(a,b):
            return [(arms.index(a,j,j+groups),arms.index(b,j,j+groups))
                    for j in range(0,len(arms),groups)]
        item=details[shape]=dict(cases=sample,prep=r["preparation"][shape])
        clocks[shape]={}
        for bank in ("s","d") if groups==4 else ("s",):
            pairs=pair(bank+"a",bank+"i")
            work=item[bank+"_active_minus_idle"]=deltas(sample,terms,pairs,skip=0)
            idle=median(sample[i]["work"] for _,i in pairs)
            active=median(sample[i]["work"] for i,_ in pairs)
            matches=sum(bool(sample[i]["pi"]["last"] & 1) for i,_ in pairs)
            clocks[shape][bank]=dict(idle=idle,active=active,bytes=size,
                                     work_delta=work["median"]["work"],busy_at_work_end=matches)
            for field,value in clocks[shape][bank].items():
                metrics[shape+"_"+bank+"_"+field]=value
        if groups==4:
            for arm in ("i","a"):
                key=shape+"_"+arm+"_saved_"
                p=item[arm+"_saved"]=deltas(sample,terms,pair("s"+arm,"d"+arm),skip=0)
                for part in terms:
                    metrics[key+part]=p["median"][part]
                metrics[key+"wins"]=sum(x["total"]>0 for x in p["pairs"])
    return dict(details=details,clocks=clocks,metrics=metrics,
                estimator="Four balanced single minus dual differences per Q4 shape and PI condition. "
                          "All pairs included, including the first case. One-arm Q6 control.",
                scope="Synthetic packets. Consumer work includes SP drain, PI tail is separate. "
                      "Only an exact concurrent shape and transfer length match earns the signed delta.")


def signed_panel(r):
    """Paired Q6 half and signed coefficients on identical positive scales."""
    rows=r["cases"]
    if len(rows)!=20 or r["terminal"]!="V6Q,END,cases=20,errors=0":
        raise ValueError("incomplete signed scale panel")
    details,metrics={},{}
    for start,shape,nrow,ncol in ((0,"dn6",64,512),(10,"head6",104,768)):
        sample=[dict(row,id=row["case"]) for row in rows[start:start+10]]
        controls=details[shape]=dict(cases=sample)
        for j,(row,arm) in enumerate(zip(sample,"h1 i1 i2 h2 h2 i2 i1 h1 i1 i2".split(),strict=True)):
            words=[row[k] for k in ("start","prime_end","tail_start","end")]
            elapsed=[(b-a)&0xffffffff for a,b in zip(words,words[1:])]
            check=row["check"]
            expected=(start+j,shape,nrow,ncol,"half" if arm[0]=="h" else "fixed",int(arm[1]),int(j>=8))
            if (tuple(row[k] for k in ("id","shape","rows","cols","mode","banks","edge"))!=expected
                    or elapsed!=[row[k] for k in ("prime","body","tail")]
                    or sum(elapsed)!=row["wall"] or row["tiles"]!=nrow*ncol//2048
                    or check["logits"]!=nrow or check["raw"]!=8*row["tiles"]
                    or any(check[k] for k in ("errors","guards","dmem","input"))):
                raise ValueError("signed scale comparison lost its control")
        for bank,pairs in ((1,((0,1),(7,6))),(2,((3,2),(4,5)))):
            saved=deltas(sample,("prime","body","tail","wall"),pairs,skip=0)
            fixed=[sample[i]["wall"] for _,i in pairs]
            half=[sample[i]["wall"] for i,_ in pairs]
            controls[str(bank)]=dict(half=half,fixed=fixed,saved=saved)
            key=f"{shape}_b{bank}_"
            metrics[key+"half_count"]=median(half)
            metrics[key+"fixed_count"]=median(fixed)
            metrics[key+"saved_count"]=saved["median"]["wall"]
            metrics[key+"saved_without_first"]=saved["pairs"][-1]["wall"] if bank==1 else saved["median"]["wall"]
            metrics[key+"edge_count"]=sample[7+bank]["wall"]
    return dict(details=details,metrics=metrics,
                estimator="Two mirrored pairs per shape/bank. First included, warm-only sensitivity separate.",
                scope="Resident PI idle. Matched controls use positive normal factors only. "
                      "Signed edge cases check correctness. Offline encoding and activation preparation excluded.")


def prefill_pair(r):
    if len(r["cases"])!=18 or r["terminal"]!="V6M,END,cases=18,errors=0":
        raise ValueError("incomplete pair panel")
    details,metrics,clocks={},{},{}
    for i,name in enumerate(("gate4","up4","dn4")):
        rows=r["cases"][6*i:6*i+6]
        tiles=32 if name=="dn4" else 48
        for j,(c,arm) in enumerate(zip(rows,"srrssr",strict=True)):
            if ((c["id"],c["arm"],c["diag"],c["shape"],c["weights"],c["tiles"],c["acts"],c["returns"])
                    !=(6*i+j,arm,int(j>=4),name,tiles if arm=="s" else tiles//2,tiles,tiles//8,tiles)
                    or c["prime"]+c["body"]+c["tail"] != c["wall"]
                    or (c["end"]-c["start"])%2**32 != c["wall"]
                    or any(c["check"][k] for k in ("errors","rd","dm","input"))):
                raise ValueError("invalid V6M case")
        measured=deltas(rows,("wall","prime","body","tail"),((0,1),(3,2)))
        diagnostics={k:rows[4]["wait"][k]-rows[5]["wait"][k]
                     for k in ("full","join","full_n","join_n")}
        diagnostics["wall"]=rows[4]["wall"]-rows[5]["wall"]
        clocks[name]={"serial":rows[3]["wall"],"reuse":rows[2]["wall"],
                      "cold_serial":rows[0]["wall"],"first_reuse":rows[1]["wall"]}
        details[name]=dict(cases=rows,serial_minus_reuse=measured,diagnostics=diagnostics)
        metrics.update({name+"_steady_saved":measured["median"]["wall"],
                        name+"_both_saved":measured["all_median"]["wall"],
                        name+"_weight_bytes_removed":tiles//2*1152,
                        **{name+"_diag_saved_"+k:v for k,v in diagnostics.items()}})
    return dict(details=details,metrics=metrics,clocks=clocks,
                estimator="Serial minus shared. One lean post-prime pair per shape, both pairs also reported.",
                scope="PI idle, two distinct resident rows per call. Diagnostic checks perturb the wall. "
                      "Do not charge their observed waits or extrapolate over concurrent transfers.")


def signed_pi(r):
    if (r["terminal"]!="V6X,END,mode=image_c,cases=48,errors=0,restored=1"
            or len(r["cases"])!=48 or len(r["profiles"])!=48):
        raise ValueError("require all four signed PI panels")
    terms=("issue","work","tail","total","prime","body","drain","epilogue")
    details,metrics,clocks={},{},{}
    for key,start,size in (("dn6/signed",0,26880),("head6/signed",16,65520),
                           ("head6/fixedpos",32,65520),("head6/legacypos",40,65520)):
        name,scale=key.split("/")
        label=name if start<32 else scale
        arms=("si sa da di di da sa si da di si sa sa si di da" if start<32 else
              "di da da di da di di da").split()
        rows=r["cases"][start:start+len(arms)]
        for j,(c,(bank,arm)) in enumerate(zip(rows,arms,strict=True)):
            if ((c["id"],c["shape"],c["scale"],c["bank"],c["arm"],c["warm"],c["bytes"])
                    != (start+j,name,scale,bank,arm,int(j!=0),size if arm=="a" else 0)
                    or not c["check"]["ok"] or c["pi"]["wr_len"]!=max(0,c["bytes"]-1)
                    or sum(c[k] for k in terms[4:])!=c["work"]
                    or c["work"]+c["issue"]+c["tail"]!=c["total"]
                    or (c["stamp"]["end"]-c["stamp"]["start"])%2**32!=c["total"]):
                raise ValueError("signed control mismatch")
        n=len(arms)//4
        def pairs(x,y):
            return [(arms.index(x,j,j+n),arms.index(y,j,j+n)) for j in range(0,len(arms),n)]
        item=details[key]=dict(cases=rows,prep=r["preparation"][key])
        clocks[label]={}
        for bank in ("s","d") if start<32 else ("d",):
            ids=pairs(bank+"a",bank+"i")
            d=item[bank+"_active_minus_idle"]=deltas(rows,terms,ids,skip=0)
            b=clocks[label][bank]=dict(idle=median(rows[j]["work"] for _,j in ids),
                     active=median(rows[j]["work"] for j,_ in ids),bytes=size,
                     work_delta=d["median"]["work"],
                     busy_at_work_end=sum(bool(rows[j]["pi"]["last"]&3) for j,_ in ids))
            metrics.update({label+"_"+bank+"_"+k:v for k,v in b.items()})
        if start<32:
            for arm in ("i","a"):
                d=item[arm+"_saved"]=deltas(rows,terms,pairs("s"+arm,"d"+arm),skip=0)
                metrics.update({label+"_"+arm+"_saved_"+k:v for k,v in d["median"].items()})
                metrics[label+"_"+arm+"_wins"]=sum(p["total"]>0 for p in d["pairs"])
    bridge={}
    for arm in ("i","a"):
        ids=[(i,i+8) for i in range(32,40) if r["cases"][i]["arm"]==arm]
        d=bridge[arm]=deltas(r["cases"],terms,ids,skip=0)
        metrics.update({"fixed_minus_legacy_"+arm+"_"+k:v for k,v in d["median"].items()})
    return dict(details=details,metrics=metrics,clocks=clocks,fixed_minus_legacy=bridge,
                estimator="Four paired contrasts with balanced order per bank and PI state. "
                          "Bridge pairs use the same data and page phase in separate groups.",
                scope="Prepared resident Q6. Work includes its SP drain. Tail includes actual PI join. "
                      "Only matched work deltas can replace a consumer inside a calendar. "
                      "Selection, repack, alpha prep, profile changes and case setup are outside wall.")


def body_scale(r):
    """V6D. Same preparation and dual banks, changing only the reducer."""
    if (r["terminal"]!="V6D,END,mode=image_c,cases=24,errors=0,restored=1"
            or len(r["cases"])!=24 or len(r["profiles"])!=24):
        raise ValueError("require the complete V6D image")
    terms=("issue","work","tail","total","prime","body","drain","epilogue")
    details,metrics,clocks={},{},{}
    for i,(shape,exceptions,mask) in enumerate((("q2b10",2,0x010100),("k10b1",8,0x030101),("o",0,0))):
        rows=r["cases"][8*i:8*i+8]
        band=r["bands"][shape]
        if (band["exceptions"],band["mask"])!=(exceptions,mask):
            raise ValueError("uncalibrated body band")
        for j,(c,(scale,arm)) in enumerate(zip(rows,"wi si sa wa wa sa si wi".split(),strict=True)):
            if ((c["id"],c["shape"],c["scale"],c["bank"],c["arm"],c["warm"],c["bytes"])
                    !=(8*i+j,shape,scale,"d",arm,int(j!=0),28416 if arm=="a" else 0)
                    or not c["check"]["ok"] or c["tiles"]!=24
                    or c["check"]["raw"]!=384 or c["check"]["logits"]!=64
                    or sum(c[k] for k in terms[4:])!=c["work"]
                    or c["work"]+c["issue"]+c["tail"]!=c["total"]
                    or (c["stamp"]["end"]-c["stamp"]["start"])%2**32!=c["total"]):
                raise ValueError("body scale sample mismatch")
        item=details[shape]=dict(cases=rows,prep=r["preparation"][shape],band=band)
        clocks[shape]={}
        for scale,pairs in (("w",((3,0),(4,7))),("s",((2,1),(5,6)))):
            d=item[scale+"_active_minus_idle"]=deltas(rows,terms,pairs,skip=0)
            clock=clocks[shape][scale]=dict(idle=median(rows[j]["work"] for _,j in pairs),
                    active=median(rows[j]["work"] for j,_ in pairs),bytes=28416,
                    work_delta=d["median"]["work"],
                    busy_at_work_end=sum(bool(rows[j]["pi"]["last"]&3) for j,_ in pairs))
            metrics.update({shape+"_"+scale+"_"+k:v for k,v in clock.items()})
        for arm,pairs in (("i",((0,1),(7,6))),("a",((3,2),(4,5)))):
            d=item[arm+"_saved"]=deltas(rows,terms,pairs,skip=0)
            metrics.update({shape+"_"+arm+"_saved_"+k:v for k,v in d["median"].items()})
            metrics[shape+"_"+arm+"_wins"]=sum(p["total"]>0 for p in d["pairs"])
            if arm=="i":
                metrics[shape+"_i_return_saved_work"]=d["pairs"][1]["work"]
    return dict(details=details,metrics=metrics,clocks=clocks,
                estimator="Two pairs per band and PI state, including first whole-decoder touch. "
                          "Return contrast reported separately. Positive savings favor selective.",
                scope="Dual Q4 64 x 768. Full IEEE versus tile mask and exact exceptions. "
                      "Work includes SP drain. Issue and PI join paid once by the caller. "
                      "Input quantization, repack, profile and first setup are outside these walls.")


def value_panel(r):
    if (r["terminal"]!="V6V,END,mode=image_c,cases=16,errors=0,restored=1"
            or len(r["cases"])!=16 or len(r["profiles"])!=16):
        raise ValueError("require complete V6V")
    rows=r["cases"]
    arms="ci ti ta ca ca ta ti ci".split()*2
    for j,(c,(impl,arm)) in enumerate(zip(rows,arms,strict=True)):
        if ((c["id"],c["impl"],c["arm"],c["bytes"],c["first"])!=
                (j,impl,arm,52224 if arm=="a" else 0,int(j==0))
                or not c["check"]["ok"] or c["check"]["logits"]!=64
                or sum(c[k] for k in ("issue","work","tail"))!=c["total"]
                or (c["stamp"]["end"]-c["stamp"]["start"])%2**32!=c["total"]):
            raise ValueError("wrong V8 value case")
    def pairs(a,b):
        return [(arms.index(a,i,i+4),arms.index(b,i,i+4)) for i in range(0,16,4)]
    details,clocks,metrics={},{},{}
    terms=("work","issue","tail","total")
    for impl in ("c","t"):
        ids=pairs(impl+"a",impl+"i")
        d=details[impl+"_active_minus_idle"]=deltas(rows,terms,ids,skip=0)
        clock=clocks[impl]=dict(idle=median(rows[j]["work"] for _,j in ids),
                active=median(rows[j]["work"] for j,_ in ids),bytes=52224,
                work_delta=d["median"]["work"],
                busy_at_work_end=sum(bool(rows[j]["pi"]["last"]&3) for j,_ in ids))
        metrics.update({impl+"_"+k:v for k,v in clock.items()})
        metrics[impl+"_idle_mmac_s"]=64*768*HZ/clock["idle"]/1e6
        metrics[impl+"_idle_48_ms"]=48*clock["idle"]/C
    for arm in ("i","a"):
        d=details[arm+"_saved"]=deltas(rows,terms,pairs("c"+arm,"t"+arm),skip=0)
        metrics.update({arm+"_saved_"+k:v for k,v in d["median"].items()})
        metrics[arm+"_wins"]=sum(p["total"]>0 for p in d["pairs"])
        metrics[arm+"_saved_work_48_ms"]=48*d["median"]["work"]/C
    return dict(cases=rows,details=details,metrics=metrics,clocks=clocks,
                estimator="Two CI TI TA CA CA TA TI CI repeats. Four paired contrasts per state.",
                scope="64 by 768 native Q8_0 with FP32 inputs. Same four ordered sums. Cache-cold "
                      "resident band. No SP. PI samples at start and end do not locate the completion edge.")


def head_pipeline(r):
    """Pair the same signed head and LEN in neighboring orders."""
    impls,arms="dppddppdpddppddp","iiiiaaaaaaaaiiii"
    plan=r["plan"]
    rows=r["cases"]
    if (r["terminal"]!="V6HP,END,mode=image_c,cases=16,errors=0,restored=1"
            or len(r["profiles"])!=16 or len(rows)!=16
            or tuple(plan[k] for k in ("impl","arms","rows","tiles","cart","dram"))
            !=(impls,arms,104,39,0x100a1000,0x00600040)):
        raise ValueError("wrong V6HP profile or geometry")
    terms=("issue","prime","body","drain","epilogue","work","tail","total","setup","imem")
    marks=("start","work_start","prime_end","tail_start","sp_end","work_end","end")
    for i,(c,impl,arm) in enumerate(zip(rows,impls,arms,strict=True)):
        stamp=c["stamp"]
        t=[(stamp[k]-stamp["start"])%2**32 for k in marks]
        intervals=[y-x for x,y in zip(t,t[1:])]
        if ((c["id"],c["shape"],c["scale"],c["impl"],c["arm"],c["warm"],c["bytes"],c["tiles"])
                !=(i,"head6","signed",impl,arm,int(i>0),65520 if arm=="a" else 0,39)
                or intervals!=[c[k] for k in (*terms[:5],"tail")] or min(intervals)<=0
                or c["work"]!=t[5]-t[1] or c["total"]!=t[6] or t[6]>=2**31
                or not 0<c["imem"]<c["setup"] or not c["check"]["ok"]
                or (c["check"]["raw"],c["check"]["logits"])!=(312,104)
                or c["pi"]["wr_len"]!=max(0,c["bytes"]-1)):
            raise ValueError(f"inconsistent V6HP at {i}")
    clocks,paired,metrics={},{},{}
    for arm in "ia":
        def ids(impl):
            return [i for i,c in enumerate(rows) if c["arm"]==arm and c["impl"]==impl]
        for impl in "dp":
            indices=ids(impl)
            clock=clocks[impl+arm]={k:median(rows[j][k] for j in indices) for k in terms}
            clock["busy_at_work_end"]=sum(bool(rows[j]["pi"]["last"]&3) for j in indices)
            metrics.update({impl+arm+"_"+k:v for k,v in clock.items()})
        pairs=list(zip(ids("d"),ids("p"),strict=True))
        if any(abs(a-b)!=1 for a,b in pairs):
            raise ValueError("head pairs not adjacent")
        d=paired[arm]=deltas(rows,terms,pairs,skip=int(arm=="i"))
        metrics.update({arm+"_saved_"+k:v for k,v in d["median"].items()})
        metrics[arm+"_wins"]=sum(x["total"]>0 for x in d["pairs"] if x["included"])
        metrics[arm+"_saved_us"]=d["median"]["total"]*1e6/HZ
    metrics["logits"]=sum(c["check"]["logits"] for c in rows)
    metrics["raw"]=sum(c["check"]["raw"] for c in rows)
    return dict(cases=rows,paired=paired,clocks=clocks,metrics=metrics,
                estimator="Adjacent dual minus strip pairs, excluding only the first idle pair after boot.",
                scope="Signed 104-row consumer with independent 65520-byte PI. IMEM is within external setup. "
                      "Consumer segments sum to work and issue plus work plus tail equals total. "
                      "The stream, output selection and last 72 rows require separate measurements.")


def value_multi_panel(r, *, decode=False, ordered=False, pipeline=False, block=False, prompt=False,
                      exact32=False, exact_pair=False):
    """Mirrored comparisons within one linked layout and one transfer state."""
    if exact_pair:
        prefix,impls="V6XP","bxsp"
        order="bi xi si pi ba xa sa pa pa sa xa ba pi si xi bi".split()
        contrasts=(("single","b","x"),("paired","s","p"))
        scope="One shared Stripe32 layout. Scheduled versus blocked with one and two inputs."
    elif exact32:
        prefix,impls="V6X32","bs"
        order="bi si si bi ba sa sa ba bi si si bi".split()
        contrasts=(("scheduled","b","s"),)
        scope="One input, identical Stripe32. Compare compiler and explicitly scheduled four-chain loops."
    elif prompt:
        prefix,impls="V6VT","tbms"
        order="ti bi mi si ta ba ma sa sa ma ba ta si mi bi ti".split()
        contrasts=(("single","t","b"),("paired","m","s"))
        scope="Prompt native and stripe32, one or two inputs. Cache conditioning and PI profile setup outside work."
    elif block:
        prefix,impls="V6VB","cpb"
        order="ci pi bi ca pa ba ba pa ca bi pi ci".split()
        contrasts=(("adjacent","c","p"),("stripe","c","b"),("traversal","p","b"))
        scope="One FP32 input. Native, adjacent pairs and K-block traversal. Offline pack excluded."
    elif pipeline:
        prefix,impls="V6VP","cp"
        order="ci pi ca pa pa ca pi ci".split()
        contrasts=(("expand","c","p"),)
        scope="Compiler pair vs SP FP32 expansion. IMEM and lookup setup included in work."
    elif ordered:
        prefix,impls="V6Y","tcsn"
        order="ti ci si ni ta ca sa na na sa ca ta ni si ci ti".split()
        contrasts=(("compiler","t","c"),("spaced","t","s"),("signed","t","n"))
        scope="One input. Compiler pair, separated multiplies or signed-byte conversion."
    elif decode:
        prefix,impls="V6Z","tch"
        order="ti ci hi ta ca ha ha ca ta hi ci ti".split()
        contrasts=(("compiler","t","c"),("assembly","t","h"))
        scope="One input, table vs compiler or assembly dual-output."
    else:
        prefix,impls="V6U","tdsm"
        order="ti di ta da da ta di ti si mi sa ma ma sa mi si".split()
        contrasts=(("decode","t","d"),("prefill","s","m"))
        scope="One input (t,d) or two inputs (s,m)."
    rows=r["cases"]
    if (r["terminal"]!=f"{prefix},END,mode=image_c,cases={len(order)},errors=0,restored=1"
            or len(r["profiles"])!=len(order) or len(rows)!=len(order)):
        raise ValueError(f"incomplete {prefix} panel")
    def inputs(impl):
        if exact_pair:
            return 2 if impl in "sp" else 1
        return 2 if prefix in ("V6U","V6VT") and impl in "sm" else 1
    for j,(c,(impl,arm)) in enumerate(zip(rows,order,strict=True)):
        st=c["stamp"]
        edges=[(st[k]-st["start"])%2**32 for k in ("start","work_start","work_end","end")]
        if ((c["id"],c["impl"],c["arm"],c["bytes"],c["first"])!=
                (j,impl,arm,52224 if arm=="a" else 0,int(j==0))
                or not c["check"]["ok"] or c["check"]["logits"]!=64*inputs(impl)
                or [c["issue"],c["work"],c["tail"]]!=[y-x for x,y in zip(edges,edges[1:])]
                or edges[-1]!=c["total"] or any(x>=y for x,y in zip(edges,edges[1:]))):
            raise ValueError(f"changed {prefix} observation at {j}")
        if prompt or exact_pair:
            setup=c["setup"]
            ends=[(v-setup["start"])%2**32 for v in
                  (setup["start"],setup["cache_end"],setup["profile_end"],st["start"])]
            if (setup["id"]!=j or not 0<ends[1]<ends[2]<=ends[3]<2**31
                    or [setup[k] for k in ("cache","profile","gap")]!=
                       [b-a for a,b in zip(ends,ends[1:])]):
                raise ValueError(f"invalid {prefix} setup attribution")
        if pipeline:
            sp=c["sp"]
            enabled=impl=="p"
            if ((sp["id"],sp["batches"],sp["in"],sp["out"],sp["code"],sp["lut"])
                    !=(j,96*enabled,52224*enabled,196608*enabled,632*enabled,1024*enabled)
                    or sp["guard_bad"] or sp["words_bad"] or sp["idle"]!=1
                    or not 0<=sp["setup"]<c["work"] or bool(sp["setup"])!=enabled):
                raise ValueError("wrong V6VP SP expansion")
    terms=("work","total","issue","tail")
    details,clocks,metrics={},{},{}
    def pairs(a,b):
        return list(zip(*(tuple(i for i,c in enumerate(order) if c==name) for name in (a,b)),strict=True))
    for impl in impls:
        active=[i for i,key in enumerate(order) if key==impl+"a"]
        idle=[i for i,key in enumerate(order) if key==impl+"i"]
        a_work=median(rows[i]["work"] for i in active)
        i_work=median(rows[i]["work"] for i in idle)
        if exact32:
            # The active block is bracketed by two idle blocks. Each active
            # sample has two references. Never count those as four active runs.
            added=a_work-i_work
            for side,block in (("before",idle[:2]),("after",idle[2:])):
                key=impl+"_active_minus_"+side
                details[key]=deltas(rows,terms,zip(active,block,strict=True),skip=0)
                metrics[key]=details[key]["median"]["work"]
        else:
            delta=details[impl+"_active_minus_idle"]=deltas(rows,terms,pairs(impl+"a",impl+"i"),skip=0)
            added=delta["median"]["work"]
        clock=clocks[impl]=dict(idle=i_work,active=a_work,bytes=52224,
                               work_delta=added,rows=inputs(impl),
                               busy_at_work_end=sum(bool(rows[j]["pi"]["last"]&3) for j in active))
        metrics.update({impl+"_"+k:v for k,v in clock.items()})
        metrics[impl+"_idle_mmac_s"]=clock["rows"]*64*768*HZ/clock["idle"]/1e6
        if prompt or exact_pair:
            for part in ("cache","profile","gap"):
                metrics[impl+"_setup_"+part]=median(c["setup"][part] for c in rows if c["impl"]==impl)
    for name,a,b in contrasts:
        for state in "ia":
            key=name+"_"+state
            d=details[key]=deltas(rows,terms,pairs(a+state,b+state),skip=0)
            metrics.update({key+"_saved_"+k:v for k,v in d["median"].items()})
            metrics[key+"_saved_us"]=d["median"]["total"]*1e6/HZ
            metrics[key+"_wins"]=sum(p["total"]>0 for p in d["pairs"])
    metrics["logits"]=sum(c["check"]["logits"] for c in rows)
    estimator=("Four idle and two active mirrored pairs, control minus scheduled. Active work median minus "
               "pooled idle work median for each implementation. Initial call included." if exact32 else
               "Two mirrored pairs per state, including the cold initial call. Control minus candidate.")
    return dict(cases=rows,details=details,clocks=clocks,metrics=metrics,estimator=estimator,
                scope=f"64 outputs by 768, Q8_0 with ordered FP32 sums. {scope} "
                      "Aligned cache-disjoint vectors, outputs and lookup. Only one PI during the entire call. "
                      "Use work once, overlap PI independently. No concurrent SD.")


def rsp_value_panel(r, *, a12=False):
    """Matched active minus idle work only. Retain the first pair for the cold check."""
    prefix,expected=("V6A","v6a12val") if a12 else ("V6R","v6vrsp28")
    if (r["terminal"]!=prefix+",END,mode=image_c,cases=16,errors=0,restored=1"
            or r["boot"]["build"]!=expected
            or len(r["cases"])!=16 or len(r["profiles"])!=16):
        raise ValueError("require complete "+prefix)
    rows=r["cases"]
    details,clocks,metrics={},{},{}
    for index,name in enumerate(("regular","edge")):
        prep=r["prep"][name]
        if prep["code_bytes"]!=352 or min(prep["act"],prep["setup"])<=0:
            raise ValueError("unknown Q8 activation or kernel cost")
        group=rows[8*index:8*index+8]
        for j,(a,c) in enumerate(zip("iaaiaiia",group,strict=True)):
            n=52224 if a=="a" else 0
            ck=c["check"]
            stamp=c["stamp"]
            times=[stamp[k] for k in ("start","work_start","work_end","end")]
            if ((c["id"],c["fixture"],c["arm"],c["bytes"],c["first"])!=
                    (8*index+j,name,a,n,int(j==0))
                    or (ck["ok"],ck["dots"],ck["logits"])!=(1,1536,64)
                    or any(ck[k] for k in ("dot_bad","logit_bad","guard_bad","pi_bad","input_bad"))
                    or c["pi"]["wr_len"]!=max(0,n-1)
                    or any((hi-lo)%2**32!=c[t] for t,lo,hi in
                           zip(("issue","work","tail"),times,times[1:]))
                    or sum(c[k] for k in ("issue","work","tail"))!=c["total"]):
                raise ValueError("bad RSP V closure or identity")
        pairs=[(a,i) for i,a in PAIRS]
        d=details[name]=deltas(group,("work","issue","tail","total"),pairs)
        active=[group[a] for a,_ in pairs[1:]]
        clocks[name]=dict(idle=median(group[i]["work"] for _,i in pairs[1:]),
                          active=median(c["work"] for c in active),bytes=52224,
                          work_delta=d["median"]["work"],
                          busy_at_work_end=sum(bool(c["pi"]["last"]&3) for c in active),
                          act=prep["act"],setup=prep["setup"])
        clock=clocks[name]
        metrics.update({name+"_"+k:v for k,v in clock.items()})
        metrics[name+"_idle_mmac_s"]=64*768*HZ/clock["idle"]/1e6
        metrics[name+"_idle_48_ms"]=48*clock["idle"]/C
        metrics[name+"_activation_12_ms"]=12*clock["act"]/C
    return dict(cases=rows,details=details,metrics=metrics,clocks=clocks,
                estimator="IAAI AIIA per fixture. Omit only the cold pair from steady medians.",
                scope="Q8_0 weights, group-32 "+("A12" if a12 else "A8")+" input and ordered FP32 reduction. Work includes "
                      "SP traffic. Activation per vector and IMEM per phase switch are outside work.")


def haidass_panel(r):
    """AB warmups, then two mirrored blocks. PI is complete before SP starts."""
    rows = r["cases"]
    if (r["terminal"]!="HAC,END,mode=image_c,cases=10,errors=0,restored=1"
            or len(rows)!=10 or r["warmup_ids"]!=[0,1] or r["measured_ids"]!=list(range(2,10))
            or r["plan"]["sp_bytes"]!=25856 or r["plan"]["bytes"]!=16512
            or r["plan"]["requests"]!=122):
        raise ValueError("invalid HAC receipt or transfer shapes")
    terms = ("setup","pi","submit","wait","total")
    for i,(arm,row) in enumerate(zip("ababbabaab",rows,strict=True)):
        stamp=row["stamp"]
        edges=("setup0","setup1","pi0","len0","len1","pi1","sp0","issued","sp1")
        t=[(stamp[k]-stamp["setup0"])%2**32 for k in edges]
        if (row["id"]!=i or arm!=row["arm"] or row["warmup"]!=int(i<2)
                or any(a>=b for a,b in zip(t,t[1:])) or t[-1]>=2**31
                or [row[k] for k in terms]!=[t[1],t[5]-t[2],t[7]-t[6],t[8]-t[7],t[8]-t[6]]
                or row["check"]["ok"]!=1 or row["check"]["words"]!=256):
            raise ValueError("HAC control, boundary or integer comparison changed")
    clocks={arm:{k:median(c[k] for c in rows[2:] if c["arm"]==arm) for k in terms}
            for arm in "ab"}
    paired=deltas(rows,terms,[(0,1),(2,3),(5,4),(7,6),(8,9)])
    prior={"a":42274,"b":34951}
    gain=paired["median"]["total"]
    metrics={f"{arm}_{k}_count":v for arm,d in clocks.items() for k,v in d.items()}
    metrics.update({f"{arm}_minus_sim_count":clocks[arm]["total"]-prior[arm] for arm in prior})
    metrics.update(saved_count=gain,saved_us=gain*1e6/HZ,
                   saved_low_count=paired["ranges"]["total"][0],
                   saved_high_count=paired["ranges"]["total"][1],
                   positive_pairs=sum(p["total"]>0 for p in paired["pairs"] if p["included"]),
                   words=sum(c["check"]["words"] for c in rows))
    return dict(cases=rows,plan=r["plan"],clocks=clocks,paired=paired,metrics=metrics,
                estimator="Steady medians per arm and paired A minus B, excluding the initial AB.",
                scope="Haidass W4 four rows by 64 outputs at K512. Bare RSP command includes submit "
                      "through BREAK and output drain. PI and IMEM setup outside. No active PI, "
                      "long-K measurement or whole-request timing.")


def haidass_family(r):
    """Only use commands with the same input, output, placement and PI scope."""
    rows=r["cases"]
    warm=[0,1,10,11,20,21]
    if (r["terminal"]!="HAF,END,shapes=3,cases=30,errors=0,pi_idle=1"
            or len(rows)!=30 or r["warmup_ids"]!=warm
            or r["measured_ids"]!=[i for i in range(30) if i not in warm]):
        raise ValueError("incomplete HAF panel")
    shapes=(("w",512,224,90176,417),("m",512,192,77312,358),("l",1664,64,81728,338))
    terms=("setup","submit","wait","total")
    clocks,paired,metrics={},{},{}
    for idx,(plan,shape) in enumerate(zip(r["plans"],shapes,strict=True)):
        name,k,n,sp,requests=shape
        if (tuple(plan[h] for h in ("shape","k","outputs","sp_bytes","requests"))!=shape
                or plan["rows"]!=4 or plan["bytes"]!=k*n*129//256):
            raise ValueError("changed HAF workload")
        block=rows[10*idx:10*idx+10]
        for j,(arm,c) in enumerate(zip("ababbabaab",block,strict=True)):
            st=c["stamp"]
            t=[(st[h]-st["setup0"])%2**32 for h in ("setup0","setup1","sp0","issued","sp1")]
            if (c["id"]!=10*idx+j or c["shape"]!=name or c["arm"]!=arm or c["warmup"]!=int(j<2)
                    or any(a>=b for a,b in zip(t,t[1:])) or t[-1]>=2**31
                    or [c[h] for h in terms]!=[t[1],t[3]-t[2],t[4]-t[3],t[4]-t[2]]
                    or (c["io"]["pi0"]|c["io"]["pi1"])&3
                    or c["check"]["ok"]!=1 or c["check"]["words"]!=n*4):
                raise ValueError("bad HAF command, interval or PI observation")
        clocks[name]={arm:{h:median(c[h] for c in block[2:] if c["arm"]==arm) for h in terms}
                      for arm in "ab"}
        d=paired[name]=deltas(block,terms,[(0,1),(2,3),(5,4),(7,6),(8,9)])
        gain=d["median"]["total"]
        metrics.update({f"{name}_{arm}_{h}_count":v for arm,dct in clocks[name].items()
                        for h,v in dct.items()})
        metrics.update({name+"_saved_count":gain,name+"_saved_us":gain*1e6/HZ,
                        name+"_positive_pairs":sum(p["total"]>0 for p in d["pairs"] if p["included"]),
                        name+"_saved_low":d["ranges"]["total"][0],name+"_saved_high":d["ranges"]["total"][1]})
    metrics["words"]=sum(c["check"]["words"] for c in rows)
    return dict(cases=rows,plans=r["plans"],clocks=clocks,paired=paired,metrics=metrics,
                estimator="Each shape has one initial AB pair then ABBA BAAB. Report paired A minus B.",
                scope="SP submit through drain with PI idle at both boundaries. IMEM setup separate. "
                      "One placement per four-row command. No concurrent transfer timing.")


def haidass_active(r,*,placement=False,panels=False):
    """Uppercase marks PI on. Placement compares two addresses with the same kernel."""
    plan=r["plan"]
    order="aAbBcCdDabdcABDCBCADbcadcdbaCDBADACBdacb" if panels else "aAbBaABbAbaBbBAaBabA"
    warm=8 if panels else 4
    prefix="HPN" if panels else "HPR" if placement else "HAP"
    if (r["terminal"]!=f"{prefix},END,mode=image_c,cases={len(order)},errors=0,restored=1"
            or r["warmup_ids"]!=list(range(warm)) or r["measured_ids"]!=list(range(warm,len(order)))
            or tuple(plan[k] for k in ("arms","rows","outputs","k","bytes","sp_bytes"))
                !=(order,4,224,512,57792,90176) or (not panels and plan["requests"]!=417)):
        raise ValueError(f"wrong {prefix} command or mode")
    if panels and tuple(plan[k] for k in ("act","sums","out","panel","pitch","next","pi_bytes"))!=(
            4306736,4307760,4293424,4981872,26880,7078512,37888):
        raise ValueError("wrong HPN locations or PI tail")
    if placement and not panels and tuple(plan[k] for k in ("act","sums","out","alt_act","alt_sums","alt_out","pitch","next","pi_bytes"))!=(
            7507952,7508976,7494640,4306736,4307760,4293424,26880,7078512,37888):
        raise ValueError("wrong HPR locations or PI tail")
    terms=("setup","pi","submit","wait","total","tail","wall")
    more=("start_to_sp","after_setup","sp_done","join_end","after_join","pi_width","sp_width")
    rows=[]
    for i,(code,c) in enumerate(zip(order,r["cases"],strict=True)):
        st=c["stamp"]
        t={k:(v-st["wall0"])%2**32 for k,v in st.items() if k!="id"}
        sp=t["sp1"]
        active=code.isupper()
        pi=t["pi1"] if active else 0
        end=max(pi,sp)
        if (c["id"]!=i or c["arm"]!=code.lower() or c["active"]!=active or c["warmup"]!=(i<warm)
                or not 0<t["len0"]<t["len1"]<t["setup0"]<t["setup1"]<t["sp0"]<t["issued"]<=t["sp_prev"]<sp
                or (active and not t["issued"]<=t["pi_prev"]<pi)
                or (not active and not t["pi_prev"]==t["pi1"]==t["len1"])
                or not end<t["wall1"]<2**31
                or [c[h] for h in terms]!=[t["setup1"]-t["setup0"],pi,t["issued"]-t["sp0"],
                    sp-t["issued"],sp-t["sp0"],end-sp,t["wall1"]]
                or c["check"]["ok"]!=1 or c["check"]["words"]!=896):
            raise ValueError(f"inconsistent {prefix} timing or verification at {i}")
        if (placement or panels) and (c["poll"]["id"]!=i or c["poll"]["samples"]<=0
                or (not panels and c["imem"]!=1856)):
            raise ValueError("unpaired HPR program or samples")
        if panels:
            pack=c["pack"]
            arm=code.lower()
            packed=arm in "bd"
            wide=arm in "cd"
            cost=(pack["pack1"]-pack["pack0"])%2**32
            charged=(st["wall1"]-pack["pack0"])%2**32
            gap=(st["wall0"]-pack["pack1"])%2**32
            if (c["imem"]!=dict(a=1856,b=1840,c=1840,d=1816)[arm]
                    or c["requests"]!=417-168*packed-49*wide
                    or (pack["id"],pack["bytes"],pack["packed"],pack["wide"],pack["bad"])!=(
                        i,4096*packed,packed,wide,0)
                    or (pack["reformat"],pack["charged"])!=(cost,charged)
                    or bool(cost)!=packed or charged!=cost+gap+c["wall"] or charged>=2**31):
                raise ValueError(f"inconsistent HPN pack or geometry at {i}")
            c=dict(c,charged=charged,reformat=cost,transition=gap)
        rows.append(dict(c,code=code,start_to_sp=t["sp0"],after_setup=t["sp0"]-t["setup1"],
                         sp_done=sp,join_end=end,after_join=t["wall1"]-end,
                         pi_width=t["pi1"]-t["pi_prev"],sp_width=sp-t["sp_prev"]))
    ids={k:[c["id"] for c in rows[warm:] if c["code"]==k] for k in order[:warm]}
    contrasts=("ab","AB","Aa","Bb")
    if panels:
        more+=("charged","transition","reformat","requests")
        contrasts+=("ac","AC","ad","AD","bd","BD","cd","CD","Cc","Dd")
    paired={a+b:deltas(rows,terms+more,zip(ids[a],ids[b],strict=True),skip=0)
            for a,b in contrasts}
    clocks={k:{h:median(rows[i][h] for i in v) for h in terms+more} for k,v in ids.items()}
    metrics={f"{k}_{h}_count":v for k,dct in clocks.items() for h,v in dct.items()}
    metrics.update({f"{k}_delta_{h}_count":v for k,d in paired.items() for h,v in d["median"].items()})
    metrics["words"]=sum(c["check"]["words"] for c in rows)
    metrics["pi_complete_before_sp_steady"]=sum(c["pi"]<c["sp_done"] for c in rows[warm:] if c["active"])
    if placement or panels:
        for k,positions in ids.items():
            for kind in ("samples","pi_busy","sp_live","dma_busy","dma_full","pi_sp","pi_dma"):
                metrics[k+"_observations_"+kind]=sum(rows[i]["poll"][kind] for i in positions)
        scope=("Identical 1856 B program. B changes the four row addresses; active PI fetches 37888 B. "
               "Joint status samples count observations only. They do not measure stall duration.")
    else:
        scope="One 4x512x224 SP command with or without an adjacent 57792-byte PI read."
    if panels:
        scope=("A is row input, B adds packed panels, C widens startup and D does both. "
               "Active PI is a 37888 B next transfer. Charged includes conversion and transition. "
               "For reuse, pay that once and wall for each remaining invocation.")
        for left,right in ("ab","AB","ad","AD","cd","CD"):
            for calls in (1,2,6,14):
                gains=[x["charged"]+(calls-1)*x["wall"] for x in paired[left+right]["pairs"]]
                metrics[f"{left}{right}_reuse{calls}_count"]=median(gains)
    return dict(cases=rows,plan=plan,clocks=clocks,paired=paired,metrics=metrics,
                estimator=f"Omit the {warm} initial commands. Pair by occurrence per balanced round, left minus right.",
                scope=scope+" "
                      "Wall to observed joint completion includes IMEM setup. PI and SP observations "
                      "overlap. No SD traffic. Poll widths bound detection, not free CPU time.")


def early_router_panel(r,layout=False):
    """All command inputs are cold, including the mirrored first pair."""
    rows=r["cases"]
    arms="arebsppsbera"*2 if layout else "soosossopppp"
    early,post=("are","bsp") if layout else ("so","p")
    target="V6L" if layout else "V6E"
    n=len(arms)
    if (r["terminal"]!=f"{target},END,cases={2*n},errors=0" or len(rows)!=2*n
            or r["plan"]["weight_bytes" if layout else "be_bytes"]!=76800 or r["plan"]["arms"]!=arms):
        raise ValueError("invalid routing panel")
    stages=("norm","scores","select","prob","wall")
    metrics,clocks,paired={},{},{}
    for j,fixture in enumerate(("regular","ties")):
        group=rows[n*j:n*(j+1)]
        for i,(arm,row) in enumerate(zip(r["plan"]["arms"],group,strict=True)):
            stamp=row["stamp"]
            t=[(stamp[k]-stamp["start"])%2**32 for k in
               ("start","norm_end","scores_end","select_end","end")]
            if ((row["id"],row["arm"],row["fixture"],row["cold"])!=(j*n+i,arm,fixture,1)
                    or not 0<t[1]<t[2]<t[3]<=t[4]<2**31 or (t[3]<t[4])!=(arm in post)
                    or row["k"]!=(4 if arm in post else 8)
                    or [row[k] for k in stages]!=[t[1],t[2]-t[1],t[3]-t[2],t[4]-t[3],t[4]]
                    or row["check"]["ok"]!=1):
                raise ValueError("inconsistent router stamps or workload")
        clocks[fixture]={}
        for arm in early+post:
            panel=[c for c in group if c["arm"]==arm]
            d=clocks[fixture][arm]={k:median(c[k] for c in panel) for k in stages}
            metrics.update({fixture+"_"+arm+"_"+k:v for k,v in d.items()})
        if layout:
            paired[fixture]={}
            for x,y in ("ar","ae","re","bs","bp","sp"):
                indices=lambda symbol:[i for i,a in enumerate(arms) if a==symbol]
                pairs=zip(indices(x),indices(y),strict=True)
                d=paired[fixture][x+y]=deltas(group,stages,pairs,skip=0)
                metrics[fixture+"_"+x+y+"_saved"]=d["median"]["wall"]
                metrics[fixture+"_"+x+y+"_positive"]=sum(v["wall"]>0 for v in d["pairs"])
            continue
        paired[fixture]=deltas(group,stages,PAIRS,skip=0)
        metrics[fixture+"_interleave_saved"]=paired[fixture]["median"]["wall"]
        metrics[fixture+"_positive_pairs"]=sum(x["wall"]>0 for x in paired[fixture]["pairs"])
    if layout:
        for arm,loops in zip(early+post,(11,11,11,12,12,12),strict=True):
            metrics[arm+"_layers_ms"]=loops*clocks["regular"][arm]["wall"]/C
    else:
        metrics.update(hint_11_layers_ms=11*clocks["regular"]["o"]["wall"]/C,
                       sequential_post_12_ms=12*clocks["regular"]["p"]["wall"]/C)
    return dict(cases=rows,clocks=clocks,metrics=metrics,paired=paired,plan=r["plan"],cal=r["cal"],
                estimator="All four cold samples per arm. No subtraction of stamp calibration.",
                scope="FFN norm, resident big-endian 24 by 768 FP32 router, selection. Post arm also "
                      "normalizes top-four probabilities. Excludes the attention residual addition, "
                      "invalidation, policy code and any shared-media contention.")


def hint_landing(r):
    """Price the entire W8 call and one PI lifetime. Never infer a clear edge."""
    rows=r["cases"]
    if (r["terminal"]!="V6HL,END,mode=image_c,cases=18,errors=0,restored=1"
            or len(rows)!=18 or r["plan"]["arms"]!="isoosi"):
        raise ValueError("expected matched physical V6HL")
    clocks,details,metrics={},{},{}
    stages=("issue","pre_hint","act","setup","work","drain","rank_count","pre_join","join","clear")
    for j,(kind,n) in enumerate((("v",52224),("u",25600),("q",28416))):
        group=rows[6*j:6*j+6]
        for i,(arm,x) in enumerate(zip("isoosi",group,strict=True)):
            if ((x["id"],x["shape"],x["arm"],x["bytes"])!=(j*6+i,kind,arm,n if arm!="i" else 0)
                    or x["hint"]!=sum(x[k] for k in stages[2:7])
                    or x["wall"]!=sum(x[k] for k in stages)
                    or x["pi_lower"]>x["pi_upper"] or not x["check"]["ok"]):
                raise ValueError("unbalanced landing receipt")
        paired=deltas(group,("wall","hint","join","act","work"),((1,2),(4,3)),skip=0)
        obs=group[2:4]
        idle=[x for x in group if x["arm"]=="i" and not x["first"]]
        def med(key,xs=obs):
            return median(x[key] for x in xs)
        # Round cumulative boundaries, never each sub-interval independently.
        prev=0
        elapsed=0
        partition={}
        for key in stages:
            elapsed+=med(key)
            partition[key]=round(elapsed)-prev
            prev=round(elapsed)
        if prev!=round(med("wall")):
            raise ValueError("concurrent window failed closure")
        clocks[kind]=dict(wall=prev,bytes=n,parts=partition,
                          slow=max(x["wall"] for x in obs),fast=min(x["wall"] for x in obs))
        details[kind]=dict(paired,observations=group)
        metrics.update({kind+"_"+key:value for key,value in dict(
            overlap=med("wall"),serial=med("wall",group[1:5:3]),idle=med("wall",idle),
            hint=med("hint"),hint_extra=med("hint")-med("hint",idle),
            first_busy=sum(x["join_busy"] for x in obs),observed_join=med("join"),
            saved=paired["median"]["wall"],saved_ms=paired["median"]["wall"]/C,
            wins=sum(x["wall"]>0 for x in paired["pairs"]),**partition).items()})
    return dict(clocks=clocks,details=details,metrics=metrics)


def folded_hint(r):
    """No FFN probabilities or true routing in the speculative V6J command."""
    plan=r["plan"]
    rows=r["cases"]
    if (r["terminal"]!="V6J,END,cases=12,errors=0" or len(rows)!=12 or
            tuple(plan[k] for k in ("rows","cols","k","wbytes","scale_bytes","act_bytes","code_bytes"))
            !=(24,768,8,18432,96,1536,352)):
        raise ValueError("wrong folded hint fixture")
    edges=("start","act_end","setup_end","work_end","drain_end","end")
    stages=("act","setup","work","drain","rank_count","wall")
    metrics,clocks={},{}
    for ix,name in enumerate(("regular","edge","zero")):
        block=rows[4*ix:4*ix+4]
        for j,row in enumerate(block):
            st=row["stamp"]
            t=[(st[k]-st["start"])%2**32 for k in edges]
            if ((row["id"],row["fixture"],row["cold"])!=(4*ix+j,name,1)
                    or any(a>=b for a,b in zip(t,t[1:])) or t[-1]>=2**31
                    or [row[k] for k in stages]!=[b-a for a,b in zip(t,t[1:])]+[t[-1]]
                    or row["check"]["ok"]!=1):
                raise ValueError("changed V6J interval or rank")
        panel=clocks[name]={k:median(c[k] for c in block) for k in stages}
        metrics.update({f"{name}_{k}":v for k,v in panel.items()})
        metrics[name+"_min"]=min(c["wall"] for c in block)
        metrics[name+"_max"]=max(c["wall"] for c in block)
    metrics["hint_11_layers_ms"]=11*clocks["regular"]["wall"]/C
    metrics["resident_11_bytes"]=11*(plan["wbytes"]+plan["scale_bytes"])
    return dict(cases=rows,clocks=clocks,metrics=metrics,plan=plan,cal=r["cal"],
                estimator="All four calls per cold fixture. Price the regular median wall once.",
                scope="A12 preparation, W8 RSP image setup, dot, drain and top eight. No live PI, "
                      "SD, softmax, post router, or list construction inside this command.")


def qkv_reuse(r):
    """HQR includes two leading PI reads, one optional conversion and all seven commands."""
    rows=r["cases"]
    if (r["terminal"]!="HQR,END,mode=image_c,cases=14,errors=0,restored=1"
            or r["warmup_ids"]!=[0,1] or r["measured_ids"]!=list(range(2,14))
            or len(r["profiles"])!=14 or not all(v["ok"] for v in r["profiles"])
            or "".join(x["arm"] for x in rows)!="CDCDDCCDDCCDDC"
            or sum(v["bytes"] for v in r["cuts"])!=396288):
        raise ValueError("expected paired HQR matrix fixture")
    for i,x in enumerate(rows):
        if (x["id"]!=i or not x["check"]["ok"] or x["check"]["words"]!=6144
                or (x["reformat"]>0)!=(x["arm"]=="D") or x["full"]!=x["ingress"]+x["charged"]
                or x["charged"]<x["reformat"]+x["wall"] or len(x["reads"])!=2
                or [s["slab"] for s in x["slabs"]]!=list(range(7))
                or (x["full1"]-x["full0"])%2**32!=x["full"]):
            raise ValueError("HQR missing full matrix or double-counted panel")
    pairs=[(i,i+1) if rows[i]["arm"]=="C" else (i+1,i) for i in range(0,14,2)]
    measured=deltas(rows,("ingress","reformat","wall","charged","full"),pairs)
    metrics={"steady_pairs":6,"checked_words":14*6144,"PI_bytes_per_matrix":396288,
             "paired_wins":sum(x["full"]>0 for x in measured["pairs"] if x["included"])}
    for term,v in measured["median"].items():
        metrics["saved_"+term]=v
        metrics["saved_"+term+"_ms"]=v/C
    details={}
    for arm in ("C","D"):
        cases=[x for x in rows if x["arm"]==arm]
        details[arm]=dict(cases=cases)
        for term in ("ingress","reformat","charged","wall","full"):
            metrics[arm+"_"+term]=median(x[term] for x in cases[1:])
        for j in range(7):
            for term in ("wall","pi","wait","setup","tail"):
                metrics[f"{arm}_slab{j}_{term}"]=median(x["slabs"][j][term] for x in cases[1:])
    return dict(details=details,metrics=metrics,paired=measured,terminal=r["terminal"],
                plan=r["plan"],cuts=r["cuts"],profiles=r["profiles"],
                scope="Haidass Held single four-row QKV. Six wide commands and one narrow tail. "
                      "C minus D includes the two initial PI reads and conversion on D only.")


def head_sd_panel(r):
    """Price simultaneous SD at the signed strip boundary. Positive means added time."""
    rows=r["cases"]
    if (r["terminal"]!="V6HD,END,mode=image_c,cases=8,errors=0,restored=1"
            or "".join(x["arm"] for x in rows)!="csscsccs"
            or len(r["profiles"])!=8 or len(r["transport_profiles"])!=16
            or not all(p["ok"] for p in r["profiles"]+r["transport_profiles"])
            or len(r["transport"])!=16 or any(t["bad"] or t["bytes"]!=65520 for t in r["transport"])
            or not r["extent"]["ok"] or r["extent"]["lba"]!=6888736):
        raise ValueError("incomplete V6HD panel")
    def ticks(a,b):
        return (b-a)%2**32
    priced=[]
    for i,x in enumerate(rows):
        check=x["check"]
        n=8 if x["arm"]=="s" else 0
        sd=x["sd"]
        if (x["id"]!=i or x["impl"]!="p" or not check["ok"]
                or (check["argmax"],check["logit_bits"])!=(827,0x4297b2f6)
                or (x["bands"],x["cmds"],x["rows"],x["bytes"])!=(16,16,1664,1048320)
                or ticks(x["start"],x["end"])!=x["total"]
                or x["prime"]+x["body"]+x["drain"]!=x["work"]
                or sum(x[k] for k in ("prep","pi_open","pi_join","work","select","residual"))!=x["total"]
                or [s["b"] for s in x["samples"]]!=[0,1,15]):
            raise ValueError("changed V6HD strip geometry or work")
        if (sd["id"]!=i or not sd["ok"] or sd["sd_bad"] or sd["sd_guard"]
                or sd["jobs"]!=n or sd["final_head"]!=n or not 0<=sd["first_head"]<=n
                or (sd["polls"]==1)!=(sd["first_head"]==n)
                or sd["stage"]!=ticks(sd["stage_lo"],sd["stage_hi"])
                or sd["post"]!=ticks(sd["post_lo"],sd["post_hi"])
                or sd["post_to_start"]!=ticks(sd["post_hi"],x["start"])
                or sd["end_to_observed"]!=ticks(x["end"],sd["head_hi"])
                or sd["post_to_observed"]!=sd["post"]+sd["post_to_start"]+x["total"]+sd["end_to_observed"]):
            raise ValueError("missing full V6HD HEAD or changed phase boundaries")
        priced.append(dict(x,stage=sd["stage"],post=sd["post"],enter=sd["post_to_start"],
                           exit=sd["end_to_observed"],first=sd["end_to_first"],
                           poll=ticks(sd["first_lo"],sd["first_hi"]),
                           late=ticks(sd["first_hi"],sd["head_hi"]),
                           observed=sd["post_to_observed"]))
    # csscsccs. Each pair uses one real list and one zero-job list.
    pairs=((1,0),(2,3),(4,5),(7,6))
    parts=("total","work","pi_open","pi_join","select","prep","prime","body","drain",
           "residual","stage","post","enter","exit","poll","late","observed")
    contrast=deltas(priced,parts,pairs)
    metrics=dict(logits=sum(x["rows"] for x in priced),sd_bytes=4*8*111*512,
                 first_complete=sum(x["sd"]["first_complete"] for x in priced if x["arm"]=="s"),
                 observed_jobs=sum(x["sd"]["final_head"] for x in priced),pi_bytes=8*1048320,
                 steady_pairs=3)
    for name,value in contrast["median"].items():
        metrics["added_"+name]=value
    for (active,control),delta in zip(pairs,contrast["pairs"],strict=True):
        a=priced[active]
        # Conservative transfer for a complete group. The matched strip
        # delta already includes exposed PI. Never add PI to it again.
        delta["group_cost"]=a["stage"]+a["post"]+a["enter"]+a["exit"]+delta["total"]
    warm=contrast["pairs"][1:]
    metrics.update(added_total_us=metrics["added_total"]*1e6/HZ,
                   added_all_median=contrast["all_median"]["total"],
                   group_cost=median(p["group_cost"] for p in warm),
                   max_group_cost=max(p["group_cost"] for p in contrast["pairs"]),
                   warm_min=contrast["ranges"]["total"][0],warm_max=contrast["ranges"]["total"][1])
    return dict(cases=priced,details=contrast,metrics=metrics,extent=r["extent"],
                estimator="Active minus idle. First adjacent pair separated. Full HEAD is left-censored at the first sample if already complete.",
                scope="16 signed strips and one batch of eight SD jobs. Control posts zero jobs. Stage, post, transition and observed return charged separately.")


def signed_stream(r):
    """Compare signed Q6 kernels under a real successor stream, including winner selection."""
    rows=r["cases"]
    if (r["terminal"]!="V6HS,END,mode=image_c,cases=10,errors=0,restored=1"
            or "".join(x["arm"] for x in rows)!="bbbbbbbbtt"
            or "".join(x["impl"] for x in rows)!="dppdpddpdd"
            or len(r["profiles"])!=10 or len(r["transport_profiles"])!=17
            or not all(p["ok"] for p in r["profiles"]+r["transport_profiles"])
            or len(r["transport"])!=17 or any(t["bad"] for t in r["transport"])
            or sum(t["bytes"] for t in r["transport"])!=1093680):
        raise ValueError("incomplete signed Q6 stream controls")
    for i,x in enumerate(rows):
        bands=16 if i<8 else 1
        target=(827,0x4297b2f6) if i<8 else (31934,0x42317f46)
        check=x["check"]
        if (x["id"]!=i or not check["ok"] or (check["argmax"],check["logit_bits"])!=target
                or x["bands"]!=bands or x["cmds"]!=bands or x["rows"]!=(1664 if i<8 else 72)
                or x["bytes"]!=630*x["rows"] or x["setup"]<x["imem"]
                or (x["end"]-x["start"])%2**32!=x["total"]
                or x["prime"]+x["body"]+x["drain"]!=x["work"]
                or sum(x[k] for k in ("prep","pi_open","pi_join","work","select","residual"))!=x["total"]
                or [s["b"] for s in x["samples"]]!=([0,1,15] if i<8 else [0])):
            raise ValueError("invalid signed stream interval, winner or geometry")
    paired=deltas(rows,("total","work","pi_join","pi_open","select","prep","prime","body","drain","residual"),
                  PAIRS)
    details={arm:dict(cases=[x for x in rows if x["arm"]==arm]) for arm in ("b","t")}
    metrics=dict(logits=sum(x["rows"] for x in rows),steady_pairs=3,
                 transport_bytes=1093680,changed_lanes=sum(t["alias_changed"] for t in r["transport"]),
                 claim=r["init"]["claim"],all_wins=sum(x["total"]>0 for x in paired["pairs"]))
    for term,v in paired["median"].items():
        metrics["saved_"+term]=v
        metrics["saved_"+term+"_ms"]=v/C
    for arm,impl in (("b","p"),("b","d"),("t","d")):
        group=[v for v in details[arm]["cases"] if v["impl"]==impl and v["id"]>=2]
        for term in ("total","prep","work","imem","pi_open","pi_join","select"):
            metrics[f"{arm}_{impl}_{term}"]=median(x[term] for x in group)
    return dict(details=details,metrics=metrics,paired=paired,terminal=r["terminal"],
                plan=r["plan"],claim=dict(count=r["init"]["claim"]),transport=r["transport"],
                scope="Signed 16-band stream. All four adjacent d minus p pairs, first pair excluded "
                      "from steady medians. Tail measured only on d. IMEM upload outside CASE.")


def activation_panel(r):
    """V6AD brackets only. Keep the complete wall contrast separate from reusable ports."""
    cases=r["cases"]
    if (r["terminal"]!="V6AD,END,mode=image_c,cases=16,errors=0,restored=1"
            or len(cases)!=16 or r["warmup_ids"]!=[0,1,8,9]):
        raise ValueError("need both measured V6AD panels")
    metrics,details,clocks={},{},{}
    for start,shape,n in ((0,4,18944),(8,6,26880)):
        tag="dn"+str(shape)
        rows=cases[start:start+8]
        for j,(row,arm) in enumerate(zip(rows,"saassaas",strict=True)):
            if ((row["id"],row["shape"],row["arm"],row["warm"],row["bytes"],row["wr_len"])
                    !=(start+j,shape,arm,int(j>=2),n,n-1) or not row["check"]["ok"]
                    or row["wall"]!=row["offsets"]["end"] or row["join"]!=row["wait"]+row["clear"]):
                raise ValueError("wrong V6AD pairing, width or closure")
        pairs=((0,1),(3,2),(4,5),(7,6))
        paired=deltas(rows,("wall","prep","wait","clear","to_len"),pairs)
        s=[rows[i] for i,j in pairs[1:]]
        a=[rows[j] for i,j in pairs[1:]]
        def med(field):
            return median(x[field] for x in a)
        timing=dict(active=med("prep"),to_len=med("to_len"),lead=med("lead"),join=med("clear"))
        entry=median(x["offsets"]["issue_start"] for x in a)
        # Pessimistic sensitivity. Charge the entry and the entire first status
        # observation outside the donor wire, even when some can be hidden.
        extra=med("pre_poll")+median(x["wait"] if not x["join_busy"] else 0 for x in a)
        cautious=dict(timing,to_len=timing["to_len"]+entry,lead=timing["lead"]+entry,
                      join=timing["join"]+extra)
        serial=median(x["prep"] for x in s)
        clocks[tag]=dict(serial=serial,bytes=n,carry=timing,cautious=cautious)
        details[tag]=dict(paired,entry=entry,extra=extra,observed=a,serial=s)
        metrics.update({tag+"_"+k:v for k,v in dict(timing,serial=serial,
            active_busy=sum(x["join_busy"] for x in a),wait=med("wait"),
            saved_count=paired["median"]["wall"],saved_ms=paired["median"]["wall"]/C,
            wins=sum(x["wall"]>0 for x in paired["pairs"][1:])).items()})
    return dict(metrics=metrics,clocks=clocks,details=details)


def score(receipt):
    mode,r=validated(receipt)
    if mode=="tinybrain-staging":
        from .v8_stage_price import staging
        result=staging(r)
    elif mode=="tinybrain-stage-fast":
        from .v8_stage_price import staging_fast
        result=staging_fast(r)
    elif mode in ("tinybrain-answer", "tinybrain-answer-fast", "tinybrain-answer-q4", "tinybrain-answer-overlap",
                  "tinybrain-answer-serial"):
        from .v6_answer_price import answer
        result=answer(r, fast=mode=="tinybrain-answer-fast", whole_band=mode=="tinybrain-answer-q4",
                      overlap=mode=="tinybrain-answer-overlap", serial=mode=="tinybrain-answer-serial")
    elif mode=="haidass-vocab-pipeline":
        from .haidass_vocab_price import pipeline
        result=pipeline(r, PINS[mode])
    elif mode=="haidass-vocab-sum":
        from .haidass_sum_price import summed
        result=summed(r, PINS[mode])
    elif mode=="haidass-h6-window":
        from .haidass_h6_window_price import window
        result=window(r, PINS[mode])
    elif mode in ("v6-qkv-context", "v6-qkv-distribution"):
        from .v6_context_price import context
        result=context(r, distribution=mode=="v6-qkv-distribution")
    elif mode in ("v6-qkv-layer","v6-qkv-concurrent","v6-qkv-wide","v6-qkv-reduce"):
        from .v6_layer_price import layer
        result=layer(r,variant=mode.rsplit("-",1)[1])
    elif mode=="haidass-vocab-window":
        from .haidass_vocab_price import window
        result=window(r, PINS[mode])
    elif mode=="v6-qkv-owned":
        from .v6_qkv_price import owned_panel
        result=owned_panel(r)
    elif mode in ("v6-qkv-train", "v6-qkv-train-scheduled"):
        from .v6_qkv_price import panel
        result=panel(r, scheduled=mode.endswith("-scheduled"))
    elif mode=="v6-hint-landing":
        result=hint_landing(r)
    elif mode=="v6-activation-carry":
        result=activation_panel(r)
    elif mode=="haidass-qkv-reuse":
        result=qkv_reuse(r)
    elif mode=="v6-head-signed-stream":
        result=signed_stream(r)
    elif mode=="v6-head-sd":
        result=head_sd_panel(r)
    elif mode=="v6-head-pipeline":
        result=head_pipeline(r)
    elif mode=="v6-value-pipeline":
        result=value_multi_panel(r,pipeline=True)
    elif mode=="v6-value-block":
        result=value_multi_panel(r,block=True)
    elif mode=="v6-value-exact32":
        result=value_multi_panel(r,exact32=True)
    elif mode=="v6-value-exact-pair":
        result=value_multi_panel(r,exact_pair=True)
    elif mode=="v6-value-prompt":
        result=value_multi_panel(r,prompt=True)
    elif mode=="v6-router-hint":
        result=folded_hint(r)
    elif mode in ("v6-early-router","v6-router-layout"):
        result=early_router_panel(r,layout=mode=="v6-router-layout")
    elif mode in ("haidass-acc-active","haidass-prefix-row","haidass-prefix-panel"):
        result=haidass_active(r,placement=mode!="haidass-acc-active",panels=mode=="haidass-prefix-panel")
    elif mode=="haidass-acc-family":
        result=haidass_family(r)
    elif mode=="haidass-acc":
        result=haidass_panel(r)
    elif mode in ("v6-value-rsp","v6-value-a12"):
        result=rsp_value_panel(r,a12=mode=="v6-value-a12")
    elif mode in ("v6-value-multi","v6-value-decode","v6-value-ordered"):
        result=value_multi_panel(r,decode=mode=="v6-value-decode",ordered=mode=="v6-value-ordered")
    elif mode=="v6-value-q8":
        result=value_panel(r)
    elif mode=="v6-body-scale":
        result=body_scale(r)
    elif mode=="v6-prefill-pair":
        result=prefill_pair(r)
    elif mode=="v6-signed-pi":
        result=signed_pi(r)
    elif mode=="v6-scale-real":
        result=signed_panel(r)
    elif mode=="v6-bank-pi":
        result=active_panel(r)
    elif mode=="v6-head-dual":
        result=dual_panel(r)
    elif mode=="v6-consumer-stream":
        result=bank_panel(r)
    else:
        result=head_panel(r,mode=="v6-head-scales")
    return dict(evidence="MEASURED-PHYS",target=mode,rom_zhash=PINS[mode],hz=HZ,**result)


if __name__=="__main__":
    print(json.dumps(score(json.load(sys.stdin)),indent=2,allow_nan=False))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
