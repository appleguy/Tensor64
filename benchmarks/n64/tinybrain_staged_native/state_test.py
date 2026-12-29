"""Read original nm streams separated by a single ### line."""
import json,sys
from pathlib import Path
from state_v8 import CARRY,FILL,B10_LINK,NAMES,solve,active,geometry,risks,h,j
from homes_g3 import fixture
from codesign.tick_e2e.imem_paging import Window


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid placement accepted")


def short():
    # A smaller geometry with two subranges. Neither is separately allocated.
    a,b,c=0x80001000,0x80001040,0x80001800
    homes=[j.Home("unit",a,64,(a,b)),j.Home("other",b,64,(a,b)),h.fixed("stack",c,16)]
    views=[j.View("head","unit",0,16),j.View("tail","unit",48,16)]
    program=j.Program("test",(Window("slot",0,1024),),(),((),)*4)
    layouts=({"unit":a,"other":b},{"unit":b,"other":a})
    def pick(choices,active=views,**kw):
        return j.select(fixture(),homes,(program,),views=active,layouts=choices,
                        pairs=[("d","head","stack",False)],sets=128,**kw)[0]
    assert pick(layouts)["homes"][0]["address"]==b
    assert pick(layouts[:1])["homes"][0]["address"]==a
    assert pick(layouts,limit=1)["bounded"]
    reject(lambda:pick(({"unit":a,"other":a},)))
    reject(lambda:pick(({"unit":c,"other":a},)))
    reject(lambda:pick(layouts,[j.View("head","unit",49,16)]))
    reject(lambda:pick(layouts,[j.View("head","missing",0,1)]))
    print("G3 linked layouts, limit, alias and view checks passed")


def original(text,d):
    names=set(NAMES)
    syms={r[-1]:(int(r[0],16),int(r[1],16)) for line in text.splitlines()
          if len(r:=line.split())==4 and r[-1] in names}
    _,(row,)=geometry(syms,d,[NAMES])
    stack,views,pairs,_=active(d)
    homes=[h.fixed(k,*syms[k]) for k in names]+[stack]
    return risks(homes,{**row,stack.name:stack.existing},views,pairs)


def main(timed,lane):
    carry,serial,early,base,moved=sys.stdin.read().split("###\n")
    for name,text,d,path in (("TBJC",carry,CARRY,"gate"),("TBJE",serial,FILL,"down"),
                             ("TBJF",early,FILL,"down")):
        hits=original(text,d)
        print(name,hits)
        assert any(field=="hot" and key.startswith(path) for field,key,_ in hits)
    doc,w=solve(timed,base)
    assert json.loads(json.dumps(doc))==json.loads((lane/"state_homes.json").read_text())
    assert [sum(n for _,_,n in r["saved"]) for r in w["analysis"]]==[4,1]
    assert original(base,B10_LINK)==w["analysis"][0]["saved"]
    assert [sum(n for _,_,n in r["spills"]) for r in w["analysis"]]==[7,4]
    assert len(w["candidates"])==16
    assert len(set(row[-1][0] for row in w["candidates"]))==1
    print("TBJK",w["score"],w["analysis"])
    if not moved.strip():
        raise ValueError("missing final linked image")
    def symbols(text):
        return {r[-1]:(int(r[0],16),int(r[1],16)) for line in text.splitlines()
                if len(r:=line.split())==4}
    after=symbols(moved)
    for r in doc["state"]:
        assert after[r["id"]]==(r["address"],r["size"]),r
    before=symbols(base)
    for name in ("hp_second","buffer","jv_step","jp_order","prompt","__boot_consoletype","scratch"):
        assert before[name]==after[name],name
    linked,w2=solve(timed,moved,orders=(tuple(reversed(NAMES)),))
    assert w["actions"]==w2["actions"] and w["landings"]==w2["landings"]
    assert w["analysis"][1]==w2["analysis"][0]
    assert all(linked[k]==doc[k] for k in ("bank","homes","pages","state_bank"))
    print("linked state and unchanged actions verified",w2["score"])


if __name__=="__main__":
    short()
    if len(sys.argv)>1:
        main(*map(Path,sys.argv[1:]))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
