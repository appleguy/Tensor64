"""Build-wide Q4S binding tests for the existing mixed program and lookahead path."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import planner_build as build
import planner_producer as producer


def check(score, scratch):
    dev = build.DEFAULT.parent
    source = dev/"linked-program.json"
    description = producer.read(dev/"description_v8.json")
    pins = producer.read(score)["zhash"]
    q,qi = pins["obj/q4_strip.bin"],pins["obj/q4i.bin"]
    assert q!=qi
    raw = producer.read(source)
    original = raw.get("program",raw)
    assert "q4s_backing" not in original
    assert producer._q4s_plan(source,{},scratch)==(
        source,original["q4s_mask"],dict(q4s_backing="q",q4s_zhash=None))
    base = producer.imem.load(source,description)
    for name,digest in (("q",q),("qi",qi)):
        with TemporaryDirectory(dir=scratch,prefix="binding-") as tmp:
            path,mask,identity = producer._q4s_plan(source,{"q4s_backing":name},Path(tmp))
            assert identity==dict(q4s_backing=name,q4s_zhash=digest)
            doc = producer.read(path)
            assert doc.get("program",doc)==dict(original,**identity)
            assert mask==original["q4s_mask"]
            bound = producer.imem.load(path,description)
            assert bound.link==base.link and bound.pages==base.pages
            if name=="qi":
                assert bound.q4s_backing==name and bound.q4s_zhash==digest
            assert producer._q4s_plan(path,{},Path(tmp))==(path,mask,identity)
    with TemporaryDirectory(dir=scratch,prefix="reject-") as tmp:
        folder = Path(tmp)
        for i,(fields,options) in enumerate((
                (dict(q4s_backing="qi"),{}),
                (dict(q4s_backing="qi",q4s_zhash=q),dict(q4s_backing="q")),
                (dict(q4s_backing="q",q4s_zhash=qi),{}),
                (dict(q4s_backing="other"),{}),
                ({},dict(q4s_backing="unknown")),
                ({},dict(q4s_backing="qi",q4s_zhash=q)),
                (dict(q4s_mask=0),dict(q4s_backing="qi")))):
            # Small wrapped programs exercise preflight without copying a catalog.
            path = folder/f"reject-{i}.json"
            path.write_text(json.dumps(dict(program={"q4s_mask":mask,**fields})))
            try:
                producer._q4s_plan(path,options,folder)
            except ValueError:
                continue
            raise AssertionError((fields,options))
    print("q and qi preserve all visits and linked ranges, rejected 7 invalid bindings")


def trial(out,name):
    """Use the real route-free plan builder with an explicit option, no guest link."""
    def select(**kwargs):
        kwargs["options"]["q4s_backing"] = name
        return producer.produce(**kwargs)
    bundle = build.produce(build.DEFAULT.parent/"tinybrain-search.json",out,producer=select,
                           ring_issue="lookahead")
    paths = producer.read(bundle)["inputs"]
    doc = producer.read(out/paths["imem-plan"])
    program = doc.get("program",doc)
    audit = producer.read(out/"search.json")
    assert program["q4s_backing"]==audit["q4s_backing"]==name
    assert program["q4s_zhash"]==audit["q4s_zhash"]
    assert audit["q4s_price_basis"]=="q" and audit["ring_issue"]=="lookahead"
    build.options(bundle)


if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
    if len(sys.argv)>3:
        trial(Path(sys.argv[3]),sys.argv[4])

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
