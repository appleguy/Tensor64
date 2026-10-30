#!/usr/bin/env python3
"""SCO-309: primary-source-grounded Ultra curriculum and scoped dev handoff.

Only original assistant-authored paraphrases; no copied publisher paragraphs.
Source snapshots are hash-bound, factual anchor excerpts must be present in
their retrieved official publications, and macro families are split *before*
examples. This is ASSISTANT primary-source review, not independent human
review, global semantic disjointness, or locked-test clearance.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct
import unicodedata
from collections import Counter, defaultdict

from lxml import html
from tokenizers import Tokenizer

from compile_short_reasoning_reference_v1 import serial_segments
from prepare_short_reasoning_arms_v1 import TOKENIZER_SHA

ROOT=pathlib.Path("/Volumes/NVM/Tensor64-Private/working/training_panel/convention_sco309_20261030")
OLD=ROOT/"UNCLEAN_healing_source_staging_20261030_v1"
NEW=ROOT/"primary_source_panel_20261030_v1"

# Source group and whole macro-family disjointness are deliberate. The
# upstream staged volcano/groundwater INNER_DEV records are NOT re-labelled.
# They remain outside this source-disjoint pilot because of broad overlap.
SOURCES=[
 dict(key="quake",role="train",macro="earth_geoscience",file=OLD/"earthquake.html",
      url="https://pubs.usgs.gov/gip/earthq1/how.html",agency="USGS",
      anchors=["a release of energy in the Earth's crust","seismic waves","a fault is a fracture"],
      facts=[
       ("What makes the ground shake during many earthquakes?","Stored energy is suddenly released in Earth's crust, producing ground vibrations.",0),
       ("What are the traveling vibrations from an earthquake called?","They are seismic waves.",1),
       ("Where do seismic waves move after an earthquake starts?","They travel outward from the earthquake source through Earth and along its surface.",1),
       ("Does every earthquake start because a volcano erupts?","No. Many destructive earthquakes happen when stressed crust breaks or slips along a fault.",0),
       ("What is a fault?","A fracture in Earth's crust where rock blocks have moved relative to each other.",2),
       ("Can earthquake waves be heard as sound?","Some vibrations may be audible, but many have frequencies too low to hear.",1),
       ("What happens after stressed rock snaps to a new position?","The sudden break generates seismic waves and shakes the ground.",1),
       ("Does seismic energy stay at the exact point where a quake begins?","No. Seismic waves carry energy away from the source.",1),
       ("How is fault movement related to an earthquake?","Sudden motion along a fault can release energy and create vibrations.",2),
       ("Is an earthquake just the sound of a rock cracking?","No. It is ground movement caused by released energy; sound is not the whole event.",0)
      ]),
 dict(key="hydro",role="train",macro="earth_water",file=NEW/"noaa-hydro.html",
      url="https://www.noaa.gov/jetstream/atmosphere/hydro",agency="NOAA",
      anchors=["the continuous circulation of water","Evaporation is the change of state","transpiration is the evaporation"],
      facts=[
       ("What is the water cycle?","It is the continuing movement of water through Earth's surface, ground, and atmosphere.",0),
       ("What does evaporation do?","It changes liquid water into water vapor.",1),
       ("Does water have to boil before it can evaporate?","No. Evaporation can happen without boiling, including from puddles and wet skin.",1),
       ("Why can evaporating sweat cool skin?","Evaporation uses energy, taking heat away from the skin.",1),
       ("What is condensation?","It is water vapor changing into liquid water, often forming droplets.",0),
       ("What is precipitation?","It is water falling from the atmosphere, for example as rain or snow.",0),
       ("How is transpiration different from evaporation off a lake?","Transpiration releases water vapor from plants, often through openings in their leaves.",2),
       ("Does evaporation create new water?","No. It changes water's physical form as water moves through the cycle.",0),
       ("Can plants return water to the air?","Yes. Plants release water vapor through transpiration.",2),
       ("What are three processes in the water cycle?","Evaporation, condensation, and precipitation are three of its processes.",0)
      ]),
 dict(key="salinity",role="train",macro="earth_water",file=NEW/"noaa-salinity.html",
      url="https://oceanservice.noaa.gov/facts/riversnotsalty.html",agency="NOAA",
      anchors=["Rain replenishes freshwater in rivers","collects all of the salt and minerals","breaking up rocks"],
      facts=[
       ("Why is the ocean salty?","Rivers and other processes bring dissolved minerals into the ocean, where salts accumulate.",1),
       ("Why are most rivers much less salty than the ocean?","Rain frequently replenishes river freshwater, while ocean water collects dissolved salts.",0),
       ("What can moving rainwater carry from rocks to the sea?","It can dissolve and transport minerals and salts.",2),
       ("Does the ocean get all its salt directly from rain?","No. Minerals carried by rivers and other natural sources contribute salt.",1),
       ("Can a river transport dissolved material you cannot see?","Yes. Rivers can carry dissolved salts and minerals toward the ocean.",1),
       ("If a mineral dissolves in river water, can it reach the sea?","Yes. Flowing rivers can transport dissolved minerals to the ocean.",1),
       ("Are ocean salts only from the latest rainfall?","No. Salts have accumulated through many natural processes over long periods.",1),
       ("Does freshwater mean a river contains absolutely no dissolved minerals?","No. Freshwater may contain dissolved minerals but is far less salty than seawater.",0),
       ("What happens to dissolved minerals carried downstream?","Some are delivered to the ocean and contribute to seawater chemistry.",1),
       ("Is a salty sea evidence that rivers carry only saltwater?","No. Freshwater rivers can carry dissolved minerals that add to ocean salt.",0)
      ]),
 dict(key="meteors",role="inner_dev",macro="space_astronomy",file=NEW/"nasa-meteors.html",
      url="https://science.nasa.gov/solar-system/meteors-meteorites/facts/",agency="NASA",
      anchors=["while they are still in space","enter Earth’s atmosphere","hits the ground"],
      facts=[
       ("What is a meteoroid?","A small natural space rock while it is still in space.",0),
       ("When does a meteoroid become a meteor?","When it enters an atmosphere and produces a bright streak.",1),
       ("What is a meteorite?","A piece of meteoroid that survives passage through the atmosphere and reaches the ground.",2),
       ("Is a meteor literally a star falling out of the sky?","No. A meteor is the visible effect of small debris entering an atmosphere.",1),
       ("Does every meteoroid become a meteorite?","No. Many burn up or break apart before reaching the ground.",2),
       ("What is the difference between a meteor and a meteorite?","A meteor is seen in the atmosphere; a meteorite has reached the ground.",2),
       ("Are meteoroids all the size of large boulders?","No. They range from tiny grains to objects similar in size to small asteroids.",0),
       ("Can a rock from a comet become a meteoroid?","Yes. Some meteoroids are fragments shed by comets.",0),
       ("What is another name for the light we call a meteor?","People often call it a shooting star, though it is not a star.",1),
       ("Where must a meteoroid be for it still to have that name?","It is called a meteoroid while it remains in space.",0)
      ]),
 dict(key="planets",role="inner_dev",macro="space_astronomy",file=NEW/"nasa-planets.html",
      url="https://science.nasa.gov/solar-system/planets/",agency="NASA",
      anchors=["Jupiter and Saturn are gas giants","Uranus and Neptune are ice giants","Jupiter is the fifth planet"],
      facts=[
       ("Which two outer planets are gas giants?","Jupiter and Saturn.",0),
       ("Which two outer planets are ice giants?","Uranus and Neptune.",1),
       ("Is Neptune classified as a gas giant like Jupiter?","No. Neptune is generally classified as an ice giant.",1),
       ("What is the largest planet in our solar system?","Jupiter.",2),
       ("Which planet is fifth from the Sun?","Jupiter.",2),
       ("Which of the giant planets has a hard solid surface to stand on?","The giant planets do not have a hard surface like a rocky planet.",0),
       ("Are Uranus and Saturn classified as the same type of giant planet?","No. Uranus is an ice giant; Saturn is a gas giant.",1),
       ("Is Jupiter a rocky terrestrial planet?","No. Jupiter is a gas giant.",0),
       ("What kind of giant planet is Saturn?","Saturn is a gas giant.",0),
       ("Do the gas giants include Uranus and Neptune in NASA's classification?","No. NASA lists Jupiter and Saturn as gas giants, Uranus and Neptune as ice giants.",1)
      ]),
 dict(key="sun",role="inner_dev",macro="space_astronomy",file=NEW/"nasa-sun.html",
      url="https://science.nasa.gov/sun/facts/",agency="NASA",
      anchors=["hydrogen is fused to form helium","The Sun doesn’t actually have a solid surface","only star in our solar system"],
      facts=[
       ("How does the Sun make much of its energy?","Nuclear fusion changes hydrogen into helium in the Sun's core.",0),
       ("Does the Sun have a solid surface like Earth?","No. It is made of hot plasma and lacks a solid surface.",1),
       ("How many stars are in our solar system?","One: the Sun.",2),
       ("Is sunlight generated by burning wood or coal?","No. The Sun's energy comes from nuclear fusion in its core.",0),
       ("What are the two main elements in the Sun?","Hydrogen and helium.",0),
       ("Is the Sun a planet?","No. The Sun is a star at the center of our solar system.",2),
       ("What keeps the planets in orbit around the Sun?","The Sun's gravity helps hold the solar system together.",2),
       ("Where is nuclear fusion happening in the Sun?","Deep inside its core.",0),
       ("Is the bright outer layer of the Sun a rocky ground?","No. The visible photosphere is part of hot gaseous plasma.",1),
       ("Do all the stars in the Milky Way belong to our solar system?","No. Our solar system has only one star, the Sun.",2)
      ]),
 dict(key="stars",role="inner_dev",macro="space_astronomy",file=NEW/"nasa-stars.html",
      url="https://science.nasa.gov/exoplanets/stars/",agency="NASA",
      anchors=["Hotter stars appear blue or white","cooler stars look orange or red","hydrogen is converted to helium"],
      facts=[
       ("What does a blue or white star's color often tell us?","It usually has a hotter surface than a reddish star.",0),
       ("What color are many relatively cool stars?","Orange or red.",1),
       ("Is a red star always hotter than a blue star?","No. Blue stars are generally hotter; red stars are cooler.",0),
       ("What element do main-sequence stars fuse into helium?","Hydrogen.",2),
       ("Why are some stars brighter to us than others?","Both their intrinsic energy output and their distance from Earth matter.",0),
       ("Do all stars have exactly the same temperature?","No. Star temperatures vary, which contributes to their colors.",0),
       ("Is the Sun part of the broad category of main-sequence stars?","Yes. The Sun is a main-sequence star.",2),
       ("What do astronomers learn from a star's color?","Its color helps indicate its surface temperature.",0),
       ("Does a star look red only because it is very hot?","No. Cooler stars often look orange or red.",1),
       ("What process powers many stable main-sequence stars?","Fusion of hydrogen into helium in their cores.",2)
      ]),
]
# Existing USGS volcano/groundwater INNER_DEV are deliberately isolated:
# broad earth_geoscience/earth_water overlap with TRAIN means they CANNOT be
# called disjoint validation. The original staging files/roles stay unchanged.


def sha(content):
    return hashlib.sha256(content).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def extract_source_text(path):
    tree=html.fromstring(path.read_bytes())
    for el in tree.xpath("//script|//style|//nav|//noscript"):
        el.drop_tree()
    return normalize(" ".join(tree.xpath("//text()")))


def write_new(p: pathlib.Path,content:bytes):
    with p.open("xb") as f:
        f.write(content)


def make_records(out:pathlib.Path, token_path:pathlib.Path):
    if out.exists():
        raise FileExistsError("output already exists")
    tok_bytes=token_path.read_bytes()
    if sha(tok_bytes)!=TOKENIZER_SHA:
        raise ValueError("mismatched student tokenizer")
    tokenizer=Tokenizer.from_file(str(token_path))
    if tokenizer.get_vocab_size()!=16384 or tokenizer.token_to_id("<|endoftext|>")!=0:
        raise ValueError("wrong native Lightning16k vocab/EOS")
    registered=[];rows=[];groups={};ids=set();all_anchors=0
    for source in SOURCES:
        p=source["file"]
        if not p.is_file() or p.is_symlink():
            raise ValueError("missing frozen primary source: "+str(p))
        flat=extract_source_text(p)
        if not flat:
            raise ValueError("empty primary source body")
        normalized_anchors=[]
        for anchor in source["anchors"]:
            a=normalize(anchor)
            if a not in flat:
                raise ValueError(f"{source['key']} source anchor absent: {anchor}")
            normalized_anchors.append(a)
            all_anchors+=1
        source_id=source["agency"].lower()+"-"+source["key"]+"-20261030"
        family=source["agency"].lower()+"-"+source["key"]+"-primary"
        if family in groups:raise ValueError("duplicate source family")
        groups[family]=(source["role"],source["macro"])
        src={"source_id":source_id,"source_group":family,"fact_cluster":source["key"]+"-concept-v1",
             "macro_family":source["macro"],"role":source["role"],"agency":source["agency"],
             "source_url":source["url"],"source_snapshot_sha256":sha(p.read_bytes()),
             "source_snapshot_bytes":p.stat().st_size,
             "original_source_file":str(p),
             "factual_anchors":source["anchors"],
             "source_type":"primary governmental webpage; text assertions only, no photos or agency marks",
             "rights_basis":"USGS/NOAA/NASA U.S. federal authored text general public domain; third-party exceptions require separate review",
             "rights_source_specific_independent_human_review":False,
             "source_text_checked_by":"assistant via locally pinned webpage and exact substring anchors"}
        registered.append(src)
        for i,(q,a,anchor_idx) in enumerate(source["facts"],1):
            if not (0<=anchor_idx<len(normalized_anchors)):
                raise ValueError("bad fact-anchor selector")
            if not q.endswith("?") or not a.endswith(".") or len(a.split())>36 or len(q.split())>26:
                raise ValueError("bad answer length/format")
            msgs=[{"role":"user","content":q},{"role":"assistant","content":a}]
            ident=f"{source['key']}-{i:03d}"
            if ident in ids:raise ValueError("duplicate record ID")
            ids.add(ident)
            tokenized=[tokenizer.encode(m["content"],add_special_tokens=False).ids for m in msgs]
            if len(tokenized[-1])>96:
                raise ValueError("assistant exceeds 96-token cap")
            ids16,mask,details=serial_segments(msgs,tokenizer,0)
            row={"id":ident,"source_id":source_id,"source_group":family,
                 "macro_family":source["macro"],"fact_cluster":src["fact_cluster"],
                 "role":source["role"],"messages":msgs,"record_type":"qa",
                 "source_snapshot_sha256":src["source_snapshot_sha256"],
                 "evidence_anchor":source["anchors"][anchor_idx],
                 "answer_sha256":sha(a.encode("utf8")),
                 "tokenizer_sha256":TOKENIZER_SHA,"assistant_tokens_raw":len(tokenized[-1]),
                 "serialized_tokens":len(ids16),"masked_assistant_tokens":sum(mask),
                 "content_review":"assistant_primary_source_anchor_checked",
                 "rights_review":"federal_text_general_policy; verify third-party attribution before distribution",
                 "global_source_disjointness_proven":False,
                 "approved_for_pilot_only":True,
                 "approved_for_production":False,"fixture_only":False}
            rows.append(row)
    # Strict macro split, never split a source or a broad science domain.
    family_roles=defaultdict(set)
    for row in rows:family_roles[row["macro_family"]].add(row["role"])
    if any(len(x)>1 for x in family_roles.values()):
        raise ValueError("broad semantic family crosses train/dev")
    if not rows or any(r["role"] not in ("train","inner_dev") for r in rows):
        raise ValueError("unsupported sample role")
    out.mkdir(parents=True,exist_ok=False)
    for split in ("train","inner_dev"):
        contents="".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in rows if r["role"]==split).encode("utf8")
        write_new(out/(split+".jsonl"),contents)
    write_new(out/"sources.jsonl",("".join(json.dumps(s,ensure_ascii=False,sort_keys=True)+"\n" for s in registered)).encode())
    report={"schema":"sco309-assistant-source-reviewed-pilot-v1",
            "label":"HOST / ASSISTANT PRIMARY SOURCE ANCHOR CHECK; SCOPED PILOT ONLY",
            "tokenizer_sha256":TOKENIZER_SHA,"source_count":len(registered),
            "primary_source_anchor_checks":all_anchors,
            "train_rows":sum(r["role"]=="train" for r in rows),
            "inner_dev_rows":sum(r["role"]=="inner_dev" for r in rows),
            "broad_families_train":sorted({r["macro_family"] for r in rows if r["role"]=="train"}),
            "broad_families_inner_dev":sorted({r["macro_family"] for r in rows if r["role"]=="inner_dev"}),
            "source_roles_stable":True,
            "source_broad_family_separation_in_this_panel":True,
            "same_source_used_across_roles":False,
            "preexisting_staged_volcano_groundwater_inner_dev_kept_out_due_to_semantic_overlap":True,
            "preexisting_staged_water_pdf_not_unconditionally_approved":True,
            "global_selection_confirmation_disjointness_verified":False,
            "legacy_locked_eval_residuals_resolved":False,
            "assistant_review_not_independent_human_fact_certification":True,
            "production_training_approved":False,
            "license_constrained_to_original_assistant_paraphrases_of_federal_text":True,
            "no_audio_images_illustrations_or_official_endorsement":True,
            "files":{p.name:{"bytes":p.stat().st_size,"sha256":sha(p.read_bytes())}
                     for p in out.iterdir() if p.is_file()}}
    write_new(out/"REVIEWED_SOURCE_PANEL.json",(json.dumps(report,indent=2,sort_keys=True)+"\n").encode())
    return report


def main():
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=pathlib.Path,required=True)
    a.add_argument("--tokenizer",type=pathlib.Path,required=True)
    args=a.parse_args()
    j=make_records(args.out,args.tokenizer)
    print(json.dumps({k:v for k,v in j.items() if k in ("source_count","primary_source_anchor_checks","train_rows","inner_dev_rows","broad_families_train","broad_families_inner_dev","production_training_approved")},indent=2))


if __name__=="__main__":
    main()
