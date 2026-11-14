"""Command-envelope calibration from real sparse RSP DP-clock physical evidence.

The measured KeyDot/ValueDot START->END duration includes SP-DMA and RSP
stalls. It cannot be added atop Tick's nested DMA + compute services or
treated as exclusive RSP busy. This *conditional envelope profile* allocates
measured per-command wall minus other existing modeled nested service
candidates to existing per-command RSP chunk events. It leaves other nested
DMA prices intact, and preserves all graph omissions and unpriced residue.

This is a cross-resource serialization ASSUMPTION in a diagnostic model,
not a physical decomposed service price. Null-clock overhead is measured
at the run level, not per command, and is not subtracted arbitrarily.
"""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from math import ceil, floor
from pathlib import Path
import json
import re

from .inventory import Quantity
from .ingest_rsp_command_stamp import parse
from .ingest_tick_evidence import verify_physical_result

CP0_HZ=46_875_000
EXPECTED_DP_HZ=62_500_000
REFERENCE=Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt")
DEFAULT=Path("/Volumes/NVM/Tensor64-Private/working/b-7bk-rspcmd-20261112-194235/RSP_COMMAND_CANDIDATES.json")
SAMPLED_KINDS=("K","V")
PREFIX=re.compile(r"^(p\d\d\.attention\.(key|value)[0-7]\.(?:half0|execute))\.sp\.(.+)$")


def verified_command_sample(path: Path) -> tuple[dict,str,dict]:
    raw=path.read_bytes()
    doc=json.loads(raw)
    if (doc.get("schema")!="g3-rsp-command-stamp-candidate-v1" or
        doc.get("status")!="RSP_INCLUSIVE_COMMAND_DURATION_ONLY_NOT_DEVICE_EXCLUSIVE" or
        doc.get("certified") is not False or
        doc.get("rsp_exclusive_ms") is not None or
        doc.get("sp_dma_exclusive_ms") is not None or
        doc.get("pi_exclusive_ms") is not None or
        doc.get("dp_hz")!=EXPECTED_DP_HZ or
        len(doc.get("samples",[]))!=32 or
        doc.get("verification",{}).get("fully_verified") is not True):
        raise ValueError("not a verified, inclusive-only physical RSP command sample")
    physical_root=path.parent
    snap=physical_root/"rsp-command-v1"
    receipt=parse(snap/"guest_usb.log",dp_clock_hz=EXPECTED_DP_HZ,
                  result=snap/"result.json",expected_t75=REFERENCE)
    for key in ("status","samples","means_ms_inclusive","verification","dp_hz","clock","certified"):
        if receipt[key]!=doc[key]:
            raise ValueError("RSP source candidate disagrees with raw physical stamp: "+key)
    controls={}
    for name in ("rsp-off-v1","rsp-command-null-v1","rsp-command-v1"):
        r=verify_physical_result(physical_root/name/"result.json",REFERENCE)
        if not r["fully_verified"]:
            raise ValueError(f"physical control failed: {name}")
        controls[name]=r
    null=controls["rsp-command-null-v1"]["physical_wall_ms_per_token"]
    stamp=controls["rsp-command-v1"]["physical_wall_ms_per_token"]
    if abs(stamp-null)>.25:
        raise ValueError("command stamp/null perturbation exceeds 0.25-ms/token safety gate")
    # Reject unproven clock ratio; the hardware seat explicitly certified 4/3.
    # Source report flags the rate as operator supplied; this is not independent
    # calibration of the RSP clock bridge or clock counter discontinuities.
    by=defaultdict(list)
    for sample in doc["samples"]:
        if sample.get("kind") not in SAMPLED_KINDS:
            raise ValueError("unexpected sampled command class")
        by[sample["kind"]].append(sample["delta_dp24"])
    if {key:len(by[key]) for key in SAMPLED_KINDS}!={"K":16,"V":16}:
        raise ValueError("not 16 samples each")
    mean_dp={key:sum(by[key])/len(by[key]) for key in SAMPLED_KINDS}
    ticks={key:ceil(sum(by[key])*CP0_HZ/(len(by[key])*EXPECTED_DP_HZ))
           for key in SAMPLED_KINDS}
    if any(v<=0 for v in ticks.values()):
        raise ValueError("RSP command wall is not positive")
    provenance={
        "source":str(path),"sha256":sha256(raw).hexdigest(),
        "physical_rom_inputs_validated":True,
        "clock":"DPC_CLOCK 24-bit","dp_hz":EXPECTED_DP_HZ,
        "cp0_hz":CP0_HZ,"samples_by_kind":{"K":16,"V":16},
        "target_command_wall_cp0_ticks":ticks,
        "mean_dp_ticks":mean_dp,
        "measured_inclusive_ms":doc["means_ms_inclusive"],
        "control_ms":controls["rsp-off-v1"]["physical_wall_ms_per_token"],
        "null_ms":null,"stamp_ms":stamp,
        "stamp_minus_null_ms":round(stamp-null,6),
        "highest_rdram_bytes":max(r["rdram_highwater_bytes"] for r in controls.values()),
        "mean_only_16_sparse_tokens":True,
        "whole_command_includes_SP_DMA":True,
        "rsp_device_exclusive_ms":None,
        "sp_dma_device_exclusive_ms":None,
        "price_certificate_valid":False}
    return doc,sha256(raw).hexdigest(),provenance


def _allocate(total:int,weights:list[int])->list[int]:
    """Preserve measured in-situ chunk weighting while assigning exact integer ticks."""
    if total<=0 or not weights or any(x<=0 for x in weights):
        raise ValueError("bad command segment allocation")
    whole=sum(weights)
    floors=[total*w//whole for w in weights]
    left=total-sum(floors)
    # Real fractional remainders, largest first.
    remainders=sorted(range(len(weights)),key=lambda i:(-((total*weights[i])%whole),i))
    for i in remainders[:left]:floors[i]+=1
    if sum(floors)!=total:raise ValueError("command ticks not preserved")
    return floors


def apply_rsp_command_envelope(graph, existing_prices:dict, path:Path) -> tuple[dict,dict]:
    _,digest,provenance=verified_command_sample(path)
    groups=defaultdict(list)
    for e in graph.events:
        match=PREFIX.fullmatch(e.id)
        if match:
            groups[match.group(1)].append(e)
    # Reference graph contains twenty G3 passes, eight heads, two halves,
    # each split into one 16-chunk KeyDot or eight-chunk ValueDot command.
    if len(groups)!=640:
        raise ValueError(f"expected 640 expanded attention commands, got {len(groups)}")
    output=dict(existing_prices)
    counts=defaultdict(int)
    deltas=defaultdict(int)
    target_total=defaultdict(int)
    matched=defaultdict(int)
    for command,events in groups.items():
        kind="K" if ".key" in command else "V"
        chunks=sorted((e for e in events if e.operation=="rsp_attention_chunk"),
                      key=lambda e:int(e.id.rsplit("compute",1)[1]))
        expected=16 if kind=="K" else 8
        if len(chunks)!=expected or any(e.resources!=("rsp",) for e in chunks):
            raise ValueError(f"RSP command chunk geometry drift: {command}")
        outside=sum(output[e.id].value for e in events if e.operation!="rsp_attention_chunk"
                    and e.id in output)
        if any(e.service_ref is not None and e.id not in output for e in events):
            raise ValueError(f"command has other unpriced child services: {command}")
        target=provenance["target_command_wall_cp0_ticks"][kind]
        # Conditional serialized source-envelope assumption: use modeled
        # non-chunk DMA/initialization service once, not in addition to a
        # full inclusive command duration. Never assign negative busy.
        remaining=target-outside
        if remaining<=0:
            raise ValueError(f"model DMA+setup exceeds physically measured inclusive {kind} command: "
                             f"{outside}>{target}, no safe service allocation")
        weights=[output[e.id].value for e in chunks]
        partition=_allocate(remaining,weights)
        for e,ticks in zip(chunks,partition):
            output[e.id]=Quantity(
                ticks,"cp0_tick","PHYS-RSP-COMMAND-INCLUSIVE-ENVELOPE-ASSUMED",
                str(path),
                f"{kind} 16-sample mean, {target} CP0 ticks total inclusive wall; "
                f"subtract {outside} ticks nested modeled SP DMA/setup under serialized-envelope assumption",
                "Non-exclusive RSP: SP DMA and compute overlap unobserved, sampled one head/token; "
                "this allocation is a conditional replay sensitivity, not a certified service")
        old=sum(weights)
        counts[kind]+=1
        matched[kind]+=len(chunks)
        target_total[kind]+=target
        deltas[kind]+=remaining-old
    if counts!={"K":320,"V":320}:
        raise ValueError(f"incorrect physical command instances {dict(counts)}")
    overlay=provenance|{
        "source_sha256":digest,"command_instances":dict(counts),
        "replaced_existing_conditional_rsp_chunks":dict(matched),
        "newly_covered_unpriced_events":0,
        "nominal_command_envelope_delta_cp0_ticks":dict(deltas),
        "nominal_command_envelope_delta_ms":{k:round(v/46875,6) for k,v in deltas.items()},
        "method":"measured inclusive command mean minus modeled nested DMA/setup (assumed serial) "
                 "redistributed across already priced RSP chunks; NO stacking of full wall",
        "physically_exclusive_rsp_or_sp_dma_priced":False,
        "certificate_valid":False,
    }
    return output,overlay
