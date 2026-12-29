"""Replay released CPU and dependent-pipeline captures without device access."""
import argparse
import json
import struct
from pathlib import Path
from statistics import mean
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks/n64/tinybrain_staged_native"))
from q8_capture_log import verify

HZ = 46875000
ROMS = {
    "sd-probe": "a0ce8d32bf640f85db840e1ee49203229759dab45d52ecee29d6a7ff9966ef36",
    "staged-native": "f7bd0ed8d6618530f8312825a810538e241ab7b3fb192b0a48baa25c3f3f94e8",
    "staged-direct": "f32a379f70a9ea88ff73ea8089055ebd326a3278d4abb8fb10c2bd08941215f7",
    "staged-whole": "2975eda6e611c0874aa5fbc6e9bc8f061b157e6c46ad87eabb0189d214b13717",
    "staged-mixed": "22fc296027b8ea32d10e2fb62ee49a959b325f4da782d9a3c04e45a28e0fb8fb",
    "staged-mixed-direct": "22502b634db39ba99b921e3555d366d087d45f12a54a913cffd3a87102ee380f",
    "staged-mixed-trace": "d2a36792a14fdf8f53f7c15dbb91af56c7d21e355c2ab0b58c2dc5035f880f29",
    "staged-mixed-head": "25e9c68d6b5d15deaf9a3e331acefa4ab42d126fefeae729e4170005299fbfa7",
    "staged-mixed-all": "548c9e7adf79a03e883c30e91a6f9486bd147c3dba862c9360fa076d1c74834f",
    "staged-route": "564e4307849079b7743110be4fa4488d7c816c4f45d5c80b66c3b3b98661259a",
    "staged-three": "aef3f1459a99d216011c4fe7f482dc523970deb110647064c5c7e91e5c628cbc",
    "staged-resident": "ae355b7750d3aa707798bd586c02226a70c841a28c26be41296984d5c83e34da",
    "staged-resident-attention": "d9513b8bd093a6ff98d4c1a8a3855787073da58a2be10b4f43f4b5cbf6ab0e3f",
    "staged-resident-expert": "dec95f0e5f3b0bf8462d545f7768750ecc9982e106a5bd9347a5a6ca98acd648",
    "staged-resident-frequency": "efe40f8c5d7ef241dbf153e0af042e8fdd5eea1ee9df21f993e80f8da20e518d",
    "staged-resident-sigmoid": "a1a4b892bbd65e5bb2e25dc4b4e6edc9ad543fe9d6c69e07a51b4fa38bf65953",
    "live-resident": "0d1150dedf935643e6cee3d6dcc722547bb1d5bc3e9587092a9832377452a48a",
    "live-cold": "21e7b886778ad4acc8ecaebb67c757d71c2214cd78f9d17d708b6d08436b847e",
    "live-slots": "b669d564fb233967ad21eaf630b7f83057532eb4b6e417e960ca55f09820bcc4",
    "fixed-slots": "16d81098240bde190760f35541c6b9a605e442ce254d6e57f5a0189384ec7308",
    "ahead-active": "e4f8d53e96b8d262d8c1c9408381a57a721d47b0c6906cfa304b6a0a093f60c2",
    "ahead-serial": "2f187a5d282861ddda1a3a9dba6e62664aa6101270413665742d31327e7e2482",
    "down-active": "9899c03a149be98dd8311f4d60e180b49b1ad5e14ead4fe60ba14bf891675413",
    "down-serial": "d03fd37caae419767eb38e4621b7b5b85a362bbf30698327b2a135f836581f6a",
    "head-pi-active": "4ea4093d9e07f5acfe5c05b87ef0cf1f8ec7ce28929dc225560f00736ec7fc56",
    "head-pi-serial": "7adf7c84a28abf227580a7bc2a2c257ca792de680564d89d9466df8bf9bf183c",
    "joint-guest": "394294ae13177e5c2ddd18755029007803ab7a596ee8ab49a4524daf1247f67d",
    "joint-placement": "53e6f9ff1d6f76adab2e4c375c2177efad133e65f018dc8aa5b0f6afd6363604",
    "joint-homes": "05fcaf406e7ceda7d262ee84ac31f536fed4533cb160e7601f7a73a4e55c0385",
    "joint-carry": "9986795ef64f37d33e8b68eaee24882ed2442166f5142d6265783a542154e28f",
    "joint-exchange": "440a8fa3d991b438951d5d2dd4ae62c0200d8ad68bfbcd4dce566555e762f492",
    "joint-fill": "645c11af34559304e27da81ec8ecb586fd43feb11c4b25e58a5306586f346352",
    "joint-b10-fixed": "fe90f27d30923604b22c179f117e251b61191ec1877621208e7e92b3e2268971",
    "joint-b10-early": "d80cc60f5809d1b79b85321333e8d55fa2c0064d2cb978514ab12a13448a3091",
    "joint-b10-moved": "72fc806755f6cabce0a5fa760469f014de18c98719edd9704cf248fd8a1176d7",
    "cache-range": "ce93bcf2d54e32fde398025f2450fb1c56f6c336b0f70a5be46f1070d24010af",
    "cache-index": "5993c9b9d42356cd644094a7bc2f8948e704c37ac9bbea7d2e6cdeadbe987942",
    "joint-trace": "c6ee9288aa804a7793d96ac23047a239fc8357549e172ae1d032d3fedcd561ae",
    "down-pages-control": "931bedf2008710b0223a75f884350e4fb6ec0b757d6f79d21eaa116025a36613",
    "down-pages-early": "ea4b62372364bfb6568beba604a1e74afddb4dc1efc346a505e482c1344d5093",
    "down-cache-range": "1654941f540c4b708ae0a3f991be47ff032622f020fb0bf5b0a3aaa26674a566",
    "down-cache-index": "de00512d3bfa0f917b5756ff654b124fe30343a030e75773cb1b33e6bc6cd468",
    "down-cache-whole": "90ffe33dfafce71bb2a427a76d51902135572404a2d1ea2794a315912d449099",
    "down-cache-scale": "33d2b11d716b2db0df60a91c845f4f60cb7c0bea3fa916605d92cb374f9f953d",
    "strip-stock": "ba5ac531d1bb9bed3c2b440c0c8df144b06f08e2e5a033be8f883e8f908dac0b",
    "strip-strip": "e9455c51114db6799c1a384e93e70c67c2ea47dd06900e0288a87de3b9f5a1d5",
    "pages-control": "c8c98700784b45ac92746f9704e3b4066ead44c51a585aa664f97497b82139a5",
    "pages-overlap": "eef29f25974c4e5016606b31c8f5cd86e559776d67d0840dfe132197db883c68",
    "joint-attention-active": "d4295ae9f026bbd1e8839e9791a862b3bbb423eb67a1127c294f1062216712fa",
    "joint-attention-serial": "d34e990561c411dfdfced11700931f862dcb2c219196e85618b970feb3b465f6",
    "joint-address-clock-control": "7f2caa1f413686c1687e4c14425a3b01c2633b34ab7cb94d07c508a805e7bc89",
    "joint-address-clock-selected": "a90987cfe1392abf26146d9162aee9d0bd531929fafe249b185b351f20c8decb",
    "joint-ring-serial": "6ed96797d4ea19a4c6ad7a0523bb1faeb6b33cc3ef2b3e1f6c6f86a0ed55835e",
    "joint-ring-rolling": "c4d9be89eb82bb5297d494db6720439de25ffc7faa4267852cc9603a9a7dd868",
    "rolling-range": "0e535a9fa182dbc3ebbb00deb2f60e998a26d76e9bdc9d0ad6d07e415aa9cf9f",
    "rolling-scale": "9c8618a35b6db9c53a91075b722e57c58dfe35e8186608211a56096fdce2d3eb",
    "joint-decision-domain-280": "e9f8d023f29b59862c75da2ccc7db562deeb13fa4f320a5b30ab8e8531d7cffa",
    "joint-decision-domain-700": "c598703068d35f576aa5cf26b04558050365a692648f6ed74b99f83a4f4c8a0a",
    "compiled-resident": "108410cbde9104bcb12e00c92b990612e3f9a0f3a11fda5756bfb2138aefa4cc",
    "planned-resident": "046da212cfa0f44d6456cd38da54baf9fae21d681e1a384f116e8d3472ace8a5",
    "staged-pair": "165452e76cc48dfad330742ed9f00743446352bb0a066961b4b92897311684e9",
    "staged-share": "e3435b7f1ec666e46ca005ff3f9f3edec9044444048134bf5215fb86b0232083",
    "staged-use": "c4b75d9e71b5ac73522a98a728ace425b5741a810334cf48fb497f4a1b9a3b57",
    "staged-gate": "91582c69ebb405323817b113f2c309feb974d125a4da2fd205cd5c658fe9d3fb",
    "sync-weights": "7931bf67d317d81cd41eced86cff07adb7ff4975bc29b663183cfb6b3a47c0ff",
    "sync-router": "bd168501b917592fe2b770033b431591a9b0481ea58311ee409719cb20216cfa",
    "sync-direct": "b68a056515d76d10f5b24ae3d3ac4cad18d2661c561f268933695ce760512c13",
    "sync-bound": "29f4674b778d154a258995be67bebef9c70d1f3af9ea86281a2172b993df2826",
    "sync-landing": "88581189518bdccdf1efc581b3cba0d8b0eb59a96d5d59d1267bec3ccb43f482",
    "sync-lease": "70d8cf45f69466dc8119ec2292bc4eb477c7c60ba01601fdfb77548c61d4f81f",
    "sync-fold": "9093ee3473afeba87c056a3444a656217f2d884551098ee4237277738b551029",
    "sync-order": "53bb4c3e51af933fc890be2c9c6af983b5ac09d60a5d2f69d27e95773c67386e",
    "sync-pairs": "1fb1f906ed30d3e7bcc663c70c5c2ba142efe171510273ec9ae0e19b14f24284",
    "sync-profile": "732affa5ec67343e827b61d520163bb9214776ea65375fe802363342b6872d45",
    "sync-fanout": "f1cf46a0e8163604b625f3e62204c686e7eaacac4a49cb0f9186432e39804f84",
    "sync-reacquire": "c612416c2161fad1457ad0d89d9514a4bd78b90359c693263ffad7387cc59867",
    "sync-trim": "b1710040e6a8d7bfbfa87e6e584b105011fddae535f2040173a854347443db58",
    "sync-select": "1b37fe5602a27b28f99b8c599bd987db5e39b7de9d0326e074e4f938fca8674c",
    "sync-expert": "36c3b380fb93f9486f48083ec2b46cbef3ddf514ccd2c7f01b94005fdd7c5f69",
    "sync-swiglu": "f28d75d2811f8417c19ad18ee66fcfa079719b3b05be68a38fdeb204b46f2c16",
    "sync-down": "64876a66d597938fbd828fa2c59b6569da9b582c69f865b38fe7c56e9360621b",
    "sync-value": "eb6d9589dc086f7e89cb8beb3044f383b07a8bda3a698fb4db47ff170c4bd258",
    "sync-gate": "d87fe9c5994445fe7fb803eaf50afa3a113f0db36a40162dac36288d2d5df492",
    "sync-head": "bd37fa2a6ad4ef5ec09f665940e0dcccb210bcecf855af1dfdd66a6c27c6311b",
    "packed-expert-half-cache": "ed092b85a7fe4c7383c1a838449d3fa67a34844566b9977c5d5764cba7f7a80a",
    "packed-expert-cache": "11f6e893077fa03e2a120415d6023933c29e4eed7620379a916d0db5b2973786",
    "packed-expert": "0c5abb92e4be5dde1efdc4cd996dad8a68f15da8ddd7b4080ae40a4205bdfb3f",
    "packed-expert-half": "b9dab0c4ab5f03da12dc2d146eaaf550c714d29700befaa2528c2a988f8602fc",
    "packed-prepare": "7f2071153a85eb5dfc2db9e673f601a3d0125fb3f4be9f0d4df54f4eae8d9b43",
    "packed-rate": "26c223ac941f76f54336ae63f68db2914d848d3b5e7b864dbbfbcc84d7857984",
    "packed-attention-timed": "6e58794f4a740a046d6fd1acf57fc4e9c35c5f6251e3a5f8f1b06c5d5b9719f7",
    "packed-max": "e56b0046df13d2addc20eb6734ff4a11a205dc5a6b7bfe4ca22578cb2c88e08d",
    "packed-gate": "5f3ac3d176e9eb69387bc22e499fb8625ac177e058d30dbef1be0864569e7c16",
    "packed-waits": "2514f38063202da021cec3ccdd6e3ca6cf62d69a62d2179735b1bb0202474e89",
    "packed-control": "23b4f92b051bd42a775562195b25b37e590c1487cf65a01542da4d817cd86af9",
    "cpu-core": "5a32a4501055f73a9a46a89dc0a227feb7c186c55b07f78dd72549140ec570a9",
    "cpu-live": "2215f80ac5281b1c42f8beb6cb2269bacf947aa12182031ca8ff46d699b12bf3",
    "packed-cache": "66689b27b2dc84c2c7d947505b6e7b282f81a5fa28f08b280f9f77ede184428c",
    "packed-dependent": "e55414166dace4b2e7e53f80908bd909797da9b663523d585fc18f5ed6b9c66c",
}


def capture(name, *, date="20261228", capture_dir=None, idle_dir=None):
    target = "tinybrain-"+name
    root = "/Volumes/NVM/T64-build/"+target
    hw = capture_dir or f"{root}-hw-{date}"
    idle = idle_dir or f"{root}-idle-{date}"

    def read(folder, file):
        return subprocess.check_output(["fleet-ssh", "-C", folder, "mac.local", "cat", file])

    c = json.loads(read(hw, "capture.json"))
    d = json.loads(read(idle, "capture.json"))
    raw = read(hw, "usb.log")
    decoded = verify(target, raw, physical=True, rom_zhash=ROMS[name])
    if (c["target"] != target or c["rom_zhash"] != ROMS[name] or c["result"] != decoded
            or c["terminal"] != decoded["terminal"] or d["target"] != "idle"
            or d["terminal"] != "SAVE_DMA_COMPLETE,DONE" or d["result"] != {"idle": True}
            or any(x["status"] != "complete" or not x["readback_verified"] for x in (c, d))
            or not c["sram_before"] == c["sram_after"] == d["sram_before"] == d["sram_after"]):
        raise ValueError("capture, replay or handback mismatch")
    usb = subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]
    return dict(rom=c["rom_zhash"], runner=c["revision"]["runner"], usb=usb,
                inputs=[hw+"/usb.log", hw+"/capture.json", idle+"/capture.json"],
                start=c["started_utc"], idle=d["terminal"], result=decoded)



def sd_probe():
    c = capture("sd-probe", date="20261229")
    result = c["result"]
    metrics = {"passing_mask": result["passed"], "passing_phases": result["passed"].bit_count(),
               "compared_jobs": result["state"]["calls"], "recoveries": result["recoveries"]}
    rows = [("control", result["control"]),
            *((f"phase_{p['p']}", p) for p in result["phases"]),
            ("recovery", result["recovery"])]
    for name, row in rows:
        for field in ("posted", "compared", "bad", "timeout", "diff"):
            metrics[f"{name}_{field}"] = row[field]
        for rail in ("sd", "pi"):
            elapsed = row[rail] / result["hz"]
            metrics[f"{name}_{rail}_s"] = elapsed
            if row["compared"] and not (row["bad"] or row["timeout"] or row["diff"]):
                metrics[f"{name}_{rail}_MB_s"] = row["compared"] * 65536 / elapsed / 1e6
    return dict(captures={"sd_probe": c}, hz=result["hz"], metrics=metrics,
                unknown=["Phase failure mechanism", "PI/SD concurrency performance"])


def staged_native(name="staged-native"):
    c = capture(name)
    r = c["result"]
    ids = r["ids"]
    metrics = dict(prefill_id=ids["prefill"], step_input=ids["input"], step_output=ids["next"],
                   total_s=ids["total"]/HZ, setup_s=ids["setup"]/HZ, finish_s=ids["finish"]/HZ)
    arms = []
    for label, phase in zip(("init", "prefill", "step"), r["phases"], strict=True):
        rail = dict(phase["rail"])
        mix = phase.get("mix")
        if mix:
            rail["packet_wb"] = mix["wb"]
        volume = phase["sectors"]*512
        other = phase["ticks"] - sum(rail.values())
        arms.append(dict(phase=label, wall=phase["ticks"], other=other, **rail))
        landed = phase.get("direct_bytes", 0)
        m = dict(wall_s=phase["ticks"]/HZ, transactions=phase["calls"],
                 sd_bytes=volume, pi_bytes=volume, copy_bytes=phase["bytes"],
                 direct_bytes=landed, direct_calls=phase.get("direct_calls", 0),
                 sector_excess_bytes=volume-phase["bytes"]-landed, other_s=other/HZ,
                 sd_command_MBps=volume*HZ/rail["sd"]/1e6,
                 pi_observed_MBps=volume*HZ/rail["pi"]/1e6)
        m.update({k+"_s":v/HZ for k,v in rail.items()})
        if mix:
            m.update({k:v for k,v in mix.items() if k != "wb"})
            m["packed_media_bytes"] = mix["packets"]*28672
            m["packed_valid_bytes"] = mix["packets"]*28416
            m["native_media_bytes"] = volume - m["packed_media_bytes"]
            m["shared_packet_reads_avoided"] = mix["projects"]-mix["packets"]
            if x := phase.get("projection"):
                m.update({"projection_"+k:v for k,v in x.items()})
                extra = x["head_bytes"] + x["attention_bytes"] + x["down_bytes"]
                m["packed_media_bytes"] += extra
                # 307 strips with 16 B pad, final strip with 208 B,
                # 336 Q4 attention and each Q6 down band with 256 B.
                padding = x["done"]*5120 + (336*256 if x["attn"] else 0) + 256*x["d6"]
                m["packed_valid_bytes"] += extra - padding
                m["native_media_bytes"] -= extra
                m["shared_packet_reads_avoided"] += (x["ajobs"] - x["attn"] +
                                                      x["djobs"] - x["d4"] - x["d6"])
        metrics.update({label+"_"+k:v for k,v in m.items()})
    return dict(captures={name:c}, hz=HZ, metrics=metrics, arms=arms,
                unknown="Other includes CPU copies, decoder and unbracketed work. "
                        "SD command completion and PI issue to observed idle are not wire clocks.")


def operator_costs(phase):
    """Partition Count exactly. Reader and rail are inclusive annotations."""
    metrics = {}
    accounted = copied = glue = 0
    for op,w in phase["operators"].items():
        outside = w["wall"] - w["reader"]
        adapter = w["reader"] - w["rail"] - w["copy"]
        controls = w["rail"] - w["sd"] - w["pi"]
        exclusive = (outside, adapter, controls, w["copy"], w["sd"], w["pi"])
        if min(exclusive) < 0:
            raise ValueError("Overlapping operator clocks")
        accounted += sum(exclusive)
        copied += w["copy"]
        glue += adapter
        m = dict(wall_s=w["wall"]/HZ, reader_s=w["reader"]/HZ, outside_s=outside/HZ,
                 adapter_s=adapter/HZ, controls_s=controls/HZ, copy_s=w["copy"]/HZ,
                 sd_s=w["sd"]/HZ, pi_s=w["pi"]/HZ, reads=w["reads"],
                 chunks=w["chunks"], media_bytes=w["sectors"]*512)
        metrics.update({op+"_"+k:v for k,v in m.items()})
    if accounted != phase["ticks"]:
        raise ValueError("Operator partition does not close")
    metrics["copy_s"] = copied/HZ
    metrics["adapter_s"] = glue/HZ
    metrics["outside_s"] = (accounted - copied - glue - sum(phase["rail"].values()))/HZ
    return metrics


def staged_trace(name="staged-mixed-trace"):
    result = staged_native(name)
    phases = result["captures"][name]["result"]["phases"]
    for label,phase in zip(("init", "prefill", "step"), phases, strict=True):
        m = operator_costs(phase)
        result["metrics"].update({label+"_"+k:v for k,v in m.items()})
    result["unknown"] = ("Per operator: outside + adapter + controls + copy + sd + pi = wall. "
                         "Reader includes all except outside. Rest includes phase sampling and gaps. "
                         "Outside includes CPU, SP waits, dispatch and instrumentation. "
                         "Wire occupancy, SDRAM row events and true idle are unobserved.")
    return result


def staged_three(name="staged-three", *, date="20261228", capture_dir=None, idle_dir=None):
    c = capture(name, date=date, capture_dir=capture_dir, idle_dir=idle_dir)
    result = c["result"]
    ids = result["ids"]
    init, prefill, *decode = result["phases"]
    metrics = dict(prefill_id=ids["prefill"], step_count=ids["steps"],
                   stop=ids["stop"], total_s=ids["total"]/HZ,
                   setup_s=ids["setup"]/HZ, finish_s=ids["finish"]/HZ,
                   init_s=init["ticks"]/HZ, prefill_s=prefill["ticks"]/HZ)
    steps = []
    for i, phase in enumerate(decode, 1):
        costs = operator_costs(phase)
        pi_bytes = phase["sectors"]*512
        step = dict(input=phase["input"], output=phase["output"],
                    wall_s=phase["ticks"]/HZ, sd_bytes=phase.get("sd_bytes", pi_bytes),
                    pi_bytes=pi_bytes, transactions=phase["calls"],
                    copy_bytes=phase["bytes"], **costs)
        if "sd_calls" in phase:
            step.update(sd_calls=phase["sd_calls"], pi_calls=phase["calls"])
        steps.append(step)
        metrics.update({f"step{i}_{k}": v for k, v in step.items()})
    if steps:
        metrics["decode_total_s"] = sum(p["ticks"] for p in decode)/HZ
        metrics["decode_mean_s"] = metrics["decode_total_s"]/len(steps)
    decisions = [(s["input"], s["output"]) for s in steps]
    if ids["stop"] and decisions == [(31928, 21661), (21661, 25), (25, 7)]:
        metrics["matched_reference_mean_s"] = 31.799
        metrics["saved_vs_reference_mean_s"] = 31.799 - metrics["decode_mean_s"]
    if "live" in result:
        metrics.update({f"live_{key}": value for key, value in result["live"].items()})
    return dict(captures={name: c}, hz=HZ, metrics=metrics, steps=steps,
                termination="stop" if ids["stop"] else "cap",
                prefill=dict(operator_costs(prefill), wall_s=metrics["prefill_s"],
                             output=ids["prefill"]))


def compare_resident(candidate, label, *, reference="staged-resident-frequency", date="20261228"):
    baseline = staged_three(reference, date=date)
    comparison = staged_three(candidate, date=date)
    return compare_resident_scores(baseline, comparison, label)


def scored_result(score):
    return next(iter(score["captures"].values()))["result"]


def decision_signature(result):
    ids = result["ids"]
    return (ids["prefill"], ids["stop"],
            tuple(ids[f"t{i}"] for i in range(1, ids["steps"] + 1)))


def compare_resident_scores(baseline, comparison, label, *, mode_status_mask=0):
    old = scored_result(baseline)
    new = scored_result(comparison)
    phases = []
    for i, (a, b) in enumerate(zip(old["phases"], new["phases"])):
        old_cost, new_cost = operator_costs(a), operator_costs(b)
        fields = ("input", "output", "calls", "sectors", "sd_calls", "sd_bytes",
                  "copies", "bytes", "direct_bytes", "direct_calls", "mix", "projection",
                  "resident", "resident_attention", "resident_expert", "joint", "pi_bytes")
        mismatches = [key for key in fields if a.get(key) != b.get(key)]
        mismatches.extend(f"{op}.{key}" for op, values in a["operators"].items()
                          for key in ("reads", "chunks", "sectors")
                          if values[key] != b["operators"][op][key])
        phases.append(dict(phase=("init", "prefill")[i] if i < 2 else f"step{i-1}",
                           mismatches=mismatches, baseline_s=a["ticks"]/HZ,
                           delta_s=(b["ticks"]-a["ticks"])/HZ,
                           clock_delta_s={key: new_cost[key] - value
                                          for key, value in old_cost.items()
                                          if key.endswith("_s")}))
        phases[-1][label + "_s"] = b["ticks"]/HZ
        if "sigmoid" in b:
            phases[-1]["sigmoid"] = {**b["sigmoid"], "fallback_s": b["sigmoid"]["fallback"]/HZ}
    run_mismatches = [key for key in ("waves", "placement")
                      if old.get(key) != new.get(key)]
    old_state, new_state = old.get("state"), new.get("state")
    if mode_status_mask and old_state is not None and new_state is not None:
        old_state = {**old_state, "mode": old_state["mode"] & ~mode_status_mask}
        new_state = {**new_state, "mode": new_state["mode"] & ~mode_status_mask}
    if old_state != new_state:
        run_mismatches.append("state")
    matched = (decision_signature(old) == decision_signature(new)
               and len(old["phases"]) == len(new["phases"])
               and not run_mismatches
               and not any(phase["mismatches"] for phase in phases))
    return dict(baseline=baseline, phases=phases, matched=matched, run_mismatches=run_mismatches,
                **{label: comparison},
                author="tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d")


def compare_joint_strip():
    stock = staged_three("strip-stock", date="20261229")
    strip = staged_three("strip-strip", date="20261229")
    score = compare_resident_scores(stock, strip, "strip")
    baseline, candidate = map(scored_result, (stock, strip))
    for row, old, new in zip(score["phases"][1:], baseline["phases"][1:],
                             candidate["phases"][1:], strict=True):
        row["q4_project_saved_s"] = {}
        for role, prior in old["qstrip"].items():
            current = new["qstrip"][role]
            if (prior["calls"], prior["tiles"]) != (current["calls"], current["tiles"]):
                row["mismatches"].append(f"qstrip.{role}.geometry")
            row["q4_project_saved_s"][role] = (prior["ticks"] - current["ticks"]) / HZ
    score["matched"] &= not any(row["mismatches"] for row in score["phases"])
    return score


def compare_carry(*, capture_dir=None, idle_dir=None):
    fixed = "joint-guest"
    candidate = "joint-carry"
    baseline = staged_three(fixed, date="20261229")
    carry = staged_three(candidate, date="20261229", capture_dir=capture_dir, idle_dir=idle_dir)
    return compare_carry_scores(baseline, carry)


def compare_carry_scores(baseline, carry):
    old = scored_result(baseline)
    new = scored_result(carry)
    same_decisions = decision_signature(old) == decision_signature(new)
    def demand(result):
        return [(w["phase"], w["layer"], w["quota"], w["fanout"]) for w in result["waves"]]
    same_demand = demand(old) == demand(new)
    phases = []
    same_operands = ("input", "output", "calls", "sectors", "pi_bytes", "mix", "projection")
    for a, b in zip(old["phases"], new["phases"]):
        keys = ("fills", "hits", "bypass", "fill_bytes", "hit_bytes", "bypass_bytes")
        old_expert, new_expert = (phase.get("resident_expert", {}) for phase in (a, b))
        old_cost, new_cost = operator_costs(a), operator_costs(b)
        replacements = sum(
            previous != 24 and current != previous
            for wave in new["waves"] if wave["phase"] == b["i"]
            for previous, current in zip(wave["prior"], wave["next"], strict=True)
        )
        phases.append(dict(
            phase=b["i"], replacements=replacements,
            mismatch=[key for key in same_operands if a.get(key) != b.get(key)],
            delta_s=(b["ticks"]-a["ticks"])/HZ,
            sd_calls_delta=b["sd_calls"]-a["sd_calls"], sd_bytes_delta=b["sd_bytes"]-a["sd_bytes"],
            expert_delta={k: new_expert.get(k, 0)-old_expert.get(k, 0) for k in keys},
            joint_delta={k: v-a["joint"][k] for k, v in b.get("joint", {}).items() if k != "i"},
            clock_delta_s={k: new_cost[k]-v for k, v in old_cost.items() if k.endswith("_s")},
        ))
    matched = (same_decisions and same_demand and len(old["phases"]) == len(new["phases"])
               and not any(p["mismatch"] for p in phases))
    deltas = {key: carry["metrics"][key]-baseline["metrics"][key]
              for key in ("prefill_s", "decode_mean_s", "decode_total_s", "total_s") if key in carry["metrics"]
              and key in baseline["metrics"]} if matched else {}
    return dict(baseline=baseline, carry=carry, phases=phases, same_decisions=same_decisions,
                same_demand=same_demand, matched=matched, deltas=deltas)


def compare_joint_b10():
    fixed = staged_three("joint-b10-fixed", date="20261229")
    early = staged_three("joint-b10-early", date="20261229")
    comparison = compare_carry_scores(fixed, early)
    old, new = scored_result(fixed), scored_result(early)
    comparison["same_placement"] = old["placement"] == new["placement"]
    comparison["same_prefill_waves"] = [w for w in old["waves"] if w["phase"] == 1] == [
        w for w in new["waves"] if w["phase"] == 1
    ]
    for row, a, b in zip(comparison["phases"], old["phases"], new["phases"]):
        for label, phase in (("fixed", a), ("early", b)):
            row[label] = dict(wall_s=phase["ticks"]/HZ, sd_calls=phase["sd_calls"],
                              sd_bytes=phase["sd_bytes"], pi_calls=phase["calls"],
                              pi_bytes=phase["pi_bytes"], fill=phase.get("fill"))
        for op, values in a["operators"].items():
            row["mismatch"].extend(f"{op}.{key}" for key in ("reads", "chunks", "sectors")
                                   if values[key] != b["operators"][op][key])
    comparison["matched"] &= (
        comparison["same_placement"] and comparison["same_prefill_waves"]
        and not any(row["mismatch"] for row in comparison["phases"])
        and all(row["sd_calls_delta"] == row["sd_bytes_delta"] == 0
                for row in comparison["phases"][:2])
    )
    if not comparison["matched"]:
        comparison["deltas"] = {}
    comparison["fixed"] = comparison.pop("baseline")
    comparison["early"] = comparison.pop("carry")
    return comparison


def compare_joint_fill():
    serial = staged_three("joint-exchange", date="20261229")
    early = staged_three("joint-fill", date="20261229")
    fixed = staged_three("joint-guest", date="20261229")
    pair = compare_resident_scores(serial, early, "early")
    pair["serial"] = pair.pop("baseline")
    pair["fixed"] = fixed
    pair["vs_fixed"] = {}
    for label, score in (("serial", serial), ("early", early)):
        comparison = compare_carry_scores(fixed, score)
        del comparison["baseline"], comparison["carry"]
        pair["vs_fixed"][label] = comparison
    for phase, a, b in zip(pair["phases"], scored_result(serial)["phases"],
                           scored_result(early)["phases"]):
        for label, row in (("serial", a), ("early", b)):
            phase[label + "_fill"] = row.get("fill")
            phase[label + "_traffic"] = dict(sd_calls=row["sd_calls"], sd_bytes=row["sd_bytes"],
                                             pi_calls=row["calls"], pi_bytes=row["pi_bytes"])
    pair["deltas"] = {
        key: early["metrics"][key] - serial["metrics"][key]
        for key in ("prefill_s", "decode_mean_s", "decode_total_s", "total_s")
        if key in early["metrics"] and key in serial["metrics"]
    } if pair["matched"] else {}
    return pair


def compare_joint_attention():
    serial = staged_three("joint-attention-serial", date="20261229")
    active = staged_three("joint-attention-active", date="20261229")
    # Image C n64_pi.sv puts the last arm's FIFO low-water mark in FAST[4:0].
    fifo_mask = 0x1f
    pair = compare_resident_scores(serial, active, "active", mode_status_mask=fifo_mask)
    pair["serial"] = pair.pop("baseline")
    pair["mode_readback"] = {}
    for arm, score in (("serial", serial), ("active", active)):
        raw = scored_result(score)["state"]["mode"]
        pair["mode_readback"][arm] = dict(
            raw=raw, control=raw & ~fifo_mask, fifo_min_halfwords=raw & fifo_mask)
    for phase, a, b in zip(pair["phases"], scored_result(serial)["phases"],
                           scored_result(active)["phases"]):
        phase["serial_atpi"] = a.get("atpi")
        phase["active_atpi"] = b.get("atpi")
        if "atpi" in a and "atpi" in b:
            phase["atpi_wait_delta_s"] = (b["atpi"]["wait"] - a["atpi"]["wait"])/HZ
            phase["atpi_span_delta_s"] = (b["atpi"]["span"] - a["atpi"]["span"])/HZ
    pair["deltas"] = {
        key: active["metrics"][key] - serial["metrics"][key]
        for key in ("prefill_s", "decode_mean_s", "decode_total_s", "total_s")
        if key in serial["metrics"] and key in active["metrics"]
    } if pair["matched"] else {}
    return pair


def compare_joint_pages(*, down=False):
    names = ("down-pages-control", "down-pages-early") if down else ("pages-control", "pages-overlap")
    control, early = (staged_three(name, date="20261229") for name in names)
    pair = compare_resident_scores(control, early, "early", mode_status_mask=0x1f)
    a, b = scored_result(control), scored_result(early)
    for row, old, new in zip(pair["phases"][1:], a["phases"][1:], b["phases"][1:]):
        if down and old["pages"] != new["pages"]:
            row["mismatches"].append("gate/up page schedule")
            pair["matched"] = False
        field = "dpage" if down else "pages"
        serial, overlap = old[field], new[field]
        keys = ("a", "b", "q4", "q6") if down else ("a", "b")
        if (any(serial[key] != overlap[key] for key in keys)
                or serial["after"] != overlap["before"]):
            row["mismatches"].append("page sequence counts")
            pair["matched"] = False
        row.update(control_pages=serial, early_pages=overlap)
    if pair["matched"]:
        pair["deltas"] = {
            key: early["metrics"][key] - control["metrics"][key]
            for key in ("prefill_s", "decode_mean_s", "decode_total_s", "total_s")
            if key in control["metrics"] and key in early["metrics"]
        }
    return pair


def compare_joint_cache(*, down=False, scale=False):
    if scale:
        baseline, comparison = "down-cache-whole", "down-cache-scale"
    elif down:
        baseline, comparison = "down-cache-range", "down-cache-index"
    else:
        baseline, comparison = "cache-range", "cache-index"
    ranged = staged_three(baseline, date="20261229")
    indexed = staged_three(comparison, date="20261229")
    pair = compare_resident_scores(ranged, indexed, "scale" if scale else "indexed", mode_status_mask=0x1f)
    old_phases = scored_result(ranged)["phases"]
    new_phases = scored_result(indexed)["phases"]
    for row, old, new in zip(pair["phases"], old_phases, new_phases):
        if down or scale:
            for schedule in ("pages", "dpage"):
                if old.get(schedule) != new.get(schedule):
                    row["mismatches"].append(schedule)
                    pair["matched"] = False
        bins = []
        for a, b in zip(old["dcache"], new["dcache"], strict=True):
            if any(a[key] != b[key] for key in ("slot", "calls", "bytes")):
                row["mismatches"].append(f'dcache.{a["slot"]}.demand')
                pair["matched"] = False
            bins.append(dict(slot=a["slot"], calls=a["calls"], bytes=a["bytes"],
                             indexed_calls=b["indexed"], range_s=a["ticks"]/HZ,
                             index_s=b["ticks"]/HZ, saved_s=(a["ticks"]-b["ticks"])/HZ))
        if scale:
            for a, b in zip(old["scale"], new["scale"], strict=True):
                entry = bins[a["slot"]]
                if any(a[key] != b[key] for key in a if key != "visits"):
                    row["mismatches"].append(f'scale.{entry["slot"]}.predecessors')
                    pair["matched"] = False
                entry.update(whole_visits=a["visits"], scale_visits=b["visits"])
            for entry in bins:
                entry["whole_s"] = entry.pop("range_s")
                entry["scale_s"] = entry.pop("index_s")
        saved = sum(entry["saved_s"] for entry in bins)
        row.update(cache=bins, cache_saved_s=saved,
                   outside_cache_delta_s=row["delta_s"] + saved)
    if pair["matched"]:
        pair["deltas"] = {
            key: indexed["metrics"][key] - ranged["metrics"][key]
            for key in ("prefill_s", "decode_mean_s", "decode_total_s", "total_s")
            if key in ranged["metrics"] and key in indexed["metrics"]
        }
    return pair


def compare_joint_address():
    control = staged_three("joint-address-clock-control", date="20261229")
    selected = staged_three("joint-address-clock-selected", date="20261229")
    pair = compare_resident_scores(control, selected, "selected", mode_status_mask=0x1f)
    old, new = map(scored_result, (control, selected))
    for row, a, b in zip(pair["phases"][1:], old["phases"][1:], new["phases"][1:]):
        for key, value in a["atpi"].items():
            if key not in ("wait", "span") and b["atpi"][key] != value:
                row["mismatches"].append(f"atpi.{key}")
        row["atpi_delta_s"] = {key: (b["atpi"][key] - a["atpi"][key]) / HZ
                               for key in ("wait", "span")}
    pair["matched"] &= not any(row["mismatches"] for row in pair["phases"])
    pair["deltas"] = {key: selected["metrics"][key] - control["metrics"][key]
                      for key in ("prefill_s", "decode_mean_s", "decode_total_s", "total_s")
                      if key in selected["metrics"] and key in control["metrics"]} if pair["matched"] else {}
    return pair


def compare_joint_ring():
    serial = staged_three("joint-ring-serial", date="20261229")
    rolling = staged_three("joint-ring-rolling", date="20261229")
    return compare_ring_scores(serial, rolling, "rolling")


def compare_joint_ring_step5r2():
    baseline = staged_three("joint-ring-rolling", date="20261229")
    root = "/Volumes/NVM/T64-build/tinybrain-joint-ring-rolling-step5r2"
    step5r2 = staged_three("joint-ring-rolling",
                           capture_dir=f"{root}-hw-20261229",
                           idle_dir=f"{root}-idle-20261229")
    return compare_ring_scores(baseline, step5r2, "step5r2", same_policy=True)


def compare_rolling_cache():
    baseline = staged_three("rolling-range", date="20261229")
    scale = staged_three("rolling-scale", date="20261229")
    pair = compare_ring_scores(baseline, scale, "scale", same_policy=True)
    old, new = map(scored_result, (baseline, scale))
    for row, a, b in zip(pair["phases"], old["phases"], new["phases"], strict=True):
        bins = []
        for control, selected in zip(a["dcache"], b["dcache"], strict=True):
            slot = control["slot"]
            if any(control[key] != selected[key] for key in ("slot", "calls", "bytes")):
                row["mismatches"].append(f"dcache.{slot}.demand")
            visits = {}
            if slot < 2:
                prior, current = a["scale"][slot], b["scale"][slot]
                if any(prior[key] != current[key] for key in prior if key != "visits"):
                    row["mismatches"].append(f"scale.{slot}.history")
                visits = {"range_visits": prior["visits"], "scale_visits": current["visits"]}
            bins.append(dict(slot=slot, calls=control["calls"], bytes=control["bytes"],
                             range_s=control["ticks"]/HZ, scale_s=selected["ticks"]/HZ,
                             saved_s=(control["ticks"]-selected["ticks"])/HZ, **visits))
        saved = sum(entry["saved_s"] for entry in bins)
        row.update(cache=bins, cache_saved_s=saved, outside_cache_delta_s=row["delta_s"] + saved)
    pair["matched"] &= not any(row["mismatches"] for row in pair["phases"])
    if not pair["matched"]:
        pair["deltas"] = {}
    return pair


def compare_decision_offsets():
    def score_offset(suffix):
        root = f"/Volumes/NVM/T64-build/tinybrain-decision-domain-{suffix}"
        return staged_three(f"joint-decision-domain-{suffix}",
                            capture_dir=f"{root}-hw-20261229",
                            idle_dir=f"{root}-idle-20261229")

    baseline = score_offset("700")
    selected = score_offset("280")
    pair = compare_ring_scores(baseline, selected, "selected", same_policy=True)
    old, new = map(scored_result, (baseline, selected))
    for row, a, b in zip(pair["phases"], old["phases"], new["phases"], strict=True):
        for section, clocks in (("atpi", {"wait", "span"}), ("xpi", set()),
                                ("scale", set()), ("dcache", {"ticks"}),
                                ("singleton", {"select", "wait", "refresh"})):
            prior, current = a.get(section, []), b.get(section, [])
            if isinstance(prior, dict):
                prior, current = [prior], [current]
            if [{k: v for k, v in item.items() if k not in clocks} for item in prior] != [
                {k: v for k, v in item.items() if k not in clocks} for item in current
            ]:
                row["mismatches"].append(section)
        if "atpi" in a:
            row["attention_pi_delta_s"] = {
                key: (b["atpi"][key] - a["atpi"][key])/HZ for key in ("wait", "span")
            }
    for key in ("open", "close", "posted", "head", "joined", "singletons", "bytes", "wraps"):
        if old["session"][key] != new["session"][key]:
            pair["run_mismatches"].append(f"session.{key}")
    pair["matched"] &= not pair["run_mismatches"] and not any(row["mismatches"] for row in pair["phases"])
    if not pair["matched"]:
        pair["deltas"] = {}
    return pair


def compare_ring_scores(baseline, candidate, label, *, same_policy=False):
    pair = compare_resident_scores(baseline, candidate, label, mode_status_mask=0x1f)
    old, new = map(scored_result, (baseline, candidate))
    fixed = ("sessions", "posted", "ready", "pi", "use", "release", "bytes", "wraps", "session_lengths")
    if same_policy:
        fixed += ("ahead",)
    for row, a, b in zip(pair["phases"][1:], old["phases"][1:], new["phases"][1:]):
        for key in fixed:
            if a["ring"][key] != b["ring"][key]:
                row["mismatches"].append(f"ring.{key}")
        row["ring_delta_s"] = {key: (b["ring"][key] - a["ring"][key]) / HZ
                               for key in ("setup", "publish", "wait", "close", "settle")}
        row["rail_delta_s"] = {key: (b["rail"][key] - value) / HZ for key, value in a["rail"].items()}
    pair["matched"] &= not any(row["mismatches"] for row in pair["phases"])
    pair["deltas"] = {key: candidate["metrics"][key] - baseline["metrics"][key]
                      for key in ("prefill_s", "decode_mean_s", "decode_total_s", "total_s")
                      if key in candidate["metrics"] and key in baseline["metrics"]} if pair["matched"] else {}
    return pair


def compare_joint_trace():
    sys.path.insert(0, str(ROOT))
    from codesign.event_sim.v8_joint_trace_attribution import phase_ledger, score_receipt

    baseline = staged_three("joint-attention-active", date="20261229")
    traced = staged_three("joint-trace", date="20261229")
    pair = compare_resident_scores(baseline, traced, "traced", mode_status_mask=0x1f)
    pair["trace"] = score_receipt(scored_result(traced))
    pair["baseline_phase_ledger"] = [
        phase_ledger(phase) for phase in scored_result(baseline)["phases"]
    ]
    pair["comparison_scope"] = (
        "TBJA captured on earlier Image C; TBJT uses guarded 76e37241. "
        "Timing deltas include the guest and gateware changes. The probe is not subtracted."
    )
    return pair


def compare_native(whole=False, *, mixed=False):
    if mixed and whole:
        raise ValueError("Separate packet policy from native span size")
    direct = staged_native("staged-mixed-direct" if mixed else
                           "staged-whole" if whole else "staged-direct")
    original = staged_native("staged-mixed" if mixed else
                             "staged-direct" if whole else "staged-native")
    result = direct["metrics"]
    base = original["metrics"]
    if any(base[k] != result[k] for k in ("prefill_id", "step_input", "step_output")):
        raise ValueError("Staged token mismatch, report each run separately")
    for name, a, b in zip(("init", "prefill", "step"), original["arms"], direct["arms"], strict=True):
        prefix = name+"_"
        fixed = ("sd_bytes", "pi_bytes", "sector_excess_bytes",
                 "copy_bytes" if whole else "transactions")
        if mixed:
            fixed += ("exec", "batches", "packets", "projects", "drains")
        if any(base[prefix+k] != result[prefix+k] for k in fixed):
            raise ValueError("Unmatched staged traffic, report each run separately")
        saved = base[prefix+"copy_bytes"] - result[prefix+"copy_bytes"]
        if saved != result[prefix+"direct_bytes"] - base[prefix+"direct_bytes"]:
            raise ValueError("Unaccounted staged copies")
        result[prefix+"transactions_removed"] = base[prefix+"transactions"]-result[prefix+"transactions"]
        result[prefix+"copy_bytes_removed"] = saved
        result[prefix+"baseline_s"] = a["wall"]/HZ
        for key in a.keys() - {"phase"}:
            result[prefix+key+"_saved_s"] = (a[key]-b[key])/HZ
    for k in ("setup", "finish", "total"):
        result[k+"_saved_s"] = base[k+"_s"] - result[k+"_s"]
    direct["captures"].update(original["captures"])
    direct["baseline"] = original["arms"]
    direct["unknown"] += " Matched aggregate traffic and IDs do not establish identical internal routes."
    return direct


def staged_gate():
    c = capture("staged-gate")
    r = c["result"]
    s, p, u = r["sd"], r["pi"], r["use"]
    edges = dict(setup_prepare=s["setup"], sd_init=s["init"], config=s["config"],
                 select=s["select"], sd_read=s["ready"], cache=s["cache"],
                 mode_entry=p["issue"], launch=p["post"], poll=p["idle"],
                 ack=p["join"], restore=u["restore"], release=u["release"],
                 checks=u["check"], project=u["project"], drain=u["drain"],
                 verify=u["verify"])
    parts = {}
    previous = 0
    for phase, tick in edges.items():
        parts[phase] = tick-previous
        previous = tick
    lower, upper = p["last"]-p["post"], p["idle"]-p["issue"]
    if min(parts.values()) <= 0 or sum(parts.values()) != u["verify"]:
        raise ValueError("TBLP phase accounting")
    metrics = dict(parts, wall=u["verify"], through_drain=u["drain"],
                   sd_bytes=28672, pi_bytes=28416, sd_select_read=s["ready"]-s["config"],
                   pi_issue_idle=upper, pi_busy_lower=lower, polls=p["polls"],
                   pi_MBps_low=28416*HZ/upper/1e6, sd_read_MBps=28672*HZ/parts["sd_read"]/1e6,
                   sd_pi=parts["sd_read"]+upper,
                   priced_plus_preflight=parts["setup_prepare"]+parts["sd_read"]+
                   parts["cache"]+upper+parts["project"]+parts["drain"])
    if lower:
        metrics["pi_MBps_high"] = 28416*HZ/lower/1e6
    return dict(captures={"staged-gate": c}, hz=HZ, metrics=metrics,
                arms=[dict(wall=u["verify"], phases=parts)],
                unknown=["DAT and PI wire edges", "SP occupancy", "setup preflight vs prepare",
                         "USB reporting and independent idle outside the timed window"])


def list_arm(row, previous):
    r, u, b = row["run"], row["use"], row["bus"]
    # HEAD after other work is a late observation. Only the actual poll
    # interval counts as exposed wait. Service envelopes are non-additive.
    parts = dict(cache=r["cache"]-r["start"], arm=r["arm"]-r["cache"],
                 descriptor=r["publish"]-r["arm"], publish=r["posted"]-r["publish"],
                 tune=r["issue"]-r["enter"], launch=r["post"]-r["issue"],
                 pi_wait=r["idle"]-r["post"], ack=r["join"]-r["idle"],
                 restore=r["boot"]-r["join"], head_wait=u["head"]-u["observe"],
                 project=u["project"]-u["before"], drain=u["drain"]-u["project"])
    wall = u["end"]-r["start"]
    parts["gaps"] = wall-sum(parts.values())
    if min(parts.values()) < 0:
        raise ValueError("overlapping foreground work")
    return dict(**parts, wall=wall, prefill=r["start"]-previous,
                list_to_head=u["head"]-r["posted"], head_reads=b["reads"],
                first_busy=int(bool(b["first"] & 0x8000)),
                pi_lower=r["last"]-r["post"], pi_upper=r["idle"]-r["issue"],
                through_joins=max(u["head"], r["join"])-r["posted"],
                post_through_use=u["end"]-r["posted"], stop=u["stop"]-u["end"],
                settle=u["settled"]-u["stop"], audit=u["checked"]-u["settled"],
                inclusive=u["checked"]-r["start"], cycle=u["checked"]-previous)


def staged_list(name):
    c = capture(name)
    result = c["result"]
    media = result["media"]
    previous = media["setup"]
    arms = []
    for row in result["runs"]:
        arms.append(list_arm(row, previous))
        previous = row["use"]["checked"]
    metrics = dict(sd_bytes=28672, pi_bytes=28416, setup=media["setup"],
                   finish=media["finish"], release_checks=media["finish"]-previous)
    for key in arms[0]:
        a, b, c2, d = [arm[key] for arm in arms]
        metrics["base_"+key] = (a+d)/2
        metrics["changed_"+key] = (b+c2)/2
        metrics["saved_"+key] = (a+d-b-c2)/2
    for label in ("base", "changed"):
        for edge, bound in (("upper", "low"), ("lower", "high")):
            duration = metrics[label+"_pi_"+edge]
            if duration:
                metrics[label+"_pi_MBps_"+bound] = 28416*HZ/duration/1e6
    return dict(captures={name:c}, hz=HZ, metrics=metrics, arms=arms,
                unknown=["wire overlap", "HEAD before first poll", "SP and SDRAM busy cycles",
                         "control dispatch within phase brackets", "post-terminal USB time"])


def pair_arm(row, previous):
    r, g, u = row["run"], row["gate"], row["up"]
    gs, gp, us, up = g["sd"], g["pi"], u["sd"], u["pi"]
    # Only active polls go in the foreground sum. HEAD age can contain
    # an entire gate transfer and projection on the earlier-use path.
    parts = dict(cache=r["cache"]-r["start"], arm=r["arm"]-r["cache"],
                 descriptor=gs["publish"]-r["arm"], drain=r["drain"]-up["project"])
    spans = {}
    for label, s, p in (("gate_",gs,gp), ("up_",us,up)):
        for key, v in dict(publish=s["posted"]-s["publish"], head_wait=s["head"]-s["observe"],
                           tune=p["issue"]-p["enter"], launch=p["post"]-p["issue"],
                           pi_wait=p["idle"]-p["post"], ack=p["join"]-p["idle"],
                           restore=p["boot"]-p["join"], project=p["project"]-p["before"]).items():
            parts[label+key] = v
        spans[label+"pi_lower"] = p["last"]-p["post"]
        spans[label+"pi_upper"] = p["idle"]-p["issue"]
        spans[label+"first_busy"] = int(bool(s["raw"] & 0x8000))
        spans[label+"head_age"] = s["head"]-s["posted"]
        spans[label+"head_reads"] = s["reads"]
    wall = r["drain"]-r["start"]
    parts["gaps"] = wall-sum(parts.values())
    if min(parts.values()) < 0:
        raise ValueError("overlapping gate/up phases")
    turn = max(us["head"],gp["project"])-us["posted"]
    tail = r["drain"]-up["enter"]
    return dict(**parts, **spans, wall=wall, turn=turn, tail=tail,
                priced=spans["gate_head_age"]+turn+tail,
                post_through_use=r["drain"]-gs["posted"], stop=r["stop"]-r["drain"],
                settle=r["settled"]-r["stop"], audit=r["checked"]-r["settled"],
                inclusive=r["checked"]-r["start"], prefill=r["start"]-previous,
                cycle=r["checked"]-previous)


def staged_pair():
    c = capture("staged-pair")
    result = c["result"]
    media = result["media"]
    previous = media["setup"]
    arms = []
    for row in result["runs"]:
        arms.append(pair_arm(row, previous))
        previous = row["run"]["checked"]
    metrics = dict(sd_bytes=57344, pi_bytes=56832, setup=media["setup"],
                   finish=media["finish"], release_checks=media["finish"]-previous)
    for key in arms[0]:
        a, b, c2, d = [arm[key] for arm in arms]
        metrics["base_"+key] = (a+d)/2
        metrics["changed_"+key] = (b+c2)/2
        metrics["saved_"+key] = (a+d-b-c2)/2
    return dict(captures={"staged-pair":c}, hz=HZ, metrics=metrics, arms=arms,
                unknown=["DAT edges", "PI wire completion", "HEAD before first poll",
                         "SP and SDRAM active cycles", "USB handback time"])


def cpu():
    inputs = {k: capture("cpu-"+k) for k in ("core", "live")}
    ops = {k: r for c in inputs.values() for k, r in c["result"]["operations"].items()}
    metrics = {k+"_"+stat: r[stat] for k, r in ops.items()
               for stat in ("cold", "minimum", "median", "maximum")}
    for name, parts in (("route", ["dots", "top4"]), ("grouped", ["qk", "softmax", "av"])):
        metrics[name+"_minus_split"] = ops[name]["median"]-sum(ops[k]["median"] for k in parts)
    return dict(captures=inputs, hz=HZ, metrics=metrics)


def account(run):
    # Each Count tick is charged once to a foreground phase. The interval
    # between first and last PI sample is a separate, overlapping observation.
    bands = run["bands"]
    parts = dict(cache=0, launch=0, poll=0, ack=0, project=0, release=0,
                 drain=run["end"]-run["drain"])
    cpu = run.get("cpu")
    if cpu:
        parts.update(gate_prep=cpu["ready"]-cpu["begin"], gather_swiglu=cpu["done"]-cpu["act"],
                     down_prep=cpu["down"]-cpu["done"])
    waits = []
    for i, b in enumerate(bands):
        ready = bands[i-1]["release"] if i and run["pipe"] else b["first"]
        if cpu and run["pipe"] and i in (0,16):
            ready = cpu["ready"] if not i else cpu["down"]
        parts["cache"] += b["issue"]-b["prep"]
        parts["launch"] += b["first"]-b["issue"]
        parts["poll"] += b["idle"]-ready
        parts["ack"] += b["join"]-b["idle"]
        parts["project"] += b["leave"]-b["enter"]
        parts["release"] += b["release"]-b["leave"]
        waits.append(dict(blocked=b["idle"]-ready, busy_after_release=max(0, b["last"]-ready),
                          issue_to_idle=b["idle"]-b["issue"], busy_lower=b["last"]-b["post"],
                          unresolved=b["idle"]-b["last"]+b["post"]-b["issue"]))
    parts["other"] = run["end"]-sum(parts.values())
    if min(parts.values()) < 0:
        raise ValueError("overlapping foreground attribution")
    return dict(foreground=parts, waits=waits, wall=run["end"], fill=bands[0]["join"],
                follow_poll=sum(w["blocked"] for w in waits[1:]),
                busy_lower=sum(w["busy_lower"] for w in waits),
                issue_upper=sum(w["issue_to_idle"] for w in waits),
                post_project_busy=sum(w["busy_after_release"] > 0 for w in waits[1:]))


def compare(runs, control, change):
    arms = [account(r) for r in runs]
    metrics = dict(bytes_per_arm=sum(b["n"] for b in runs[0]["bands"]))
    for label, ids in ((control, (0, 3)), (change, (1, 2))):
        for key in ("wall", "fill", "follow_poll", "busy_lower", "issue_upper", "post_project_busy"):
            metrics[label+"_"+key] = mean(arms[i][key] for i in ids)
        for key in arms[0]["foreground"]:
            metrics[label+"_"+key] = mean(arms[i]["foreground"][key] for i in ids)
    for key in ("wall", "fill", "follow_poll", *arms[0]["foreground"]):
        metrics["saved_"+key] = metrics[control+"_"+key]-metrics[change+"_"+key]
    for base, variant in ((0, 1), (3, 2)):
        metrics[f"saved_wall_{base}_{variant}"] = arms[base]["wall"]-arms[variant]["wall"]
    return arms, metrics


def synchronous(name):
    c = capture(name)
    runs = c["result"]["runs"]
    arms, metrics = compare(runs, "padded", "valid")
    del metrics["bytes_per_arm"]
    groups = {"sync-head": {"full": (0,7), "tail": (7,8)},
              "sync-gate": {"gate": (0,8), "up": (8,16)},
              "sync-down": {"first": (0,1), "later": (1,12)}}[name]
    for arm, run in zip(arms,runs,strict=True):
        f = arm["foreground"]
        f["prepare"] = run["ready"]
        f["other"] -= f["prepare"]
        bands = run["bands"]
        if f["other"] < 0 or sum(f.values()) != run["end"]:
            raise ValueError("synchronous accounting")
        arm["bands"] = [dict(
            n=b["n"], cache=b["issue"]-b["prep"], post_to_idle=b["idle"]-b["post"],
            busy_lower=b["last"]-b["post"], issue_upper=b["idle"]-b["issue"],
            project=b["leave"]-b["enter"], release=b["release"]-b["leave"],
            callback_to_release=b["release"]-b["prep"]) for b in bands]
        arm["totals"] = dict(prepare=f["prepare"], other=f["other"],
                             bytes=sum(b["n"] for b in bands),
                             post_to_idle=sum(b["post_to_idle"] for b in arm["bands"]))
        for key,(lo,hi) in groups.items():
            for phase in arm["bands"][0]:
                arm["totals"][key+"_"+phase] = sum(b[phase] for b in arm["bands"][lo:hi])
    for key in arms[0]["totals"]:
        for label,ids in (("padded",(0,3)), ("valid",(1,2))):
            metrics[label+"_"+key] = mean(arms[i]["totals"][key] for i in ids)
        metrics["saved_"+key] = metrics["padded_"+key]-metrics["valid_"+key]
    metrics["saved_lines"] = metrics["saved_bytes"]//16
    metrics["saved_pi_low"] = metrics["padded_busy_lower"]-metrics["valid_issue_upper"]
    metrics["saved_pi_high"] = metrics["padded_issue_upper"]-metrics["valid_busy_lower"]
    return dict(captures={name:c}, hz=HZ, arms=arms, metrics=metrics,
                unknown=["PI wire edge inside bracket", "lookup vs other dispatch",
                         "SP work vs CPU reduction and DMA stalls", "RDRAM arbitration and idle"])


def sync_value():
    c = capture("sync-value")
    runs = c["result"]["runs"]
    arms = []
    for run in runs:
        a = account(run)
        f = a["foreground"]
        f["prepare"] = run["ready"]
        f["other"] -= f["prepare"]
        if f["other"] < 0 or sum(f.values()) != a["wall"]:
            raise ValueError("value foreground accounting")
        bands = run["bands"]
        a.pop("post_project_busy")
        a.update(pi_bytes=sum(b["n"] for b in bands),
                 post_to_idle=sum(b["idle"]-b["post"] for b in bands),
                 first_project=bands[0]["leave"]-bands[0]["enter"])
        a["later_project_mean"] = (f["project"]-a["first_project"])/3
        arms.append(a)
    metrics = {key:mean(a["foreground"][key] for a in arms) for key in arms[0]["foreground"]}
    for key in ("wall","busy_lower","issue_upper","pi_bytes","post_to_idle","first_project",
                "later_project_mean"):
        metrics[key] = mean(a[key] for a in arms)
    metrics.update(min_wall=min(a["wall"] for a in arms), max_wall=max(a["wall"] for a in arms))
    return dict(captures={"sync-value":c}, hz=HZ, arms=arms, metrics=metrics,
                unknown=["PI wire edge inside bracket", "lookup vs other dispatch",
                         "SP work vs CPU reduction and DMA stalls", "RDRAM arbitration and idle"])


def swiglu():
    c = capture("sync-swiglu")
    samples = c["result"]["runs"]
    rows, metrics = [], {}
    for r in samples:
        # Probe includes activation on success. On fallback it precedes
        # the same reader loop as the CPU arm. Split once, never count twice.
        fallback = r["rsp"] and r["i"]>=2
        parts = dict(reject=r["probe"] if fallback else 0,
                     activation=r["act"]-(r["probe"] if fallback else 0),
                     prepare=r["ready"]-r["act"], project=r["project"]-r["ready"],
                     drain=r["end"]-r["project"])
        if min(parts.values())<0 or sum(parts.values())!=r["end"]:
            raise ValueError("SwiGLU accounting")
        rows.append(dict(**parts, ready=r["ready"], wall=r["end"], **r["stages"]))
    for i,case in enumerate(("q4","q6","fallback_q4","fallback_q6")):
        block = rows[i*4:i*4+4]
        for key in block[0]:
            cpu = mean(block[j][key] for j in (0,3))
            rsp = mean(block[j][key] for j in (1,2))
            if key in samples[i*4]["stages"]:
                if i<2:
                    metrics[case+"_rsp_"+key] = rsp
                continue
            metrics[case+"_cpu_"+key] = cpu
            metrics[case+"_rsp_"+key] = rsp
            metrics[case+"_saved_"+key] = cpu-rsp
        for a,b in ((0,1),(3,2)):
            metrics[f"{case}_saved_{a}_{b}"] = block[a]["wall"]-block[b]["wall"]
        for key in ("adiff","ddiff","amax","dmax"):
            v = samples[i*4+1][key]
            metrics[case+"_"+key] = struct.unpack(">f",struct.pack(">I",v))[0] if key.endswith("max") else v
    return dict(captures={"sync-swiglu":c}, hz=HZ, arms=rows, metrics=metrics,
                unknown=["launch to observed halt vs SP busy", "reload inside down projection",
                         "PI contention absent", "model frequency of rejection and quality effect"])


def sync_expert():
    c = capture("sync-expert")
    runs = c["result"]["runs"]
    arms,metrics = expert_panel(runs)
    return dict(captures={"sync-expert":c}, hz=HZ, arms=arms, metrics=metrics,
                unknown=EXPERT_UNKNOWN)


EXPERT_UNKNOWN = ["PI wire edge", "SP wait and image loads inside activation and projection",
                  "lookup and dispatch split", "RDRAM arbitration", "model quality"]


def expert_panel(runs):
    """One transport choice in CPU, RSP, RSP, CPU order."""
    arms, metrics = compare(runs,"cpu","rsp")
    for arm,run in zip(arms,runs,strict=True):
        a, bands, f = run["activation"], run["bands"], arm["foreground"]
        extra = dict(prepare=run["ready"], gate_drain=a["gate_end"]-a["gate_drain"],
                     activation=a["activated"]-a["act"], down_prepare=a["down"]-a["activated"])
        f["other"] -= sum(extra.values())
        f.update(extra)
        if min(f.values())<0 or sum(f.values())!=arm["wall"]:
            raise ValueError("selected expert attribution")
        details = dict(**extra, other=f["other"], first_down=bands[16]["leave"]-bands[16]["enter"],
                       through_gate=a["gate_end"], act_to_ready=a["down"]-a["act"],
                       after_ready=run["end"]-a["down"], post_to_idle=sum(b["idle"]-b["post"] for b in bands))
        for name,group in (("gate",bands[:8]),("up",bands[8:16]),("down",bands[16:])):
            for key,start,stop in (("project","enter","leave"), ("cache","prep","issue"),
                                   ("post_to_idle","post","idle")):
                details[name+"_"+key] = sum(b[stop]-b[start] for b in group)
        arm["details"] = details
        arm.pop("post_project_busy")
    for label,ids in (("cpu",(0,3)),("rsp",(1,2))):
        del metrics[label+"_post_project_busy"]
        for key in arms[0]["details"]:
            metrics[label+"_"+key] = mean(arms[i]["details"][key] for i in ids)
    for key in arms[0]["details"]:
        metrics["saved_"+key] = metrics["cpu_"+key]-metrics["rsp_"+key]
    metrics["valid_bytes"] = 16*28416+12*26880
    metrics["changed_outputs"] = runs[1]["activation"]["diff"]
    metrics["max_abs"] = struct.unpack(">f",struct.pack(">I",runs[1]["activation"]["peak"]))[0]
    return arms, metrics


def expert_cross(name):
    c = capture(name)
    runs = c["result"]["runs"]
    selective = name=="sync-select"
    labels = ("full","selective") if selective else ("padded","valid")
    cells, metrics = {}, {}
    arms = [None]*8
    for label,ids in zip(labels,((0,2,5,7),(1,3,4,6)),strict=True):
        panel,stats = expert_panel([runs[i] for i in ids])
        cells[label] = stats
        for i,arm in zip(ids,panel,strict=True):
            bands = runs[i]["bands"]
            arm["lines"] = ([28416//16]+[48]*15+[16]*12 if runs[i].get("selective")
                            else [b["n"]//16 for b in bands])
            arm["cache_fees"] = [b["issue"]-b["prep"] for b in bands]
            arms[i] = arm
        metrics[label+"_bytes"] = stats["bytes_per_arm"]
        metrics[label+"_lines"] = sum(panel[0]["lines"])
        metrics[label+"_activation_policy_saved_wall"] = stats["saved_wall"]
        for policy in ("cpu","rsp"):
            for field in ("wall","cache","post_to_idle","busy_lower","issue_upper",
                          "activation","project","poll","act_to_ready"):
                key = policy+"_"+field
                metrics[label+"_"+key] = stats[key]
    base, change = labels
    for key,val in cells[base].items():
        if key.startswith(("cpu_","rsp_")):
            metrics[key+"_saved"] = val-cells[change][key]
    for i,j in ((0,1),(7,6),(2,3),(5,4),(0,3),(7,4)):
        metrics[f"saved_wall_{i}_{j}"] = arms[i]["wall"]-arms[j]["wall"]
    metrics.update(saved_bytes=metrics[base+"_bytes"]-metrics[change+"_bytes"],
                   saved_lines=metrics[base+"_lines"]-metrics[change+"_lines"],
                   combined_saved_wall=cells[base]["cpu_wall"]-cells[change]["rsp_wall"],
                   changed_outputs=cells[base]["changed_outputs"], max_abs=cells[base]["max_abs"])
    for policy in ("cpu","rsp"):
        metrics[policy+"_pi_saved_low"] = cells[base][policy+"_busy_lower"]-cells[change][policy+"_issue_upper"]
        metrics[policy+"_pi_saved_high"] = cells[base][policy+"_issue_upper"]-cells[change][policy+"_busy_lower"]
    return dict(captures={name:c}, hz=HZ, arms=arms, cells=cells, metrics=metrics,
                unknown=EXPERT_UNKNOWN)


def fanout_arm(run):
    calls = run["calls"]
    position = run.get("position_major",False)
    paired = run.get("paired",False)
    first,second = (calls[:16],calls[16:]) if position else (calls[::2],calls[1::2])
    mid = run["finish"]-run["begin"]
    transfers = [u["pi"] for u in calls if u["pi"] is not None]
    fees = [p["issue"]-p["prep"] for p in transfers]
    lines = [48 if run["selective"] and p["j"] not in (0,16) else p["n"]//16
             for p in transfers]
    parts = dict(first_prepare=run["one"],second_prepare=run["ready"]-run["one"],
                 writer=0 if position else mid,drain=run["end"]-run["drain"],
                 cache=sum(fees), launch=sum(p["first"]-p["issue"] for p in transfers),
                 poll=sum(p["idle"]-p["first"] for p in transfers),
                 ack=sum(p["join"]-p["idle"] for p in transfers),
                 first_project=sum(c["leave"]-c["enter"] for c in first),
                 second_project=sum(c["leave"]-c["enter"] for c in second),
                 release=sum(c["release"]-c["leave"] for c in calls))
    if "position_major" in run:
        parts["mid_drain"] = mid if position else 0
    if "folds" in run:
        parts["drain"] = run["drained"]-run["drain"]
        parts["activation"] = sum(f["end"]-f["begin"] for f in run["folds"])
    parts["other"] = run["end"]-sum(parts.values())
    wall = run["end"]
    if "window" in run:
        w = run["window"]
        wall = w["total"]
        parts.update(arm=w["arm"],restore=w["restore"],
                     boundary=wall-run["end"]-w["arm"]-w["restore"])
    if min(parts.values())<0:
        raise ValueError("fanout foreground overlap")
    bounds = [dict(j=p["j"],lower=p["last"]-p["post"],upper=p["idle"]-p["issue"],
                   wait=p["idle"]-p["first"]) for p in transfers]
    up = 8 if position else 2 if paired else 16
    middle = next(i for i,p in enumerate(transfers) if p["j"]==up)
    stats = dict(**parts,wall=wall,reads=len(transfers),projects=len(calls),
                 lines=sum(lines),pi_bytes=sum(p["n"] for p in transfers),
                 lower=sum(p["lower"] for p in bounds),upper=sum(p["upper"] for p in bounds),
                 post_to_idle=sum(p["idle"]-p["post"] for p in transfers),
                 first_cache=fees[0],first_up_cache=fees[middle],
                 remaining_cache=sum(fees)-fees[0]-fees[middle],
                 first_up_join=transfers[middle]["join"]-transfers[middle]["prep"],
                 first_up_through_release=calls[up+int(not position)]["release"]-transfers[middle]["prep"])
    details = {}
    if "folds" in run:
        folds = run["folds"]
        stats.update(gate_live_bytes=2*4*folds[0]["n"],activated_bytes=2*4*512,
                     fold_batches=len(folds),first_activated=folds[0]["end"],
                     all_activated=folds[-1]["end"])
        details["folds"] = [dict(row=f["row"],count=f["end"]-f["begin"],
                                 ready=f["end"]) for f in folds]
    if "position_major" in run:
        stats.update(drains=1+int(position),all_drain=parts["drain"]+parts["mid_drain"])
        details["up_entries"] = [dict(j=j,cache=calls[j]["pi"]["issue"]-calls[j]["pi"]["prep"],
                                      join=calls[j]["pi"]["join"]-calls[j]["pi"]["prep"])
                                 for j in ([8,24] if position else [16])]
    if "paired" in run:
        gaps = []
        for i in range(8):
            g,u = (4*i,4*i+2) if paired else (2*i,2*i+16)
            gaps.append(dict(row=i*64,gate=g,up=u,
                             issue_gap=calls[u]["pi"]["issue"]-calls[g]["pi"]["issue"],
                             release_gap=calls[u]["enter"]-calls[g+1]["release"]))
        details["pairs"] = gaps
        for key in ("issue_gap","release_gap"):
            values = [p[key] for p in gaps]
            stats[key+"_mean"] = mean(values)
            stats[key+"_max"] = max(values)
    return dict(wall=wall,foreground=parts,stats=stats,cache_fees=fees,
                addressed_lines=lines,bounds=bounds,**details)


def landing_arm(run):
    """Separate active polling from time away doing useful work on the previous band."""
    bands = run["bands"]
    parts = dict(first_prepare=run["one"], second_prepare=run["ready"]-run["one"],
                 drain=run["end"]-run["drain"],lookup=0,cache=0,launch=0,poll=0,ack=0,
                 first_project=0,second_project=0,release=0,activation=0)
    bounds = []
    for j,b in enumerate(bands):
        p = b["pi"]
        parts["lookup"] += p["prep"]-p["lookup"]
        parts["cache"] += p["issue"]-p["prep"]
        parts["launch"] += p["first"]-p["issue"]
        parts["poll"] += p["idle"]-p["resume"]
        parts["ack"] += p["join"]-p["idle"]
        parts["first_project"] += b["b"]-b["a"]
        parts["second_project"] += b["d"]-b["c"]
        parts["release"] += b["release"]-b["d"]
        parts["activation"] += b["end"]-b["begin"]
        intervals = []
        if j and run["early"]:
            prev = bands[j-1]
            intervals = [(prev["a"],prev["b"]),(prev["c"],prev["d"])]
            if prev["end"]:
                intervals.append((prev["begin"],prev["end"]))

        def covered(stop):
            return sum(max(0,min(stop,hi)-max(lo,p["post"])) for lo,hi in intervals)

        bounds.append(dict(j=j,lower=p["last"]-p["post"],upper=p["idle"]-p["issue"],
                           post_to_idle=p["idle"]-p["post"],unknown_edge=p["idle"]-p["last"],
                           busy_on_return=int(p["last"]>=p["resume"]),
                           overlap_low=covered(p["last"]),overlap_high=covered(p["idle"]),
                           wait=p["idle"]-p["resume"],cache=p["issue"]-p["prep"],
                           lines=48 if run["selective"] and j>=2 else p["n"]//16))
    parts["other"] = run["end"]-sum(parts.values())
    if min(parts.values())<0:
        raise ValueError("landing foreground overlap")
    stats = dict(**parts,wall=run["end"],reads=len(bands),projects=2*len(bands),
                 pi_bytes=sum(b["pi"]["n"] for b in bands),slots=1+run["early"],
                 first_fill=bands[0]["pi"]["join"]-run["ready"],
                 first_poll=bounds[0]["wait"],later_poll=parts["poll"]-bounds[0]["wait"],
                 last_tail=run["end"]-bands[-1]["pi"]["join"],
                 first_two_cache=sum(p["cache"] for p in bounds[:2]),
                 reuse_cache=sum(p["cache"] for p in bounds[2:]),
                 first_ready=bands[1]["end"],all_ready=bands[-1]["end"])
    for key in ("lower","upper","post_to_idle","unknown_edge","busy_on_return",
                "overlap_low","overlap_high","lines"):
        stats[key] = sum(p[key] for p in bounds)
    return dict(wall=run["end"],foreground=parts,stats=stats,bounds=bounds)


def bound_arm(run):
    ops,drains = run["ops"],run["drains"]
    parts = dict(prepare=run["prepare"],bind=run["bind"]-run["prepare"],
                 validate_to_first_copy=ops[0]["copy"]-run["bind"],
                 copy_writeback=sum(o["ready"]-o["copy"] for o in ops),
                 project=sum(o["leave"]-o["enter"] for o in ops),
                 release=sum(o["release"]-o["leave"] for o in ops),
                 drain=sum(d["halt"]-d["begin"] for d in drains),
                 down_boundary=sum(d["down"]-d["halt"] for d in drains))
    parts["other"] = run["end"]-sum(parts.values())
    if min(parts.values())<0:
        raise ValueError("bound foreground overlap")
    stats = dict(**parts,wall=run["end"],execute=run["end"]-run["bind"],
                 without_copy=run["end"]-parts["copy_writeback"],
                 prepares=1,projects=len(ops),drains=len(drains),pi_bytes=0,
                 sd_bytes=0,copy_bytes=0 if run.get("direct") else len(ops)*28672,lookups=run["checks"])
    if "direct" in run:
        stats["acquire"] = parts.pop("copy_writeback")
        parts["acquire"] = stats["acquire"]
        del stats["copy_writeback"],stats["without_copy"]
    return dict(wall=run["end"],foreground=parts,stats=stats)


def router_arm(run):
    parts = dict(route=run["route"],project=run["project"]-run["route"],
                 drain=run["end"]-run["project"])
    if min(parts.values())<0 or sum(run["sp"].values())>parts["route"]:
        raise ValueError("router brackets overlap")
    stats = dict(**parts,wall=run["end"],pi_bytes=0,sd_bytes=0,
                 **{"router_"+k:v for k,v in run["sp"].items()})
    return dict(wall=run["end"],foreground=parts,stats=stats)


def fanout(name):
    c = capture(name)
    account_arm = landing_arm if name in ("sync-landing","sync-lease") else fanout_arm
    if name in ("sync-bound","sync-direct","sync-weights"):
        account_arm = bound_arm
    if name=="sync-router":
        account_arm = router_arm
    arms = [account_arm(r) for r in c["result"]["runs"]]
    metrics = {}
    for key in arms[0]["stats"]:
        for label,ids in (("base",(0,3)),("variant",(1,2))):
            metrics[label+"_"+key] = mean(arms[i]["stats"][key] for i in ids)
        metrics["saved_"+key] = metrics["base_"+key]-metrics["variant_"+key]
    for a,b in ((0,1),(3,2)):
        metrics[f"saved_wall_{a}_{b}"] = arms[a]["wall"]-arms[b]["wall"]
    if name=="sync-router":
        pack=c["result"]["pack"]
        metrics.update(pack_once=pack["count"],source_bytes=pack["source"],packed_bytes=pack["packed"],
                       saved_first=metrics["saved_wall"]-pack["count"])
        if metrics["saved_wall"]>0:
            metrics["break_even_uses"]=pack["count"]/metrics["saved_wall"]
        return dict(captures={name:c},hz=HZ,arms=arms,metrics=metrics,
                    unknown=["SP active cycles within wait", "cache and bus contention",
                             "selection, softmax and live router error outside fixture"])
    if name in ("sync-bound","sync-direct","sync-weights"):
        return dict(captures={name:c},hz=HZ,arms=arms,metrics=metrics,
                    unknown=["SP vs CPU time inside projection", "cache and bus contention",
                             "down arithmetic, route selection and transport outside fixture"])
    metrics["pi_saved_low"] = metrics["base_lower"]-metrics["variant_upper"]
    metrics["pi_saved_high"] = metrics["base_upper"]-metrics["variant_lower"]
    return dict(captures={name:c},hz=HZ,arms=arms,metrics=metrics,
                unknown=["PI wire edges", "SP vs CPU time inside projection",
                         "lookup and dispatch split", "RDRAM contention and idle",
                         "application writer behavior and route frequency"])


def pipeline():
    c = capture("packed-dependent")
    arms, metrics = compare(c["result"]["runs"], "serial", "pipe")
    metrics["rows_per_arm"] = 384
    return dict(captures={"dependent": c}, hz=HZ, arms=arms, metrics=metrics)


def cache():
    c = capture("packed-cache")
    runs = c["result"]["runs"]
    arms, metrics = compare(runs, "full", "selective")
    metrics["rows_per_arm"] = 7 * 104 + 72
    reuse = runs[0]["bands"][2:]
    metrics["full_reuse_lines"] = sum(b["n"]//16 for b in reuse)
    metrics["selective_reuse_lines"] = sum(b["n"]//1680 for b in reuse)
    for arm, run in zip(arms, runs, strict=True):
        fees = [r["issue"]-r["prep"] for r in run["bands"]]
        arm.update(acquire_cache=sum(fees[:2]), reuse_cache=sum(fees[2:]),
                   full_length_reuse=mean(fees[2:-1]), tail_reuse=fees[-1])
    for key in ("acquire_cache", "reuse_cache", "full_length_reuse", "tail_reuse"):
        metrics["full_"+key] = mean(arms[i][key] for i in (0, 3))
        metrics["selective_"+key] = mean(arms[i][key] for i in (1, 2))
        metrics["saved_"+key] = metrics["full_"+key]-metrics["selective_"+key]
    return dict(captures={"cache": c}, hz=HZ, arms=arms, metrics=metrics)


def expert_events(arm, run):
    bands, waits = run["bands"], arm["waits"]
    # Order is gate8, up8, down12, next gate0. First down has no
    # intermediate sample during SwiGLU. Retain that uncertainty alone.
    groups = dict(gate=(0,8), up=(8,16), down=(16,28), next_gate=(28,29),
                  down_first=(16,17), down_rest=(17,28))
    stats = {}
    for name, (start,stop) in groups.items():
        block, service = bands[start:stop], waits[start:stop]
        stats[name] = dict(valid=sum(b["n"] for b in block),
                           project=sum(b["leave"]-b["enter"] for b in block),
                           exposed=sum(w["blocked"] for w in service),
                           lower=sum(w["busy_lower"] for w in service),
                           upper=sum(w["issue_to_idle"] for w in service),
                           uncertain=sum(w["unresolved"] for w in service),
                           busy_at_poll=sum(w["busy_after_release"]>0 for w in service))
    stats["other_28"] = {k:sum(stats[name][k] for name in ("gate","up","down_rest","next_gate"))
                         for k in stats["gate"]}
    arm["stages"] = stats
    arm["gaps"] = [b["issue"]-a["join"] for a,b in zip(bands,bands[1:])]
    arm["join_gaps"] = sum(arm["gaps"])
    arm["consumer"] = sum(arm["foreground"][k] for k in
                          ("gate_prep","gather_swiglu","down_prep","project","release","drain"))
    if (min(arm["gaps"]) < 0 or
            sum(w["blocked"] for w in waits) != arm["foreground"]["poll"] or
            stats["other_28"]["upper"]+stats["down_first"]["upper"] != arm["issue_upper"]):
        raise ValueError("expert PI timeline")


def cache_events(arm, run):
    # Slot 0 and 1 see a full acquire even on the selective arm. Each
    # later lease touches only incoming CPU metadata on the selective arm.
    classes = {"acquire":[], "reuse768":[], "reuse512":[]}
    lines = 0
    for i, b in enumerate(run["bands"]):
        if i<2:
            label = "acquire"
        elif 16<=i<28:
            label = "reuse512"
        else:
            label = "reuse768"
        classes[label].append(b["issue"]-b["prep"])
        lines += ({28416:48, 18944:32, 26880:16}[b["n"]]
                  if i>=2 and run["selective"] else b["n"]//16)
    if sum(map(sum,classes.values())) != arm["foreground"]["cache"]:
        raise ValueError("expert cache accounting")
    arm["cache_events"] = classes
    arm["lines"] = lines


def control(name="control"):
    c = capture("packed-"+name)
    expert = name.startswith("expert")
    selective = expert and name.endswith("-cache")
    base, change = ("boot", "control") if name=="control" else ("control", "pwd4")
    runs = c["result"]["runs"]
    arms = []
    for run in runs:
        a = account(run)
        if expert:
            expert_events(a, run)
        if selective:
            cache_events(a, run)
        w = run["window"]
        a.update(arm=w["arm"], restore=w["restore"], paid=w["total"],
                 window_other=w["total"]-w["arm"]-w["restore"]-a["wall"])
        arms.append(a)
    first, second = ("_full","_selective") if selective else ("_serial","_pipe")
    groups = {base+first:(0,7), base+second:(1,6), change+second:(2,5), change+first:(3,4)}
    size = sum(b["n"] for b in runs[0]["bands"])
    metrics = dict(bytes_per_arm=size, rows_per_arm=1856 if expert else 800)
    for group, ids in groups.items():
        for key in ("arm", "restore", "paid", "window_other", "wall", "fill", "follow_poll",
                    "busy_lower", "issue_upper", "post_project_busy"):
            metrics[group+"_"+key] = mean(arms[i][key] for i in ids)
        for key in arms[0]["foreground"]:
            metrics[group+"_"+key] = mean(arms[i]["foreground"][key] for i in ids)
        for field in ("paid", "busy_lower", "issue_upper"):
            metrics[group+"_"+field+"_MBps"] = size*HZ/1e6/metrics[group+"_"+field]
        if expert:
            for key in ("consumer","join_gaps"):
                metrics[group+"_"+key] = mean(arms[i][key] for i in ids)
            for stage, values in arms[0]["stages"].items():
                prefix = group+"_"+stage+"_"
                for key in values:
                    metrics[prefix+key] = mean(arms[i]["stages"][stage][key] for i in ids)
                if stage=="other_28":
                    for key in ("lower","upper"):
                        metrics[prefix+key+"_MBps"] = values["valid"]*HZ/1e6/metrics[prefix+key]
        if selective:
            metrics[group+"_lines"] = arms[ids[0]]["lines"]
            for label in arms[0]["cache_events"]:
                samples = [x for i in ids for x in arms[i]["cache_events"][label]]
                for stat,fn in (("mean",mean),("min",min),("max",max)):
                    metrics[f"{group}_{label}_{stat}"] = fn(samples)
    comparison = "_reuse" if selective else "_overlap"
    for label, a, b in ((first[1:]+"_profile", base+first, change+first),
                        (second[1:]+"_profile", base+second, change+second),
                        (base+comparison, base+first, base+second),
                        (change+comparison, change+first, change+second)):
        for key in ("paid", "wall", "arm", "restore", "window_other", *arms[0]["foreground"]):
            metrics[label+"_saved_"+key] = metrics[a+"_"+key]-metrics[b+"_"+key]
        for i, j in zip(groups[a], groups[b], strict=True):
            metrics[f"saved_paid_{i}_{j}"] = arms[i]["paid"]-arms[j]["paid"]
    result = dict(captures={name: c}, hz=HZ, arms=arms, metrics=metrics)
    if expert:
        result["unknown"] = ["PI completion within observation intervals, especially first down",
                             "SP vector, DMA and CPU wait split inside projection", "RDRAM stalls and idle"]
    return result


def waits():
    c = capture("packed-waits")
    names = ("gate_up", "value_a12_0", "value_a12_1", "down_q4", "down_half",
             "down_fixed", "value_a8_0", "value_a8_1", "head128_half", "head128_fixed",
             "head104_fixed", "tail72_half", "strip104_fixed", "strip72_half",
             "head104_half", "strip104_half", "tail72_fixed", "strip72_fixed")
    cases, metrics = {}, {}
    for name, row in zip(names, c["result"]["cases"], strict=True):
        samples = row["waits"]
        control = (row["t1"]+row["t4"])/2
        measured = (row["t2"]+row["t3"])/2
        r = {key: mean(s[key] for s in samples) for key in samples[0] if key not in ("id", "k")}
        r.update(control=control, measured=measured, delta=measured-control,
                 longest_any=max(s["max"] for s in samples),
                 longest_after_fold=max(s["next"] for s in samples),
                 other=measured-r["sum"]-r["fold"]-r["dsum"]-r["ready"],
                 prior_fold=r["fold"]-r["final"])
        cases[name] = r
        metrics.update({name+"_"+key: val for key, val in r.items()})
    return dict(captures={"waits": c}, hz=HZ, cases=cases, metrics=metrics)


def gate(prepare=False):
    c = capture("packed-prepare" if prepare else "packed-gate")
    arms = []
    for r in c["result"]["runs"]:
        parts = r["parts"]
        charges = dict(cache=r["ready"]-r["prep"], launch=0, poll=0, ack=0,
                       project=0, release=0, drain=r["end"]-r["drain"])
        if prepare:
            act = r["activation"]
            charges["activation"] = act["done"]-act["begin"]
        for i, b in enumerate(parts):
            ready = parts[0]["release"] if i and r["mode"] == 3 else b["first"]
            if prepare and not i and act["early"]:
                ready = act["done"]
            charges["launch"] += b["first"]-b["issue"]
            charges["poll"] += b["idle"]-ready
            charges["ack"] += b["join"]-b["idle"]
            charges["project"] += b["leave"]-b["enter"]
            charges["release"] += b["release"]-b["leave"]
        charges["other"] = r["end"]-sum(charges.values())
        if min(charges.values()) < 0:
            raise ValueError("TBGE negative account")
        a = parts[0]
        arms.append(dict(**charges, wall=r["end"], first_project=a["leave"]-a["enter"],
                         busy_lower=sum(b["last"]-b["post"] for b in parts),
                         issue_upper=sum(b["idle"]-b["issue"] for b in parts),
                         pi_span=parts[-1]["join"]-a["issue"],
                         join_to_reissue=parts[1]["issue"]-a["join"] if r["mode"] else 0,
                         busy_after_gate=int(r["mode"] == 3 and parts[1]["last"] >= a["release"])))
        if prepare:
            arms[-1].update(gate_poll=a["idle"]-(act["done"] if act["early"] else a["first"]),
                            up_poll=parts[1]["idle"]-a["release"],
                            busy_after_activation=int(act["early"] and a["last"] >= act["done"]),
                            gate_to_join=a["join"]-a["issue"])
    if prepare:
        metrics = dict(valid_bytes=56832, separate_sectors=112)
        for key in arms[0]:
            before, during = [mean(arms[i][key] for i in pair) for pair in ((0,3),(1,2))]
            metrics["before_"+key] = before
            metrics["during_"+key] = during
            metrics["saved_"+key] = before-during
        for i,j in ((0,1),(3,2)):
            metrics[f"saved_wall_{i}_{j}"] = arms[i]["wall"]-arms[j]["wall"]
        return dict(captures={"prepare":c}, hz=HZ, arms=arms, metrics=metrics)
    modes = ("paired", "back_to_back", "serial", "early")
    metrics = dict(valid_bytes=56832, paired_sectors=111, separate_sectors=112)
    for i, mode in enumerate(modes):
        for key in arms[0]:
            metrics[mode+"_"+key] = mean(arms[j][key] for j in (i, 7-i))
    for a, b in ((1, 0), (2, 0), (3, 0), (2, 3)):
        label = modes[a]+"_minus_"+modes[b]
        for key in arms[0]:
            metrics[label+"_"+key] = metrics[modes[a]+"_"+key]-metrics[modes[b]+"_"+key]
        for i, j in ((a, b), (7-a, 7-b)):
            metrics[f"wall_{i}_minus_{j}"] = arms[i]["wall"]-arms[j]["wall"]
    return dict(captures={"gate": c}, hz=HZ, arms=arms, metrics=metrics)


def scan_arm(r):
    arm = account(r)
    charges = arm["foreground"]
    bands = r["bands"]
    times = [b["scan"]["hi"]-b["scan"]["lo"] for b in bands]
    # account() initially prices through the next PI observation from release.
    # Serial selection occupies the beginning of that interval. A deferred
    # selection sits inside the next project instead, and may overlap SP.
    dispatch = 0
    if r["deferred"]:
        charges["project"] -= sum(times[:-1])
    else:
        for i in range(1, len(bands)):
            prev, b = bands[i-1], bands[i]
            done = prev["scan"]["hi"]
            dispatch += prev["scan"]["lo"]-prev["release"]
            arm["waits"][i].update(blocked=b["idle"]-done,
                                  busy_after_release=max(0, b["last"]-done))
        charges["poll"] -= dispatch+sum(times[:-1])
    charges["scan_prior"] = sum(times[:-1])
    charges["scan_final"] = times[-1]
    charges["scan_dispatch"] = dispatch+bands[-1]["scan"]["lo"]-bands[-1]["release"]
    charges["other"] -= times[-1]+bands[-1]["scan"]["lo"]-bands[-1]["release"]
    if min(charges.values()) < 0 or sum(charges.values()) != r["end"]:
        raise ValueError("TBMX scan overlaps consumer accounting")
    arm.update(follow_poll=sum(w["blocked"] for w in arm["waits"][1:]),
               post_project_busy=sum(w["busy_after_release"] > 0 for w in arm["waits"][1:]),
               project_inclusive=sum(b["leave"]-b["enter"] for b in bands),
               prior_outside_project=0 if r["deferred"] else sum(times[:-1]),
               scan_ticks=times)
    return arm


def ordered_max():
    c = capture("packed-max")
    arms = [scan_arm(r) for r in c["result"]["runs"]]
    metrics = dict(bytes_per_arm=504000, rows_per_arm=800)
    for tape, start in (("tie", 0), ("tail", 4)):
        for key in ("wall", "follow_poll", "project_inclusive", "prior_outside_project",
                    "busy_lower", "issue_upper", "post_project_busy", *arms[0]["foreground"]):
            values = [a["foreground"][key] if key in a["foreground"] else a[key]
                      for a in arms[start:start+4]]
            serial, deferred = mean(values[::3]), mean(values[1:3])
            metrics[tape+"_serial_"+key] = serial
            metrics[tape+"_deferred_"+key] = deferred
            metrics[tape+"_saved_"+key] = serial-deferred
        for i, j in ((start, start+1), (start+3, start+2)):
            metrics[f"saved_wall_{i}_{j}"] = arms[i]["wall"]-arms[j]["wall"]
    return dict(captures={"max": c}, hz=HZ, arms=arms, metrics=metrics)


def attention():
    c = capture("packed-attention-timed")
    runs = c["result"]["runs"]
    metrics = {}
    layouts = {}
    for n in (24, 128):
        prefix = f"live{n}_"
        blocks = (n+7)//8
        padded = 8*blocks
        # Four groups. Each QK or AV launch reads one operand, reads one
        # matrix tile at a time and returns one contiguous result.
        layouts[n] = dict(launches=8, data_dmas=4*(blocks+8+4),
                          operand_bytes=4*6*(64+padded), kv_bytes=4*(512*blocks+64*padded),
                          result_bytes=4*96*(blocks+8), imem_bytes=376, imem_dmas=1)
        layouts[n]["data_bytes"] = sum(layouts[n][k+"_bytes"] for k in ("operand","kv","result"))
        rows = [r for r in runs if r["n"] == n]
        arms = {}
        for flag, name in enumerate(("fp16", "int8")):
            arm = [dict(r, other=r["attend"]-r["sm"]) for r in rows if r["rsp"] == flag]
            if len(arm) != 2 or any(sum(r[k] for k in ("append","sm","other","drain"))
                                    != r["total"] for r in arm):
                raise ValueError("TBAT wall accounting")
            arms[name] = {k:mean(r[k] for r in arm)
                          for k in ("append","attend","sm","other","drain","total")}
            metrics.update({prefix+name+"_"+k:v for k,v in arms[name].items()})
        for k in arms["fp16"]:
            metrics[prefix+"saved_"+k] = arms["fp16"][k] - arms["int8"][k]
        for a,b in ((0,1),(3,2)):
            metrics[prefix+f"saved_{a}_{b}"] = rows[a]["total"]-rows[b]["total"]
        metrics[prefix+"peak_abs"] = struct.unpack(">f",struct.pack(">I",rows[1]["peak"]))[0]
        metrics[prefix+"different"] = rows[1]["diff"]
    return dict(captures={"attention":c}, hz=HZ, metrics=metrics, static_rsp=layouts,
                unknown=["CPU setup vs SP wait inside non-softmax attention",
                         "SP vector vs DMA stalls", "RDRAM arbitration and idle"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    handlers = {"cpu": cpu, "pipeline": pipeline, "cache": cache, "control": control,
                "sync-head": lambda: synchronous("sync-head"),
                "sync-gate": lambda: synchronous("sync-gate"),
                "sync-value": sync_value,
                "sync-down": lambda: synchronous("sync-down"),
                "sync-swiglu": swiglu,
                "sync-expert": sync_expert,
                "sync-trim": lambda: expert_cross("sync-trim"),
                "sync-select": lambda: expert_cross("sync-select"),
                "sync-fanout": lambda: fanout("sync-fanout"),
                "sync-profile": lambda: fanout("sync-profile"),
                "sync-order": lambda: fanout("sync-order"),
                "sync-pairs": lambda: fanout("sync-pairs"),
                "sync-fold": lambda: fanout("sync-fold"),
                "sync-landing": lambda: fanout("sync-landing"),
                "sync-bound": lambda: fanout("sync-bound"),
                "sync-router": lambda: fanout("sync-router"),
                "sync-direct": lambda: fanout("sync-direct"),
                "sync-weights": lambda: fanout("sync-weights"),
                "sd-probe": sd_probe,
                "staged-native": staged_native,
                "staged-direct": lambda: staged_native("staged-direct"),
                "staged-compare": compare_native,
                "staged-whole": lambda: staged_native("staged-whole"),
                "staged-cap": lambda: compare_native(whole=True),
                "staged-mixed": lambda: staged_native("staged-mixed"),
                "staged-mixed-direct": lambda: staged_native("staged-mixed-direct"),
                "staged-packet-compare": lambda: compare_native(mixed=True),
                "staged-mixed-trace": staged_trace,
                "staged-mixed-head": lambda: staged_trace("staged-mixed-head"),
                "staged-mixed-all": lambda: staged_trace("staged-mixed-all"),
                "staged-route": lambda: staged_trace("staged-route"),
                "staged-three": staged_three,
                "staged-resident": lambda: staged_three("staged-resident"),
                "staged-resident-attention": lambda: staged_three("staged-resident-attention"),
                "staged-resident-expert": lambda: staged_three("staged-resident-expert"),
                "staged-resident-frequency": lambda: staged_three("staged-resident-frequency"),
                "live-resident": lambda: staged_three("live-resident"),
                "live-cold": lambda: staged_three("live-cold"),
                "live-slots": lambda: staged_three("live-slots"),
                "fixed-slots": lambda: staged_three("fixed-slots"),
                "ahead-active": lambda: staged_three("ahead-active"),
                "ahead-serial": lambda: staged_three("ahead-serial"),
                "down-active": lambda: staged_three("down-active", date="20261229"),
                "down-serial": lambda: staged_three("down-serial", date="20261229"),
                "head-pi-active": lambda: staged_three("head-pi-active", date="20261229"),
                "head-pi-serial": lambda: staged_three("head-pi-serial", date="20261229"),
                "joint-guest": lambda: staged_three("joint-guest", date="20261229"),
                "joint-placement": lambda: staged_three("joint-placement", date="20261229"),
                "joint-homes": lambda: compare_resident(
                    "joint-homes", "homes", reference="joint-placement", date="20261229"),
                "joint-carry": compare_carry,
                "joint-fill": compare_joint_fill,
                "joint-attention": compare_joint_attention,
                "joint-address-clock": compare_joint_address,
                "joint-ring": compare_joint_ring,
                "joint-ring-step5r2": compare_joint_ring_step5r2,
                "rolling-cache": compare_rolling_cache,
                "joint-decision-offsets": compare_decision_offsets,
                "joint-pages": compare_joint_pages,
                "down-pages": lambda: compare_joint_pages(down=True),
                "joint-trace": compare_joint_trace,
                "joint-cache": compare_joint_cache,
                "down-cache": lambda: compare_joint_cache(down=True),
                "scale-cache": lambda: compare_joint_cache(scale=True),
                "joint-strip": compare_joint_strip,
                "joint-b10": compare_joint_b10,
                "joint-b10-moved": lambda: compare_resident(
                    "joint-b10-moved", "moved", reference="joint-b10-fixed", date="20261229"),
                "compiled-resident": lambda: staged_three("compiled-resident"),
                "planned-resident-compare": lambda: compare_resident("planned-resident", "planned"),
                "staged-resident-sigmoid-compare": lambda: compare_resident(
                    "staged-resident-sigmoid", "sigmoid"),
                "staged-gate": staged_gate,
                "staged-share": lambda: staged_list("staged-share"),
                "staged-use": lambda: staged_list("staged-use"),
                "staged-pair": staged_pair,
                "sync-lease": lambda: fanout("sync-lease"),
                "sync-reacquire": lambda: fanout("sync-reacquire"),
                "waits": waits, "gate": gate, "max": ordered_max, "attention": attention,
                "rate": lambda: control("rate"), "prepare": lambda: gate(prepare=True),
                "expert": lambda: control("expert"), "expert-half": lambda: control("expert-half"),
                "expert-cache": lambda: control("expert-cache"),
                "expert-half-cache": lambda: control("expert-half-cache")}
    parser.add_argument("which", choices=handlers)
    parser.add_argument("--capture-dir", help="Use this candidate capture directory for joint-carry")
    parser.add_argument("--idle-dir", help="Use this candidate idle directory for joint-carry")
    args = parser.parse_args()
    if (args.capture_dir or args.idle_dir) and args.which != "joint-carry":
        parser.error("--capture-dir and --idle-dir apply to joint-carry")
    result = (compare_carry(capture_dir=args.capture_dir, idle_dir=args.idle_dir)
              if args.which == "joint-carry" else handlers[args.which]())
    print(json.dumps(result, indent=2))
