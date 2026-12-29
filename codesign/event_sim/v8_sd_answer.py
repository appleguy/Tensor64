"""Account native TinyBrain V8 model-file requests and sectors for a saved answer."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import struct
import sys
from pathlib import Path

SECTOR = 512
BAND = 128 * 816
BYTES = 239386336
VOCAB = 32000
VOCAB_START = 909
DIRECTORY = 759477
DATA = 767200
STOP = {1, 7}


def vocab_from_publisher(stream, ids):
    """Use only the shared native GGUF vocabulary prefix on the publisher file."""
    header = stream.read(DIRECTORY)
    if (header[:8] != b"GGUF\x03\x00\x00\x00"
            or struct.unpack_from("<Q", header, VOCAB_START-8)[0] != VOCAB):
        raise ValueError("wrong publisher vocabulary prefix")
    at = VOCAB_START
    pieces = {}
    blocks = set()
    for token in range(VOCAB):
        size, = struct.unpack_from("<Q", header, at)
        if size > 18 or at+8+size > len(header):
            raise ValueError("invalid native piece extent")
        blocks.update((at//4096*4096, (at+7)//4096*4096))
        if token in ids:
            pieces[str(token)] = (at+8, size)
        at += 8+size
    return dict(blocks=sorted(blocks), pieces=pieces, end=at)


@dataclass(frozen=True)
class Request:
    stage: str
    item: str
    offset: int
    size: int


def projection(stage, item, offset, rows, row_bytes, bandsize=BAND):
    """File requests for one complete project_as, including retained boundary."""
    for i in range(0, rows, bandsize//row_bytes):
        n = min(bandsize//row_bytes, rows-i)
        end = offset+n*row_bytes
        start_sector = offset//SECTOR+(bool(offset%SECTOR) and i != 0)
        end_sector = (end+SECTOR-1)//SECTOR
        begin = start_sector*SECTOR
        yield Request(stage, item, begin, min(BYTES,end_sector*SECTOR)-begin), (offset,end)
        offset = end


def model_layout():
    final_norm = DATA
    table = final_norm+3072
    offset = table+VOCAB*630
    layers = []
    for layer in range(12):
        down = 288 if layer < 9 and layer%3 else 420
        tensors = {}
        for key, size in (("k", 256*432), ("attn_norm", 3072), ("o", 768*432),
                          ("q", 768*432), ("v", 256*816), ("down", 24*768*down),
                          ("gate", 24*512*432), ("router", 24*768*4),
                          ("ffn_norm", 3072), ("up", 24*512*432)):
            tensors[key] = offset
            offset += size
        layers.append((down,tensors))
    if offset != BYTES:
        raise ValueError("wrong native V8 tensor extent")
    return final_norm, table, layers


def stages(tape, routes, name, vocab, expert_buffer=BAND):
    tags = {}
    for row in tape.splitlines():
        kind, case, *values = row.split("\t")
        if case == name:
            tags[kind] = values
    prompt, predictions = (list(map(int,tags[tag][0].split(","))) for tag in ("PROMPT","OUT"))
    if not prompt or len(prompt)>32 or len(prompt)+len(predictions)>128:
        raise ValueError("only single-tile native c128 answers are supported")
    if not predictions or predictions[-1] not in STOP or STOP.intersection(predictions[:-1]):
        raise ValueError("expected a complete natural-stop tape")
    steps = []
    for line in routes.splitlines():
        f = line.split("\t")
        if f[:4] != ["STEP",name,"4","free"]:
            continue
        ids = list(map(int,f[7].split(",")))
        nr = len(prompt) if not steps else 1
        if len(ids)!=nr*48 or int(f[4])!=len(steps):
            raise ValueError("invalid route shape")
        groups = [ids[i:i+4] for i in range(0,len(ids),4)]
        if any(len(set(x))!=4 or min(x)<0 or max(x)>=24 for x in groups):
            raise ValueError("wrong expert set")
        steps.append((int(f[5]), int(f[6]), groups))
    if [(x,y) for x,y,_ in steps] != list(zip([prompt[-1],*predictions[:-1]],predictions)):
        raise ValueError("native routes and answer tape disagree")

    final, table, layout = model_layout()
    def literal(stage, item, start, size):
        return Request(stage,item,start,size), (start,start+size)

    yield literal("init","header",0,1024)
    yield literal("init","directory",DIRECTORY,DATA-DIRECTORY)
    yield literal("init","last_byte",BYTES-1,1)
    for start in vocab["blocks"]:
        yield literal("init","vocab_lengths", start,4096)

    for step,(token,prediction,groups) in enumerate(steps):
        stage = "prefill" if not step else f"decode{step}"
        inputs = prompt if not step else [token]
        for word in inputs:
            yield literal(stage,"embedding",table+word*630,630)
        for layer,(down,t) in enumerate(layout):
            yield literal(stage,"attention_norm",t["attn_norm"],3072)
            for key,rows,rb in (("q",768,432),("k",256,432),("v",256,816),("o",768,432)):
                yield from projection(stage,key,t[key],rows,rb)
            yield literal(stage,"ffn_norm",t["ffn_norm"],3072)
            yield literal(stage,"router",t["router"],24*768*4)
            # TB_LAST_ONLY keeps only the last prompt row's FFN at layer 11.
            selected = groups[layer::12]
            if layer==11:
                selected = selected[-1:]
            for expert in sorted({key for group in selected for key in group}):
                for key,rows,rb in (("gate",512,432),("up",512,432),("down",768,down)):
                    start = t[key]+expert*rows*rb
                    size = expert_buffer if expert_buffer is not None else rows*rb
                    yield from projection(stage,key,start,rows,rb,size)
        yield literal(stage,"output_norm",final,3072)
        yield from projection(stage,"head",table,VOCAB,630,128*630)
        if prediction not in STOP:
            offset,size = vocab["pieces"][str(prediction)]
            if size:
                yield literal(f"piece{step}","vocab_payload",offset,size)


class Sectors:
    """sectors.h with aligned buffer/block and one independent partial cache."""
    def __init__(self):
        self.partial = None

    def read(self, req):
        at, left, out = req.offset, req.size, 0
        if not 0 <= at <= BYTES or not 0 <= left <= BYTES-at:
            raise ValueError("request outside the model")
        while left:
            lba, skew = divmod(at,SECTOR)
            if skew or left < SECTOR:
                size = min(SECTOR-skew,left)
                hit = self.partial == lba
                self.partial = lba
                yield ("partial_hit" if hit else "partial",lba,0 if hit else 1,size)
            else:
                count = left//SECTOR
                kind = "direct" if out%16==0 else "bounce"
                if kind=="bounce":
                    count = min(count,16)
                size = count*SECTOR
                yield kind,lba,count,size
            at += size
            out += size
            left -= size


def union_length(extents):
    end = count = 0
    for lo,hi in sorted(extents):
        count += max(0,hi-max(lo,end))
        end = max(end,hi)
    return count


def chunk_count(histogram, cap):
    """Independent positive callback runs, each split at the driver cap."""
    return sum((length+cap-1)//cap * count for length,count in histogram.items())

def account(requests):
    disk = Sectors()
    counters, sectors, logical = (defaultdict(factory) for factory in (Counter,list,list))
    for req, extent in requests:
        for key in (("all", "all"), (req.stage,"all"), (req.stage,req.item), ("all",req.item)):
            c = counters[key]
            c["file_calls"] += 1
            c["requested_bytes"] += req.size
            # Vocabulary init needs only one 8-byte length per dictionary entry.
            if req.item!="vocab_lengths":
                c["payload_bytes"] += extent[1]-extent[0]
                logical[key].append(extent)
        for kind,lba,count,used in disk.read(req):
            for key in (("all","all"),(req.stage,"all"),(req.stage,req.item),("all",req.item)):
                c = counters[key]
                c[f"{kind}_operations"] += 1
                c[f"{kind}_bytes_used"] += used
                c[f"{kind}_sectors"] += count
                if count:
                    c["sector_calls"] += 1
                    c["sectors"] += count
                    sectors[key].append((lba,lba+count))
                    c[f"calls_size_{count}"] += 1
    result = defaultdict(dict)
    for key,c in counters.items():
        stage,item = key
        c["requested_padding_bytes"] = c["requested_bytes"]-c["payload_bytes"]
        if stage in ("all","init") and item in ("all","vocab_lengths"):
            c["vocab_length_payload_bytes"] = VOCAB*8
            c["requested_padding_bytes"] -= VOCAB*8
        c["transfer_bytes"] = SECTOR*c["sectors"]
        c["transfer_over_requested_bytes"] = c["transfer_bytes"]-c["requested_bytes"]
        c["distinct_transfer_sectors"] = union_length(sectors[key])
        c["reread_sectors"] = c["sectors"]-c["distinct_transfer_sectors"]
        c["distinct_non_vocab_scan_payload_bytes"] = union_length(logical[key])
        c["same_byte_non_vocab_scan_uses"] = c["payload_bytes"]-c["distinct_non_vocab_scan_payload_bytes"]
        histogram = {int(label.removeprefix("calls_size_")):n
                     for label,n in c.items() if label.startswith("calls_size_")}
        c["sc64_read_pi_pairs"] = chunk_count(histogram,16)
        c["hypothetical_128k_read_pi_pairs"] = chunk_count(histogram,256)
        result[stage][item] = dict(c)
    return dict(result)


def compare_host(counts, host):
    """Independent .286 read-callback aggregate; assert exact phase equality."""
    reads = {}
    if host["mode"] != "host" or host["end"]["reason"] != "stop":
        raise ValueError("host comparison did not reach the natural stop")
    def compare(name, model, measured):
        got = (model["sector_calls"],model["sectors"])
        want = (measured["calls"],measured["sectors"])
        if got != want or measured["errors"]:
            raise ValueError((name,got,want,measured["errors"]))
        reads[name] = dict(calls=got[0],sectors=got[1])

    for stage in ("init","prefill"):
        compare(stage,counts[stage]["all"],host["phases"][stage])
    for row in host["tokens"]:
        i = row["i"]
        compare(f"token{i}",counts["prefill" if i==0 else f"decode{i}"]["all"],row)
        compare(f"piece{i}",counts.get(f"piece{i}", {"all":{"sector_calls":0,"sectors":0}})["all"],
                row["piece"])
    return reads

def staged_native(schedule, vocabulary, max_sectors=128, *, packed_gate=False, packed_all=False,
                  decode_steps=1):
    """Count the contiguous-file native backend, with direct eligibility."""
    if max_sectors <= 0:
        raise ValueError("staged sector limit must be positive")
    name = schedule["case"]
    prompt, predictions = schedule["prompt"], schedule["predictions"]

    def csv(values):
        return ",".join(map(str, values))

    if not 1 <= decode_steps < len(predictions):
        raise ValueError("requested decode steps exceed the saved sequence")
    active_phases = {"init", "prefill", *(f"decode{i}" for i in range(1, decode_steps + 1))}
    packed_roles = ({"gate", "up", "head", "down", "q", "k", "v", "o"} if packed_all
                    else {"gate", "up"} if packed_gate else set())
    tape = f"PROMPT\t{name}\t{csv(prompt)}\nOUT\t{name}\t{csv(predictions)}"
    routes = []
    for i, (token, prediction, groups) in enumerate(zip(
            [prompt[-1], *predictions[:-1]], predictions, schedule["native_routes"], strict=True)):
        experts = csv(expert for group in groups for expert in group)
        routes.append(f"STEP\t{name}\t4\tfree\t{i}\t{token}\t{prediction}\t{experts}")
    phase = defaultdict(Counter)
    operators = defaultdict(lambda: defaultdict(Counter))
    histogram = defaultdict(Counter)
    for req, _ in stages(tape, "\n".join(routes), name, vocabulary):
        # The guest feeds token IDs to tb_step without fetching rendered pieces.
        if req.stage not in active_phases:
            continue
        sectors = (req.offset % SECTOR + req.size + SECTOR - 1) // SECTOR
        if req.item in packed_roles:
            continue
        full, tail = divmod(sectors, max_sectors)
        if full:
            histogram[req.stage][max_sectors] += full
        if tail:
            histogram[req.stage][tail] += 1
        transactions = full + bool(tail)
        direct = (req.item != "vocab_lengths" and req.offset % SECTOR == 0
                  and req.size % SECTOR == 0)
        counts = dict(callbacks=1, transactions=transactions,
                      sd_bytes=sectors * SECTOR, pi_bytes=sectors * SECTOR,
                      bounce_bytes=req.size, core_grant_direct_bytes=req.size if direct else 0,
                      core_grant_direct_transactions=transactions if direct else 0)
        phase[req.stage].update(counts)
        operators[req.stage][req.item].update(counts)
        for tally in (phase[req.stage], operators[req.stage][req.item]):
            tally["largest_transaction_sectors"] = max(
                tally["largest_transaction_sectors"], min(sectors, max_sectors))
    if packed_roles:
        for request in schedule["requests"]:
            stage, op = request["phase"], request["stage"]
            if stage not in active_phases or op not in packed_roles:
                continue
            size = request["extent"]["padded_bytes"]
            sectors, tail = divmod(size, SECTOR)
            if tail or not 1 <= sectors <= max_sectors or (op in {"gate", "up"} and sectors != 56):
                raise ValueError("packed replay requires one complete sector-aligned band")
            counts = dict(callbacks=1, transactions=1, sd_bytes=size, pi_bytes=size,
                          bounce_bytes=0 if packed_all else size)
            if packed_all:
                counts["packed_direct_bytes"] = size
            phase[stage].update(counts)
            operators[stage][op].update(counts)
            histogram[stage][sectors] += 1
            for tally in (phase[stage], operators[stage][op]):
                tally["largest_transaction_sectors"] = max(tally["largest_transaction_sectors"], sectors)
    fixed_service = {}
    for stage, sizes in histogram.items():
        calls = sum(sizes.values())
        useful = sum(n * count for n, count in sizes.items())
        if useful * SECTOR != phase[stage]["sd_bytes"] or calls != phase[stage]["transactions"]:
            raise ValueError("sector distribution does not reconcile")
        fixed_service[stage] = dict(calls=calls, service_bytes=calls * 256 * SECTOR,
                                    unused_bytes=(calls * 256 - useful) * SECTOR)
    return dict(case=name, max_sectors=max_sectors, prefill_ids=prompt, expected_decode_input=predictions[0],
                expected_decode_output=predictions[1], expected_decode_outputs=predictions[1:decode_steps+1],
                phases=phase, operators=operators,
                sector_histogram=histogram, fixed_256_sector_sensitivity=fixed_service)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publisher-vocab", type=Path)
    cli.add_argument("--vocab", type=Path)
    cli.add_argument("--tape", type=Path)
    cli.add_argument("--routes", type=Path)
    cli.add_argument("--host", type=Path)
    cli.add_argument("--staged-native", type=Path, metavar="PACKED_B18_SCHEDULE")
    cli.add_argument("--packed-gate", action="store_true", help="Replace native gate/up with mixed guest packets")
    cli.add_argument("--packed-all", action="store_true", help="Model direct packed gate/up, QKVO, down and head")
    cli.add_argument("--decode-steps", type=int, default=1)
    cli.add_argument("--max-sectors", type=int, default=128, help="Staged native transaction cap")
    cli.add_argument("--prompt", default="b18")
    args = cli.parse_args()
    if args.staged_native:
        data = staged_native(json.loads(args.staged_native.read_text()),
                             json.loads(args.vocab.read_text()), args.max_sectors, packed_gate=args.packed_gate,
                             packed_all=args.packed_all, decode_steps=args.decode_steps)
    elif args.publisher_vocab:
        with args.publisher_vocab.open("rb") as f:
            data = vocab_from_publisher(f, {31928,21661,25})
    else:
        vocabulary = json.loads(args.vocab.read_text())
        inputs = args.tape.read_text(),args.routes.read_text(),args.prompt,vocabulary
        original = account(stages(*inputs))
        fused = account(stages(*inputs,expert_buffer=None))
        band128 = account(stages(*inputs,expert_buffer=128*1024-512))
        data = dict(original=original, fused_experts=fused, expert_128k=band128,
                    vocabulary=vocabulary, file_bytes=BYTES, context=128, prompt=args.prompt)
        totals = original["all"]["all"]
        slope = (1461-793)/6
        setup = 793-slope
        data["timing_proxy"] = dict(
            historical_1_and_7_sector_usec=[793,1461],
            setup_usec=setup, per_sector_usec=slope,
            file_callbacks_setup_seconds=(setup*totals["sector_calls"]+slope*totals["sectors"])/1e6,
            sc64_pairs_setup_seconds=(setup*totals["sc64_read_pi_pairs"]+slope*totals["sectors"])/1e6)
        if args.host:
            host = json.loads(args.host.read_text())
            expected = next(line.split("\t")[2] for line in inputs[0].splitlines()
                            if line.startswith(f"OUT\t{args.prompt}\t"))
            if list(map(int,expected.split(","))) != host["ids"]:
                raise ValueError("host output IDs and tape disagree")
            data["host_agreement"] = compare_host(original,host)
    json.dump(data,sys.stdout,indent=2)
    print()


if __name__ == "__main__":
    main()
