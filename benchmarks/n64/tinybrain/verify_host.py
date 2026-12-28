"""Compare serial and tiled C decode and optionally a llama.cpp reference."""
import argparse
import json
import struct
import subprocess
from difflib import SequenceMatcher
from pathlib import Path


def pieces(model):
    # Independent of vocab.c. Offset of the first string in the pinned file.
    with model.open("rb") as f:
        f.seek(909)
        vocab = []
        for _ in range(32000):
            size, = struct.unpack("<Q", f.read(8))
            if size > 18:
                raise ValueError("Unexpected token size")
            raw = f.read(size)
            if len(raw) == 6 and raw.startswith(b"<0x") and raw.endswith(b">"):
                raw = bytes.fromhex(raw[3:5].decode("ascii"))
            vocab.append(raw.replace("▁".encode(), b" "))
    return vocab


def run(args, serial):
    command = [str(args.host.resolve()), str(args.model), "both", "128"]
    if serial:
        command.append("serial")
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr.decode()[-1000:])
    rows = {name: {"prompt": [], "step": []} for name in ("sky", "mirror")}
    for line in result.stderr.decode().splitlines():
        kind, name, index, *data = line.split()
        if kind not in ("prompt", "step") or int(index) != len(rows[name][kind]):
            raise ValueError(f"Invalid or capped run: {line}")
        rows[name][kind].append(tuple(map(int, data)))
    return rows, result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--oracle", type=Path, help="llama.cpp results with prompt_ids, gen_ids and text")
    args = parser.parse_args()
    refs = {}
    report = {"platform": "host C", "metrics": {}, "prompts": {}}
    if args.oracle:
        oracle = json.loads(args.oracle.read_text())
        report["llama_commit"] = oracle["llama_commit"]
        report["reference_gguf_sha256"] = oracle["gguf_sha256"]
        refs = {tuple(r["prompt_ids"]): r for r in oracle["results"]}
    tiled, stdout = run(args, False)
    for name, rows in tiled.items():
        if len(rows["prompt"]) + len(rows["step"]) > 128:
            raise ValueError(f"{name} exceeds the configured prompt and reply budget")
    serial, other = run(args, True)
    if stdout != other:
        raise ValueError("Serial and tiled text differ")
    vocab = pieces(args.model)
    rendered = b""
    for name, row in tiled.items():
        ids = [t[0] for t in row["step"]]
        inputs = [t[0] for t in row["prompt"]]
        if not inputs or not ids or ids[-1] not in (1, 7):
            raise ValueError(f"Missing input or native stop for {name}")
        if (row["prompt"] != serial[name]["prompt"] or
                ids != [t[0] for t in serial[name]["step"]]):
            raise ValueError(f"Serial and tiled IDs differ for {name}")
        text = b"".join(vocab[t] for t in ids[:-1])
        rendered += text + b"\n"
        detail = {"prompt_ids": inputs, "generated_ids": ids, "text": text.decode()}
        nbytes = row["step"][0][1]
        original = serial[name]["step"][0][1]
        metrics = dict(input_tokens=len(inputs), generated_including_stop=len(ids),
                       stop_id=ids[-1], tiled_first_bytes=nbytes, serial_first_bytes=original,
                       first_read_reduction_pct=100 * (1 - nbytes / original),
                       decode_bytes_max=max(t[1] for t in row["step"][1:]),
                       decode_reads_max=max(t[2] for t in row["step"][1:]),
                       first_sector_bytes=row["step"][0][3],
                       first_transfers=row["step"][0][4],
                       decode_sector_bytes_max=max(t[3] for t in row["step"][1:]),
                       decode_transfers_max=max(t[4] for t in row["step"][1:]))
        if args.oracle:
            ref = refs[tuple(inputs)]
            expected = ref["gen_ids"]
            ops = SequenceMatcher(None, expected, ids, autojunk=False).get_opcodes()
            detail.update(question=ref["question"], reference_text=ref["text"],
                          reference_ids=expected, changes=[
                              [op, i, j, a, b] for op, i, j, a, b in ops if op != "equal"])
            prefix = next((i for i, (x, y) in enumerate(zip(expected, ids)) if x != y),
                          min(len(ids), len(expected)))
            metrics.update(reference_tokens=len(expected), common_prefix=prefix,
                           exact=int(ids == expected))
        report["metrics"].update({f"{name}.{k}": v for k, v in metrics.items()})
        report["prompts"][name] = detail
    if rendered != stdout:
        raise ValueError("Decoded text disagrees with the original vocabulary")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
