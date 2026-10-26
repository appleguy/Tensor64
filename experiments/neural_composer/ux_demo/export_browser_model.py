"""Export a private EventGRU checkpoint as JSON for the local browser demo."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import torch
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") != "t64composer-event-gru64-v1":
        raise ValueError("expected a t64composer-event-gru64-v1 checkpoint")
    state = checkpoint["state_dict"]
    weights = {name: tensor.detach().cpu().tolist()
               for name, tensor in sorted(state.items())}
    payload = {
        "schema": "t64composer-browser-event-gru64-v1",
        "hidden": 64,
        "embed": 16,
        "training_seed": checkpoint["training_seed"],
        "training_steps": checkpoint["train_steps"],
        "weights": weights,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(json.dumps({"schema": payload["schema"], "parameters": sum(
        len(row) if isinstance(row, list) else 1
        for tensor in weights.values() for row in tensor),
        "output": str(args.out), "bytes": args.out.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
