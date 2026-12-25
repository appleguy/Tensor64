"""Mix CPU second moments, taking attention and expert down from QA.

Adapted from the console calibration mixer by tensor64-quant and tensor64-lead.
"""

import argparse

import numpy as np


def mix_archives(web_path, qa_path, out_path):
    with np.load(web_path) as web, np.load(qa_path) as qa:
        keys = web["module_keys"]
        if not np.array_equal(keys, qa["module_keys"]):
            raise ValueError("Calibration module order differs")
        sides = [
            str(data["mix_side"]) if "mix_side" in data else None for data in (web, qa)
        ]
        if sides != [None, None] and sides != ["web", "qa"]:
            raise ValueError(
                "Expected a pair of full archives or selective web and QA archives"
            )

        merged = {
            name: web[name]
            for name in (
                "module_keys",
                "up_shared_keys",
                "embed_freq",
                "meta_json",
                "cnt_mod",
                "cnt_final",
            )
        }
        for index, key in enumerate(keys):
            member = f"H_mod_{index}"
            # NPZ loads a member on access. Read only the moment the recipe uses.
            merged[member] = (qa if "attention" in key else web)[member]
        merged["H_final"] = web["H_final"]
        for kind in ("gate", "up", "down"):
            member = f"H_exp_{kind}"
            merged[member] = (qa if kind == "down" else web)[member]
            count = f"cnt_exp_{kind}"
            merged[count] = web[count]
        merged["H_up_shared"] = web["H_up_shared"]
        merged["cnt_up_shared"] = web["cnt_up_shared"]
    np.savez(out_path, **merged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", required=True)
    parser.add_argument("--qa", required=True)
    parser.add_argument("--out-npz", required=True)
    args = parser.parse_args(argv)
    mix_archives(args.web, args.qa, args.out_npz)


if __name__ == "__main__":
    main()
