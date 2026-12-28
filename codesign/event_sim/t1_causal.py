"""Bound early SD prefix issue on immutable T1 cache and PI calendars."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

from .t1_traffic import CLOCKS, LAYERS, PAGE, calc, layout, model_geometry, phase_floor

NATIVE_ZHASH = "f5b7417d682123705860e4d0d655ae217f5288a36a1067e6388f485738df4dc2"
PI = CLOCKS["pi_Bps"]
SD = CLOCKS["sd_list_Bps"]
FEES = ((0, 0), (100, 25))


def plan(order, layer, resident, window, post, limit=3):
    """Issue only whole page commands fitting the declared pre-demand window."""
    selected = []
    for expert in order:
        key = (layer, expert)
        if key not in resident:
            if len(selected) == limit or (len(selected)+1)*(PAGE/SD+post) > window:
                break
            selected.append(key)
    return selected


def savings(stage, selected, misses):
    useful = len(set(selected).intersection(misses))*PAGE
    sd_after = (stage["sd_B"]-useful)/SD
    pi = stage["pi_B"]/PI
    return useful, max(stage["sd_B"]/SD, pi)-max(sd_after, pi)


def replay(native, forecasts):
    if (forecasts["native_zhash"] != NATIVE_ZHASH
            or [r["case"] for r in native["cases"]] != [r["case"] for r in forecasts["cases"]]):
        raise ValueError("forecast binding differs from native")
    model = layout("mixed")
    geometry = model_geometry(model, 48, 3)
    output = defaultdict(Counter)
    accuracy = defaultdict(Counter)
    for case, prediction in zip(native["cases"], forecasts["cases"], strict=True):
        prompt, answers, routes = (case[k] for k in ("prompt", "predictions", "routes"))
        predicted = prediction["forecasts"]
        if len(predicted) != len(answers)-1 or any(
            len(row) != LAYERS or any(len(set(rank)) != 4 or len(rank) != 4
                                      or min(rank) < 0 or max(rank) >= 24 for rank in row)
            for row in predicted):
            raise ValueError("invalid forecast shape")
        cache = {}
        def observe(step, layer, before, misses, after):
            cache[step, layer] = before, misses, after
        stages = calc(prompt, answers, routes, model, geometry, cache_policy="frequent-rows",
                      final_row_only=True, observe=observe)
        for i in range(1,len(answers)):
            actual = routes[len(prompt)+i-1]
            history = routes[len(prompt)+i-2]
            stage = stages[f"later:{i}"]
            attention = sum(b.payload for b in model.attention)/PI
            base = phase_floor(stage, PI, SD)
            for layer, (forecast, demand) in enumerate(zip(predicted[i-1], actual, strict=True)):
                for group in ("all", case["stop"]):
                    for extent in ("all", "layer0" if layer == 0 else "layers1to11"):
                        accuracy[group,extent].update(
                            memberships=len(set(forecast) & set(demand)), assignments=4,
                            sets=int(set(forecast) == set(demand)), lists=1)
            for control in ("native", "native-skip0", "history", "head-history", "perfect"):
                for setup_us, post_us in FEES:
                    fee, post = setup_us/1e6, post_us/1e6
                    terms = Counter(positions=1, baseline_s=base)
                    if control == "head-history":
                        after = cache[i, LAYERS-1][2]
                        order = actual[0]
                        selected = plan(order, 0, after, stage["head"]["pi_B"]/PI, post)
                        terms["issued_B"] = len(selected)*PAGE
                        terms["terminal_B"] = terms["issued_B"] if i+1 == len(answers) else 0
                        if i+1 < len(answers):
                            next_layer = stages[f"later:{i+1}"]["expert_layers"][0]
                            terms["useful_B"], terms["gross_s"] = savings(
                                next_layer, selected, cache[i+1, 0][1])
                        terms["fees_s"] = fee + post * len(selected)
                    else:
                        for layer, demand in enumerate(stage["expert_layers"]):
                            if control == "native-skip0" and not layer:
                                continue
                            resident, misses, _ = cache[i,layer]
                            order = (predicted[i-1][layer] if control.startswith("native") else
                                     history[layer] if control == "history" else actual[layer])
                            selected = plan(order, layer, resident, attention, post)
                            useful, gross = savings(demand, selected, misses)
                            terms.update(issued_B=len(selected)*PAGE,useful_B=useful,gross_s=gross,
                                         fees_s=fee+post*len(selected))
                    terms["unused_B"] = terms["issued_B"] - terms["useful_B"]
                    terms["net_s"] = terms["gross_s"] - terms["fees_s"]
                    terms["after_s"] = base - terms["net_s"]
                    for group in ("all",case["stop"]):
                        output[group,control,setup_us,post_us].update(terms)
    return ([dict(group=group,policy=policy,setup_us=setup,post_us=post,**terms)
             for (group,policy,setup,post),terms in sorted(output.items())],
            [dict(group=group,layers=extent,**counts)
             for (group,extent),counts in sorted(accuracy.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    native = json.loads(sys.stdin.readline())
    forecast = json.loads(sys.stdin.readline())
    rows, accuracy = replay(native, forecast)
    with gzip.open(args.ledger,"rt") as f:
        ledger = json.load(f)
    base = next(row for row in rows if row["group"] == "all")
    expected = sum(phase_floor(stage,PI,SD) for req in ledger["requests"]
                   for name,stage in req["positions"].items() if name.startswith("later:"))
    if abs(base["baseline_s"]-expected)>1e-7 or base["positions"] != 1602:
        raise ValueError("native replay does not match frozen baseline")
    metrics = {}
    head_serial = defaultdict(list)
    for request in ledger["requests"]:
        for name, stage in request["positions"].items():
            if name.startswith("later:"):
                body = sum(stage[key]["pi_B"] for key in ("attention","router_norm","embedding","experts"))
                floor = max(body/PI, stage["experts"]["sd_B"]/SD) + stage["head"]["pi_B"]/PI
                for group in ("all", request["stop"]):
                    head_serial[group].append(floor)
    head_serial_floor = {group: sum(values)/len(values) for group, values in head_serial.items()}
    metrics.update({f"{group}_head_serial_floor_s": floor for group,floor in head_serial_floor.items()})
    for row in rows:
        key = f'{row["group"]}_{row["policy"]}_{row["setup_us"]}_{row["post_us"]}'.replace("-","_")
        for metric in ("net_s","after_s","issued_B","unused_B"):
            metrics[f"{key}_{metric}_per_position"] = row.get(metric,0)/row["positions"]
    for row in accuracy:
        for field in ("memberships","assignments","sets","lists"):
            metrics[f'{row["group"]}_{row["layers"]}_{field}'] = row[field]
    args.output.write_text(json.dumps(dict(rows=rows,accuracy=accuracy,
                                          head_serial_floor_s=head_serial_floor,metrics=metrics),
                                     indent=2)+"\n")


if __name__ == "__main__":
    main()
