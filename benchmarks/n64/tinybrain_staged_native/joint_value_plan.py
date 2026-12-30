"""Choose a V program and split together, then rebind to its sized SDK link."""
import json
from pathlib import Path
from types import SimpleNamespace

import joint_split_schedule as split
import planner_build
import rebind_link
from v_kernel_choice import FOLD, STOCK, produce


def linked_candidate(folder, target, kernel):
    """Inspect the actual SDK ELF in place. The paired arms share Q8 bytes."""
    from joint_guest_build import build
    from joint_imem_v8 import HERE, BUILD_ROOT
    reader = (HERE/"joint_state_link.py").read_text().split("\ndef main(", 1)[0]
    check = (HERE/"linked_pages_v8.py").read_text() + "\n" + reader + f"""
sections, symbols = image('.', {target!r})
verify_value(sections, symbols, {BUILD_ROOT!r}, {dict(v_kernel=kernel)!r})
_, payload = linked_image(sections, symbols, 'q8')
digest = subprocess.check_output(['zhash', '-'], input=payload).decode().split()[0]
print(json.dumps([digest, linked_fold(sections, symbols), [
    (a,a+n) for label,(a,n) in symbols.items() if n and label != 'tb_pk_value_parts'
    and 0x80000000 <= a < 0x80800000]]))
"""
    return json.loads(build.remote("python3", "-B", "-", directory=folder, data=check, capture=True))


def linked_inputs(artifacts, *, ordered, grant=None):
    """Keep independent arithmetic and allocator evidence separate from addresses."""
    evidence = {}
    params = dict(rdram_grant=grant)
    for kernel, (folder, target) in artifacts.items():
        if kernel not in ordered or (kernel == FOLD and grant is None):
            continue
        digest, table, occupied = linked_candidate(folder, target, kernel)
        row = dict(linked_zhash=digest, ordered=True)
        if kernel == FOLD:
            row.update(fold_linked=True, fold_symbol=table[0])
            params.update(fold_table=table, occupied=occupied)
        evidence[kernel] = row
    return evidence, params


def _read(path):
    return json.loads(path.read_text())


def _paths(bundle):
    return {k:(bundle.parent/v).resolve() for k,v in _read(bundle)["inputs"].items()}


def _token(paths):
    # Only these two fields enter the split loader. The SDK entry reconstructs
    # the full token from placement, precision and action inputs before link.
    token = _read(paths["token-waves"])
    return SimpleNamespace(layout=tuple(map(tuple, token["layout"])),
                           waves=[SimpleNamespace(**row) for row in token["waves"]])


def choose(bundle, out, prices, schedules, inputs, *, incumbent=(STOCK, "base")):
    """Emit the exact selected split path. Only the landing span moves at rebind."""
    planner_build.options(bundle)
    paths = _paths(bundle)
    evidence, params = inputs
    original = _read(paths["imem-plan"])
    program, pair, audit, path, tables = produce(
        original.get("program", original), _read(paths["model-description"]), prices,
        incumbent, evidence, schedules, paths["cold-schedule"], _token(paths), **params)
    program.pop("v_fold_table", None)
    if pair[0] == FOLD:
        program["v_fold_table"] = params["fold_table"]
    paths["split-schedule"] = path.resolve()
    paths["imem-plan"] = out/"imem-plan.json"
    out.mkdir()
    paths["imem-plan"].write_text(json.dumps(program)+"\n")
    record = dict(pair=pair, price=audit[pair], evidence=evidence,
                  grant=params.get("rdram_grant"), split=str(path.resolve()))
    (out/"choice.json").write_text(json.dumps(record, indent=2)+"\n")
    return rebind_link._emit(bundle, _read(bundle), paths, out), pair, tables


def bind(selected, link, out):
    bundle, pair, tables = selected
    result = rebind_link.bind(bundle, link, out)
    paths = _paths(result)
    program = _read(paths["imem-plan"])
    if (program.get("v_kernel", STOCK) != pair[0] or
            split.load(paths["split-schedule"], paths["cold-schedule"], _token(paths)) != tables):
        raise ValueError("selected kernel or emitted split actions changed during rebind")
    return result


def launch(bundle, output, symbol_map, *, envelope=None, scout=False):
    """Enter the SDK builder with both policy inputs from the same bundle."""
    import subprocess
    import sys
    _, flags = planner_build.options(bundle, sizing=scout)
    if envelope is not None:
        flags += ["--queue-envelope", str(envelope), "--observe"]
    if scout:
        flags += ["--mixed-link-scout", "--scout-map"]
    else:
        flags += ["--final-map"]
    flags += [str(symbol_map), "--output", str(output)]
    subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("joint_guest_build.py")),
                    *flags], check=True)
