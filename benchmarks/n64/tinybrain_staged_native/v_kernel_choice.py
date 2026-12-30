"""Prepare an opt-in V implementation choice for the existing IMEM plan.

The caller supplies build-specific link/arithmetic evidence and, for the fold,
the actual free RDRAM interval. Guest linking must independently verify the
selected bytes and the table's final address; this module does not build them.
"""
from codesign.tick_e2e.issue_choice import choose_kernel_schedule


STOCK = "v-a12-stock"
PAIRED = "v-a12-paired"
FOLD = "v-a12-paired-fold"
DIGESTS = {
    STOCK: "1588ad969b2b61a2a20d13ba2fbdae82b4a9078f7608d1a198d3908d7014c6e0",
    PAIRED: "4fdbd8f88bbff7afa9525eac2b8d0bfc5b3d8e6472ef502354ebb682a4ccabfc",
    FOLD: "4fdbd8f88bbff7afa9525eac2b8d0bfc5b3d8e6472ef502354ebb682a4ccabfc",
}
SCHEDULES = frozenset(("base", "t4", "t5", "t4+t5"))


def _fold_grant(table, grant, occupied):
    """Check half-open RDRAM intervals, expressed as virtual addresses."""
    def interval(value):
        if (not isinstance(value, (list, tuple)) or len(value) != 2 or
                any(type(n) is not int for n in value)):
            raise ValueError("expected RDRAM half-open interval")
        a, b = value
        if not 0x80000000 <= a < b <= 0x80800000:
            raise ValueError("invalid RDRAM interval")
        return a, b
    a, b = interval(table)
    lo, hi = interval(grant)
    if a % 16 or b - a != 1024 or not lo <= a < b <= hi:
        raise ValueError("fold table needs an aligned 1024-byte grant")
    if any(a < end and start < b for start, end in map(interval, occupied)):
        raise ValueError("fold table overlaps a live allocation")


def select(program, description, prices, incumbent, evidence, *,
           fold_table=None, rdram_grant=None, occupied=None):
    """Return (program, selected pair, price audit).

    `prices` maps (kernel ID, schedule ID) to the existing shared Tick price
    record. `evidence` maps kernel IDs to {'linked_zhash': ..., 'ordered':
    True}; fold also requires verified `fold_linked` and `fold_symbol` facts.
    These are caller-provided build-specific facts, not a link check.
    The caller supplies only schedules whose transport and ownership are
    admitted. Missing evidence removes an alternative. Unknown incumbent price
    keeps the incumbent. No future request outcomes enter this interface.
    """
    if not isinstance(program, dict) or not isinstance(description, dict):
        raise ValueError("expected program and model description")
    current = program.get("v_kernel", STOCK)
    if current not in DIGESTS or incumbent[0] != current:
        raise ValueError("incumbent does not match the existing program")
    if not description.get("attention") or any(
        tuple(layer["v"].get(k) for k in ("lookup_role", "format", "rows", "cols"))
        != (3, 3, 64, 768) for layer in description["attention"]
    ):
        raise ValueError("V implementation requires the deployed Q8_0 A12 geometry")
    candidates = {}
    for key, row in prices.items():
        if (not isinstance(key, tuple) or len(key) != 2 or key[0] not in DIGESTS
                or key[1] not in SCHEDULES):
            raise ValueError("unknown V kernel or schedule")
        proof = evidence.get(key[0], {})
        if proof.get("linked_zhash") != DIGESTS[key[0]] or proof.get("ordered") is not True:
            continue
        if key[0] == FOLD:
            try:
                if (fold_table is None or rdram_grant is None or occupied is None or
                        proof.get("fold_linked") is not True or
                        proof.get("fold_symbol") != fold_table[0]):
                    continue
                _fold_grant(fold_table, rdram_grant, occupied)
            except (ValueError, TypeError, IndexError):
                continue
        candidates[key] = row
    reason = "incumbent admissible"
    if incumbent not in candidates:
        fallback = (STOCK, incumbent[1])
        if fallback not in candidates:
            raise ValueError("incumbent inadmissible and no linked stock fallback")
        incumbent = fallback
        reason = "inadmissible incumbent; linked stock fallback"
    selected, audit = choose_kernel_schedule(candidates, incumbent)
    audit["incumbent_status"] = reason
    result = dict(program)
    if "v_kernel" in result or selected[0] != STOCK:
        result["v_kernel"] = selected[0]
    if selected[0] == FOLD:
        result["v_fold_table"] = list(fold_table)
    else:
        result.pop("v_fold_table", None)
    return result, selected, audit


def bind(program, description, prices, incumbent, evidence, schedules, cold_path,
         token, **kwargs):
    """Select and lower the *same* schedule using the existing split loader.

    `schedules` maps IDs to split-schedule paths. The caller supplies the token
    and cold binding already checked by the existing guest entry. Prices must
    be from those exact schedule actions; this function does not prove their
    provenance. The returned C is the selected table, not a second solve.
    """
    from joint_split_schedule import load
    selected_program, choice, audit = select(program, description, prices,
                                              incumbent, evidence, **kwargs)
    if choice[1] not in schedules:
        raise ValueError("selected schedule has no bound action stream")
    table = load(schedules[choice[1]], cold_path, token)
    return selected_program, choice, audit, table


def produce(program, description, price_artifact, incumbent, evidence, schedules,
            cold_path, token, *, fold_table=None, rdram_grant=None, occupied=None):
    """Select from supplied Sim rows and return the matching checked split.

    Prices are supplied by the caller for these exact action streams; this
    entry does not infer measurements or certify their provenance. Every
    offered schedule is checked using the same cold/token binding. An absent
    price artifact or absent incumbent row leaves its price unknown, which
    preserves an admissible incumbent. No files are written by this function.
    """
    from joint_split_schedule import load
    if (not isinstance(incumbent, tuple) or len(incumbent) != 2 or
            incumbent[0] not in DIGESTS or incumbent[1] not in SCHEDULES):
        raise ValueError("invalid incumbent kernel or schedule")
    if not isinstance(schedules, dict) or any(k not in SCHEDULES for k in schedules):
        raise ValueError("unknown schedule in binding")
    rows = [] if price_artifact is None else price_artifact["fitted"]["candidates"]
    if not isinstance(rows, list):
        raise ValueError("expected fitted candidate rows")
    prices = {}
    for row in rows:
        key = (row["value_kernel"], row["schedule"])
        if key in prices:
            raise ValueError("duplicate kernel and schedule price")
        if key[0] not in DIGESTS or key[1] not in SCHEDULES:
            raise ValueError("unknown kernel or schedule price")
        prices[key] = row
    prices.setdefault(incumbent, dict(kernel_ticks=None, sd_ticks=None,
                                       pi_ticks=None, other_ticks=None))
    if incumbent[0] != STOCK:
        # Price absence must not erase an independently evidenced fallback.
        prices.setdefault((STOCK, incumbent[1]), dict(kernel_ticks=None,
            sd_ticks=None, pi_ticks=None, other_ticks=None))
    tables, rejected = {}, {}
    for name, path in schedules.items():
        try:
            tables[name] = load(path, cold_path, token)
        except (ValueError, OSError) as exc:
            rejected[name] = str(exc)
    if incumbent[1] not in tables:
        raise ValueError("incumbent schedule is unavailable or incompatible")
    prices = {key: row for key, row in prices.items() if key[1] in tables}
    selected_program, choice, audit = select(program, description, prices,
        incumbent, evidence, fold_table=fold_table, rdram_grant=rdram_grant,
        occupied=occupied)
    audit["rejected_schedules"] = rejected
    return selected_program, choice, audit, schedules[choice[1]], tables[choice[1]]
