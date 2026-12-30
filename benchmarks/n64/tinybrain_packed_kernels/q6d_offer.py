"""Describe one eligible scheduled HALF-down epoch. No default or price change.

Call after checking the linked IMEM plan. The grant joins the *whole* sequence,
including the gaps. Each Invocation lists the activation traffic only. Retain
the ordinary weight, command, raw return, fold, cache and drain work. The page
remains a normal strip with entry 0. slab_pcs are internal SP launches.
"""
from dataclasses import dataclass

from codesign.tick_e2e.joint_programs import Invocation
from linked_pages_v8 import dmem, q6_down_choice
from q6d_resident import PIN


@dataclass(frozen=True)
class Offer:
    calls: tuple
    lease: tuple
    slab_pcs: tuple
    generation: int
    epoch: int


def _linked_run(program, visits):
    if program.get("strip_zhash") != PIN or q6_down_choice(program) != "scheduled":
        return False
    start, end, pc = (int(x, 16) for x in program["binding_backings"]["strip"])
    if start % 8 or not 0x80000000 <= start < end <= 0x80800000 or (end-start, pc) != (1720, 0):
        return False
    page, = (p for p in program["pages"] if p["id"] == "strip")
    if (page["size"], page["address"], page["pc"], page["backing"]) != (
            end-start, 0, pc, "tb_pk_strip_start"):
        return False

    wave, first = visits[0]["epoch"], visits[0]["request"]
    if type(wave) is not int or wave < 0 or type(first) is not int or first < 0:
        return False
    if tuple(map(tuple, program["epochs"][wave])) != (("down_q6", len(visits)),):
        return False
    # The caller must not filter away another SP user or an intervening drain.
    indices = [i for i, row in enumerate(program["visits"]) if row["epoch"] == wave]
    if len(indices) != len(visits) or indices[-1] - indices[0] + 1 != len(visits):
        return False
    if tuple(program["visits"][indices[0]:indices[-1]+1]) != visits:
        return False
    for i, row in enumerate(visits):
        if (row["request"], row["role"], row["op"], row["id"], row["impl"],
            row["backing"], row["pc"], row["constants"]) != (
                first+i, "down_q6", "project", "strip", "strip", start, 0, 32 if not i else 0):
            return False
        if row["load"] is not (i == 0):
            return False
    drains = program["drains"]
    if wave == 0 and first != 0:
        return False
    for index, last in ((wave-1, first-1), (wave, first+len(visits)-1)):
        if index >= 0:
            row = drains[index]
            if (row["epoch"], row["after"], row["invalidate"]) != (index, last, "low"):
                return False
    return True


def offer(*, program, role, visits, activation_phys, fanout, generation, epoch, live=()):
    """Return a conditional grant request, or None to keep ordinary Q6D.

    role is the HALF layer's roles.down descriptor, visits one complete linked
    epoch. epoch here is the fresh runtime DMEM grant ID, independent of the
    zero-based plan index. live is the union of other owners' ranges over the
    epoch. The caller still has to reserve both slices, identify every prepare
    by a new generation and enforce tb_pk_q6d_step/revoke/finish at runtime.
    """
    if type(fanout) is not int or fanout != 1:
        return None
    if any(type(v) is not int or not 0 < v <= 0xffffffff for v in (generation, epoch)):
        return None
    if (type(activation_phys) is not int or activation_phys % 16 or
            not 0 <= activation_phys <= 0x800000 - 0x690):  # whole tb_pk_input
        return None
    try:
        visits, live = tuple(visits), tuple(live)
        fields = ("lookup_role", "format", "bands", "rows", "cols", "valid_bytes", "padded_bytes")
        if tuple(role[k] for k in fields) != (7, 2, 12, 64, 512, 26880, 27136):
            return None
        if len(visits) != role["bands"] or not _linked_run(program, visits):
            return None
        layout = dmem("strip", 512, q6_down=True)
        lease = ((0, 0x120), (0x120, 0x240))
        if layout["activation"] != lease[0] or layout["weight"][0] != lease[1][1]:
            return None
        layout["activation1"] = lease[1]
        inputs = tuple((activation_phys + lo, lo, hi-lo) for lo, hi in lease)
        calls = tuple(Invocation("strip", dict(layout), live, inputs if i == 0 else ())
                      for i in range(len(visits)))
        if any(call.bind() is None for call in calls):
            return None
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return Offer(calls, lease, ((0, 0),) + ((0x5c, 0x5c),) * (len(calls)-1),
                 generation, epoch)


# rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
