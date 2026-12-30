"""Bind a checked joint head landing to the existing ordinary reader."""

from dataclasses import dataclass
import json
import re

from active_experts import REVISION
from planned_resident_build import PACKED_HASH
from resident_frequency_build import edit

ARENA = "jp_landing_arena"
LANDING = "hp_second"
CAPACITY = 0x10000
ALIGNMENT = 0x800
MAX_OFFSET = 0x840
EXTENT = CAPACITY + MAX_OFFSET
ACTION_NAME = "jg_head_two"
OPCODES = {"PI_ISSUE", "PI_JOIN_RESTORE", "USE", "RELEASE"}
ATTENTION_ROLES = ("q", "k", "v", "o")


def stream(source, name):
    pattern = r"(static const struct jg_action " + name + r"\[\]\s*=\s*\{)(.*?)(\n\};)"
    match = re.search(pattern,source,re.S)
    if not match:
        raise ValueError(f"precision requires the warm {name} stream")
    return match


def actions_from(source, name):
    match = stream(source,name)
    rows = []
    for request,op,cart,ram,flags in re.findall(
            r"\{\s*(\d+),\s*JG_(\w+),\s*(\d+),\s*(\d+),\s*(\d+)\s*\}",match[2]):
        if int(flags):
            raise ValueError("unexpected head action flags")
        rows.append((int(request),op,int(cart),int(ram)))
    if len(rows)*2!=match[2].count("{")+match[2].count("}"):
        raise ValueError("unexpected head action syntax")
    return rows


@dataclass(frozen=True)
class Precision:
    arena: tuple
    landing: tuple
    actions: tuple
    q_actions: tuple
    other_actions: tuple = ()
    memory: object = None

    @property
    def offset(self):
        return self.landing[0]-self.arena[0]


def load(path, source, attention, *, image=PACKED_HASH):
    return bind_plan(json.loads(path.read_text()),source,attention,image=image)


def bind_plan(doc, source, attention, *, image=PACKED_HASH):
    identity = doc.get("schema"),doc.get("model"),doc.get("image"),doc.get("status")
    if identity!=("tick-precision-v1","V6",image,"link_candidate") or doc.get("revision")!=REVISION:
        raise ValueError("precision candidate must bind the V6 release and deployed packed image")
    homes = doc["homes"]
    if set(homes)!={ARENA,LANDING}:
        raise ValueError("precision requires exactly the linked envelope and landing")
    base,end = homes[ARENA]
    start,stop = homes[LANDING]
    if not (0x80000400<=base<=start<stop<=end<=0x80800000 and
            base%ALIGNMENT==0 and end-base==EXTENT and
            stop-start==CAPACITY and start%64==0 and
            (base^ (end-1))>>20==0):
        raise ValueError("precision landing exceeds the aligned same-bank envelope")
    unsupported = set(doc) - {"schema","model","revision","image","status","candidate",
                              "q4","q8","homes","actions","memory"}
    unsupported -= {role+"_actions" for role in ATTENTION_ROLES}
    if unsupported:
        raise ValueError("unsupported precision fields: " + ", ".join(sorted(unsupported)))
    memory = doc.get("memory")
    if memory is not None and (not isinstance(memory, dict) or
            type(memory.get("landing_count")) is not int or memory["landing_count"] not in (1, 2)):
        raise ValueError("invalid precision memory declaration")
    rams = memory["landing_count"] if memory else 2
    rows = warm_rows(doc["actions"],source,ACTION_NAME,rams=rams)
    overrides = {}
    for role in ATTENTION_ROLES:
        key = role+"_actions"
        if key in doc:
            if attention is None:
                raise ValueError(f"warm {role.upper()} plan requires the early-attention table binding")
            overrides[role] = warm_rows(doc[key],attention,f"jg_{role}_early",rams=rams)
    q = overrides.pop("q", ())
    return Precision((base,end),(start,stop),rows,q,tuple(overrides.items()),memory)


def attention_source(source, plan):
    """Only replace roles explicitly priced by the planner."""
    for role, rows in (("q",plan.q_actions), *plan.other_actions):
        source = action_source(source,rows,f"jg_{role}_early")
    return source


def warm_rows(raw, source, name, *, rams=2):
    """Check the bounded reader contract, including its single joined payload."""
    template = actions_from(source,name)
    count = sum(row[1]=="USE" for row in template)
    if not isinstance(raw,list) or not count or len(raw)!=4*count:
        raise ValueError(f"{name}: expected four resident PI actions per request")
    rows = []
    for row in raw:
        if (not isinstance(row,list) or len(row)!=4 or
            any(type(row[i]) is not int for i in (0,2,3)) or not isinstance(row[1],str) or
            row[1] not in OPCODES or row[0] not in range(count) or row[2]!=0 or row[3] not in range(rams)):
            raise ValueError(f"{name}: unsupported resident PI request, opcode or slot")
        rows.append(tuple(row))

    index = 0
    pending = None

    def take(request, opcode, ram=None):
        nonlocal index
        if index>=len(rows):
            raise ValueError(f"{name}: incomplete stream at {opcode} {request}")
        actual,op,_,slot = rows[index]
        if actual!=request or op!=opcode or (ram is not None and slot!=ram):
            raise ValueError(f"{name}: expected {opcode} for request {request} at action {index}")
        index += 1
        return slot

    for request in range(count):
        slot = take(request,"PI_ISSUE") if pending is None else pending
        take(request,"PI_JOIN_RESTORE",slot)
        pending = None
        if index<len(rows) and rows[index][1]=="PI_ISSUE":
            if request+1>=count:
                raise ValueError(f"{name}: successor after the final request")
            pending = take(request+1,"PI_ISSUE")
            if pending==slot:
                raise ValueError(f"{name}: early PI aliases the current consumer landing")
        take(request,"USE",slot)
        take(request,"RELEASE",slot)
    if index!=len(rows):
        raise ValueError(f"{name}: trailing resident PI actions")
    return tuple(rows)


def action_source(source, rows, name=ACTION_NAME):
    if not rows:
        return source
    match = stream(source,name)
    body = "".join(f"\n    {{{req},JG_{op},{cart},{ram},0}}," for req,op,cart,ram in rows)
    return source[:match.start(2)]+body+source[match.end(2):]


def apply(unit, source, plan):
    if unit.name!="native.c":
        return source
    offset = 0 if plan is None else plan.offset
    return edit(source,"static _Alignas(64) uint8_t hp_second[65536];",f"""
static _Alignas({ALIGNMENT}) uint8_t {ARENA}[{EXTENT}] __attribute__((used));
extern uint8_t {LANDING}[{CAPACITY}];
__asm__(".globl {LANDING}\\n"
        ".type {LANDING}, @object\\n"
        ".set {LANDING}, {ARENA} + {offset}\\n"
        ".size {LANDING}, {CAPACITY}\\n");
""")


def symbols(nm):
    result = {}
    for line in nm.splitlines():
        match = re.fullmatch(r"([0-9a-f]+) ([0-9a-f]+) [bBdD] (\w+)",line)
        if match:
            start,size,name = match.groups()
            result[name] = (int(start,16),int(start,16)+int(size,16))
    return result


def verify_link(nm, plan, *, scout_offset=0):
    found = symbols(nm)
    arena,landing = found[ARENA], found[LANDING]
    if plan is None:
        start=arena[0]+scout_offset
        if landing != (start,start+CAPACITY) or landing[1]>arena[1]:
            raise ValueError("scout landing is outside its linked envelope")
    elif (arena,landing)!=(plan.arena,plan.landing):
        raise ValueError("linked precision envelope or landing differs from the checked candidate")
    lo,hi = arena
    if hi-lo!=EXTENT or lo%ALIGNMENT or (lo^(hi-1))>>20:
        raise ValueError("linked precision envelope crosses its RDRAM bank")
    for name,(start,end) in found.items():
        if name not in (ARENA,LANDING) and lo<end and start<hi:
            raise ValueError(f"linked precision envelope overlaps {name}")
    return {name:[hex(p) for p in found[name]] for name in (ARENA,LANDING,"buffer")}


# Author · packed-lowering · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
