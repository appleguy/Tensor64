"""Specialize the existing ordinary native driver for a matched prompt pair."""

from dataclasses import dataclass
import re

from resident_b10_build import PROMPT
from resident_frequency_build import edit

TARGET = "tinybrain_joint_b10"
TAGS = {"fixed": ("TBJK", "tbjk29"), "early": ("TBJZ", "tbjz29")}


@dataclass(frozen=True)
class Workload:
    name: str
    prompt: tuple[int, ...]
    cap: int


B10 = Workload("b10", PROMPT, 11)


def check_selector(path, arm):
    source = path.read_text()
    match = re.search(r"static const volatile uint16_t jp_order\[12\].*?=\s*\{([0-9,\s]+)\}",
                      source, re.S)
    if not match:
        raise ValueError("prompt pair requires the generated linked jp_order table")
    ranks = tuple(int(rank) for rank in match[1].split(","))
    if len(ranks)!=12 or (any(ranks)!=(arm=="early")):
        raise ValueError("prompt tag and generated selector intervention disagree")


def constants(workload):
    return f"""enum {{
    JP_PROMPT_TOKENS={len(workload.prompt)},
    JP_STEP_CAP={workload.cap},
    JP_PHASES=1+JP_STEP_CAP,
    JP_BOUNDARIES=2+JP_PHASES
}};
"""


def bind_series(data, workload):
    """Bind the live token loop and its ledgers without changing transport identity."""
    # The ledger includes setup, all phases and the sample after the final decision.
    data = constants(workload) + data
    marker = "static const int prompt[]={"
    start = data.index(marker)
    end = data.index("};",start)
    data = data[:start]+marker+(",".join(map(str,workload.prompt)))+data[end:]
    data = edit(data, 'sizeof prompt/sizeof prompt[0]==23,"b18 prompt"',
                'sizeof prompt/sizeof prompt[0]==JP_PROMPT_TOKENS,"native prompt"')
    for key in ("mark","resident_mark","attention_mark","extra","snap","landed_mark"):
        data, count = re.subn(rf"\b{key}\[6\]", key+"[JP_BOUNDARIES]", data)
        if count != 1:
            raise ValueError(f"unexpected native ledger declaration for {key}")
    for key in ("clocks","rx_count","jv_counts"):
        data=edit(data,key+"[5]",key+"[JP_PHASES+1]")
    data = edit(data, "mr_records[4][12]", "mr_records[JP_PHASES][12]")
    if data.count("rh.phase>4")<4 or data.count("tokens[3]")!=2:
        raise ValueError("unexpected native phase or decision bounds")
    data = data.replace("rh.phase>4","rh.phase>JP_PHASES").replace("tokens[3]","tokens[JP_STEP_CAP]")
    data = data.replace("decode_three","decode_workload")
    data = edit(data, "*steps<3", "*steps<JP_STEP_CAP")
    data = edit(data, "tb_prompt_step(prompt,23)", "tb_prompt_step(prompt,JP_PROMPT_TOKENS)")
    data = edit(data, "(254+12*steps)", "(11*JP_PROMPT_TOKENS+1+12*steps)")
    data = edit(data, 'END,prompt=23,steps=%u,stop=%u,bad=0,drain=1,release=1\\n",steps,stop',
                'END,prompt=%u,steps=%u,stop=%u,bad=0,drain=1,release=1\\n",JP_PROMPT_TOKENS,steps,stop')
    data = edit(data, "t1=%d,t2=%d,t3=%d,",
                "".join(f"t{i+1}=%d," for i in range(workload.cap)))
    data = edit(data, "tokens[0],tokens[1],tokens[2],",
                "".join(f"tokens[{i}]," for i in range(workload.cap)))
    return data


def apply(data, workload, arm):
    tag, build_id = TAGS[arm]
    data = bind_series(data, workload)
    return (data.replace("TBJF,",tag+",").replace('"TBJF"',f'"{tag}"')
            .replace('"tbjf29"',f'"{build_id}"')
            .replace('"tinybrain_joint_fill"',f'"{TARGET}"')
            .replace(" b18",f" {workload.name}"))


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
