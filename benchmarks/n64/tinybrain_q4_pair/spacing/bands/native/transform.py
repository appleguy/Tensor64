"""Opt in to native Q4 pair-major consumption after applying any transport patch.

Input is a pinned TinyBrain translation unit. Output goes to stdout or to the
caller as text. No files, dependencies, or transport hooks are changed in place.
"""
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
FAMILY = HERE.parents[2]


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected one core anchor: {old!r}")
    return text.replace(old, new, 1)


def transform(source):
    pair = (FAMILY/"q4_pair.h").read_text()
    pair = once(pair, '#include "../tinybrain/v8_blocks.h"\n', "")
    order = (FAMILY/"spacing/order.h").read_text()
    source = once(source, "#ifdef TB_V8\n_Static_assert((int)D",
                  "#ifdef TB_V8\n" + pair + order + (HERE/"whole.h").read_text()
                  + "#else\n#define TB_QKO_TYPE(count) BODY_TYPE\n#endif\n\n"
                  "#ifdef TB_V8\n_Static_assert((int)D")
    anchor = "    const int stride = row_size(type, cols);\n    /* A packed band"
    source = once(source, anchor, """#ifdef TB_V8
    const int q4_prompt = type == TB_Q4_K_PROMPT;
    if (q4_prompt) type = Q4_K;
    const int q4_whole = q4_prompt && tb_q4_native_jobs(jobs, count, cols);
#endif
""" + anchor)
    anchor = "#ifdef TB_V8\n        if (type == VALUE_STRIPE32)"
    source = once(source, anchor, """#ifdef TB_V8
        if (q4_whole)
            tb_q4_native_whole(data + skip, jobs, count, base, n, stride);
        else if (type == VALUE_STRIPE32)""")
    # Rewrite only the offered type at the current projection. The dual
    # successor type stays canonical, as do its destination, span and offset.
    starts = source.index("static int attention_rows(")
    end = source.index("\nstatic void route(", starts)
    attention = source[starts:end]
    for field, rows, count in (("q", "D", "count-first"),
                               ("k", "KV", "count"), ("o", "D", "count-first")):
        jobs = "jobs" if field == "k" else "jobs+first"
        args = f"l->{field}, D, {rows}, {jobs}, {count}, "
        pattern = r"((?:project_as|PROJECT_AFTER)\(" + re.escape(args) + r")BODY_TYPE"
        attention, changed = re.subn(pattern, rf"\g<1>TB_QKO_TYPE({count})", attention)
        if changed != 1:
            raise ValueError(f"expected one native Q/K/O call for {field}")
    return source[:starts] + attention + source[end:]


if __name__ == "__main__":
    sys.stdout.write(transform(sys.stdin.read()))
