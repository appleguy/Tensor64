"""Emit a standalone V6OP validator for a remote runner with no checkout."""
from emit import ARMS, HERE, base, derived, once, source


def standalone():
    # Resolve the ordered immutable cuts on the build host, including both
    # split O bands. Only literal addresses and the parsers travel to HW.
    layer = base.donor.layer
    scope = {k: getattr(layer, k) for k in ("RELOC", "TRAIN", "cuts", "pinned")}
    scope["__name__"] = "geometry"
    text = once(base.donor.pinned_layer("check_receipt.py"),
                "from emit import RELOC, TRAIN, cuts, pinned", "")
    exec(text, scope)
    plan = scope["qkv_expected"]()+tuple(scope["expected"]())
    text = text[:text.index("def expected()")] + text[text.index("def parse(lines, mode):"):]
    text = once(text.split('if __name__')[0], "qkv_expected()+tuple(expected())", repr(plan))
    text = once(text, 'ARMS="frrfrffrfr"', f'ARMS="{ARMS}"')
    text = text.replace("V6QL,", "V6OP,").replace("v6ql28", "v6op28")

    concurrent = base.pinned("check_receipt.py").split('if __name__')[0]
    concurrent = concurrent[concurrent.index("def fields("):].replace("V6QC,", "V6OP,")
    concurrent = once(concurrent, "def validate(lines,mode):", "def inspect_case(lines,mode,case_id):")
    concurrent = once(concurrent, "base_checker()(", "parse(")
    concurrent = once(concurrent, 'diagnosis=parsed["cases"][9]', 'diagnosis=parsed["cases"][case_id]')
    concurrent = once(concurrent, 'line.startswith("V6OP,CASE,id=9,")',
                      'line.startswith(f"V6OP,CASE,id={case_id},")')
    concurrent = once(concurrent, 'if line.startswith(extra[1])',
                      'if line.startswith(f"{extra[1]}id={case_id},")')
    concurrent = once(concurrent, '[(9,b) for b in range(16)]', '[(case_id,b) for b in range(16)]')
    paired = derived(source("check_receipt.py")).split('if __name__')[0]
    paired = paired[paired.index("\ndef validate(lines,mode):"):]
    paired = once(paired, "def validate(lines,mode):", "def paired(lines,mode):")
    paired = once(paired, "inspect=checker()", "inspect=inspect_case")
    local = (HERE/"check_receipt.py").read_text()
    local = local[local.index("END = "):local.index("def reader()")] + local[local.index("def check_band("):]
    local = once(local, "result = reader()(", "result = paired(")
    return "\n".join((text, concurrent, paired, local))


if __name__ == "__main__":
    print(standalone())
