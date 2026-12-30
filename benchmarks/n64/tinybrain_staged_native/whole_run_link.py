"""Reproduce the measured executable, including any reserved b10 text slot."""
import shlex

STALE_WHOLE_LINK = 79


def recipe_flags(row):
    flags = ["--reference-rom", row["measured_reference"],
             "--whole-run-symbols", row["final_symbols"]]
    placement = row["text_placement"]
    if placement is not None:
        offset = placement.get("offset") if isinstance(placement, dict) else None
        if (type(offset) is not int or offset not in (0, 1024) or
                placement != dict(schema="b10-exec-down-v1", reservation=1024, offset=offset)):
            raise ValueError("unknown b10 exec_down placement")
        flags += ["--b10-exec-offset", str(offset)]
    return flags


def b10_link(args, sdk, *, offset):
    """Move only exec_down within a constant 0x680-byte slot on stock V."""
    from bank_link import redirect
    # Preserve the SDK's original order before and after exec_down. Both
    # variants put 1024 bytes of padding in the slot, split around the code.
    rows = f"""build/native.o(.text.*) build/v8_staged_file.o(.text.*)
        build/tinybrain.o(.text.v8_lookup .text.exec_lookup .text.exec_release
            .text.exec_drain .text.exec_project .text.route .text.exec_read
            .text.project_as.constprop.1 .text.jv_fetch_down .text.norm
            .text.fetch_projection .text.project_matrix)
        . = . + {offset:#x}; build/tinybrain.o(.text.exec_down)
        . = . + {1024-offset:#x}; *(.text.*)"""
    cmd = redirect(args, sdk, [], before_ctors=True)
    i = cmd.index("staged") - 1
    marker = "awk -v insert="
    if cmd[i].count(marker) != 1 or cmd[i].count("{print insert}") != 1:
        raise ValueError("unexpected SDK linker stream")
    cmd[i] = cmd[i].replace(marker, "awk -v rows=" + shlex.quote(" ".join(rows.split())) +
                            " -v insert=").replace(
        "{print insert}", "{print insert} /^[[:space:]]*[*][(][.]text[.][*][)]/{print rows;next}")
    return cmd


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
