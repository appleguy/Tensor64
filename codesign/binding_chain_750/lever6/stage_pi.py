"""Fail-closed, opt-in source staging, never edits the checked-in runtime."""
from __future__ import annotations


def once(src: str, old: str, new: str) -> str:
    if src.count(old) != 1:
        raise ValueError(f"staging anchor drift: {old[:90]!r}, matches={src.count(old)}")
    return src.replace(old, new, 1)


def probe_header(raw: bytes) -> bytes:
    text = raw.decode()
    # Preserve all existing ring, pass, fence, DMA/SD and reason events.
    # Add the original issue/complete stamps and expert register-start stamp.
    anchor = "    if (!(event==EV_FENCE_BEG || event==EV_FENCE_END ||\n"
    text = once(text, anchor,
        "    if (!(event==EV_PI_ISSUE || event==EV_PI_COMPLETE || event==90 || event==91 ||\n"
        "          event==EV_FENCE_BEG || event==EV_FENCE_END ||\n")
    # Existing 640/256 bounded observer covers two tokens only. Increase only
    # the opt-in journal, not the normal RDRAM ring or its ownership policy.
    text = once(text, "static g3_edge g3_edge_main[640], g3_edge_irq[256];",
                "static g3_edge g3_edge_main[1600], g3_edge_irq[512];")
    text = once(text, "g3_edge_init(&g3_edges,g3_edge_main,640,g3_edge_irq,256);",
                "g3_edge_init(&g3_edges,g3_edge_main,1600,g3_edge_irq,512);")
    return text.encode()


def probe_main(raw: str) -> str:
    if "g3_edge_event(90," in raw: raise ValueError("PI cause probe already staged")
    # The real builder inserts the g3_edge_event forward declaration and
    # existing detailed refusal events (85/86) after this source is staged.
    raw = once(raw,
        "    PI_REG_DRAM = w7_phys24(slot_ptr(k) + im->layer_bytes[l]);",
        "    g3_edge_event(90,(unsigned)k,0); /* before expert PI register writes */\n"
        "    PI_REG_DRAM = w7_phys24(slot_ptr(k) + im->layer_bytes[l]);")
    return once(raw,
        "    s->route_ready[next_pos] = 1;\n    enable_interrupts();",
        "    s->route_ready[next_pos] = 1;\n"
        "    g3_edge_event(91,next_pos,0); /* route became publishable */\n"
        "    enable_interrupts();")


def route_wakeup(raw: str) -> str:
    if "Only wake the already-interrupt-chained scheduler" in raw:
        raise ValueError("route wakeup already staged")
    start = "static void moe_routes_ready(void *ctx, unsigned next_pos, const uint8_t *routes, unsigned n) {"
    end = "#if X5V6_A2_ROUTER_DEFER\nstatic bool moe_route_defer"
    if raw.count(start) != 1 or raw.count(end) != 1:
        raise ValueError("route callback boundaries drift")
    left, tail = raw.split(start, 1)
    body, right = tail.split(end, 1)
    old = "    s->route_ready[next_pos] = 1;\n    enable_interrupts();"
    new = ("    s->route_ready[next_pos] = 1;\n    enable_interrupts();\n"
           "    /* Only wake the already-interrupt-chained scheduler after route publish.\n"
           "       No new DMA owner, no new slot, no change to arithmetic/order. */\n"
           "    if (p5_active && policy_irq(s->policy) && !chain.sd_hold)\n"
           "        chain_poll_guarded();")
    return left + start + once(body, old, new) + end + right
