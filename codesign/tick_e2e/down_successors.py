"""Compile one ordered, admitted transfer group to local successor ordinals."""


def successors(requests, *, landing_bytes, scratch_bytes):
    if not requests or len({r.id for r in requests}) != len(requests):
        raise ValueError("expected a nonempty group with unique IDs")
    for request in requests:
        b = request.band
        if (request.known_after != requests[0].known_after or
                b.sd_bytes > scratch_bytes or b.pi_bytes > landing_bytes or
                not 0 < b.valid_bytes <= b.pi_bytes <= b.sd_bytes or not request.consumers):
            raise ValueError("transfer outside admitted group or capacity")
    # The terminal ordinal equals the group length and encodes no successor.
    return tuple(range(1, len(requests)+1))


# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
