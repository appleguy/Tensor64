"""Conditional single-queue pipeline. All packet costs are integer durations."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PacketTime:
    sd: int
    pi: int
    use: int
    fence_pi: bool = False


def timeline(packets, *, pages, landings):
    """Run a known sequence. A zero SD duration denotes a resident packet.

    SD runs in demand order from admission, with a page held through PI
    completion. PI waits for SD and the destination's last consumer. An
    ordered consumer holds that landing until its complete use ends.
    """
    if any(type(n) is not int or n <= 0 for n in (pages, landings)):
        raise ValueError("positive queue and landing capacity required")
    freed = [0]*pages
    released = [0]*landings
    media = pi = use = posts = exposed = 0
    active = [0, 0, 0]
    for i,p in enumerate(packets):
        if any(type(t) is not int or t < 0 for t in (p.sd,p.pi,p.use)):
            raise ValueError("invalid packet duration")
        if p.sd:
            page = posts % pages
            media = max(media, freed[page]) + p.sd
            posts += 1
        destination = i % landings
        earliest = max(pi, released[destination], use if p.fence_pi else 0)
        ready = media if p.sd else 0
        exposed += max(0,ready-earliest)
        pi = max(earliest,ready) + p.pi
        if p.sd:
            freed[page] = pi
        use = max(pi,use) + p.use
        released[destination] = use
        active[0] += p.sd
        active[1] += p.pi
        active[2] += p.use
    return dict(elapsed=use, sd=active[0], pi=active[1], consumer=active[2],
                sd_wait_on_pi=exposed, posts=posts)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
