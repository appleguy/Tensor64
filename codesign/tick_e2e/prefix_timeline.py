"""Conditional single-queue pipeline. All packet costs are integer durations."""
from dataclasses import dataclass


@dataclass(frozen=True)
class PacketTime:
    sd: int
    pi: int
    use: int
    fence_pi: bool = False


@dataclass(frozen=True)
class RollingHostTime:
    """Host ticks outside modeled SD/PI service and consumer time."""
    publish_return: int = 0
    ready_entry: int = 0
    ready_return: int = 0
    pi_issue_return: int = 0
    pi_restore: int = 0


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
    media = pi = use = posts = exposed = pi_wait_on_use = 0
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
        pi_wait_on_use += max(0, pi - max(use, ready))
        use = max(pi,use) + p.use
        released[destination] = use
        active[0] += p.sd
        active[1] += p.pi
        active[2] += p.use
    return dict(elapsed=use, sd=active[0], pi=active[1], consumer=active[2],
                sd_wait_on_pi=exposed, pi_wait_on_use=pi_wait_on_use, posts=posts)


def action_timeline(packets, actions, *, pages, landings, retained=0, boundary=None,
                    boundary_ticks=0, publish_ticks=0, host_time=RollingHostTime(),
                    retained_prefix_ticks=None):
    """Price a verified rolling action stream with a resident prefix.

    Packet times price the device rails and ordered use. A prefix may keep
    only its first operation group resident. Prime the rolling suffix before
    the resident group, then continue its emitted actions after the fence.
    READY waits charge the serial host even when they check a future packet.
    Host prices apply to rolling actions. A measured prefix bracket may
    replace packet-priced elapsed time, with boundary ticks charged separately.
    """
    count = len(packets)
    if (any(type(n) is not int or n <= 0 for n in (pages, landings))
            or any(type(n) is not int or n < 0 for n in (retained, boundary_ticks, publish_ticks))
            or retained > count
            or (boundary is not None and (type(boundary) is not int or not 0 < boundary < count))
            or (retained not in (0, count) and retained != boundary)
            or (retained_prefix_ticks is not None and (
                type(retained_prefix_ticks) is not int or retained_prefix_ticks < 0
                or not 0 < retained < count))
            or any(type(t) is not int or t < 0 for t in vars(host_time).values())
            or host_time.publish_return > publish_ticks
            or any(type(t) is not int or t < 0 for p in packets for t in (p.sd, p.pi, p.use))):
        raise ValueError("invalid retained action geometry")
    if retained == count:
        resident = tuple(PacketTime(0, p.pi, p.use, p.fence_pi or i == boundary)
                         for i, p in enumerate(packets))
        priced = timeline(resident, pages=pages, landings=landings)
        return dict(elapsed=priced["elapsed"] + boundary_ticks, posts=0, sd_service=0,
                    sd_wait_on_pi=0, sd_wait_wanted=0, sd_wait_future=0,
                    pi_wait=priced["pi_wait_on_use"],
                    resident_pi_wait=priced["pi_wait_on_use"], sd_tail_wait=0,
                    last_post=0, last_sd_ready=0)

    stream = [row for row in actions if row[0] >= retained]
    if retained:
        prime = min(pages, count - retained)
        if [tuple(row[:2]) for row in stream[:prime]] != [
            (i, "SD_ISSUE") for i in range(retained, retained + prime)
        ]:
            raise ValueError("retained suffix does not prime the admitted window")
    else:
        prime = 0

    host = media = pi = posts = pi_wait = tail_wait = last_post = 0
    wanted_wait = future_wait = 0
    wanted = retained
    resident_pi_wait = sd_service = 0
    ready = {}
    for index, (ordinal, op, _, _) in enumerate(stream):
        if retained and index == prime:
            prefix = tuple(PacketTime(0, p.pi, p.use, p.fence_pi) for p in packets[:retained])
            priced = timeline(prefix, pages=pages, landings=landings)
            prefix_ticks = priced["elapsed"] if retained_prefix_ticks is None else retained_prefix_ticks
            host += prefix_ticks + boundary_ticks
            resident_pi_wait = priced["pi_wait_on_use"]
        packet = packets[ordinal]
        if op == "SD_ISSUE":
            host += publish_ticks - host_time.publish_return
            media = max(media, host) + packet.sd
            sd_service += packet.sd
            ready[ordinal] = media
            posts += 1
            last_post = host
            host += host_time.publish_return
        elif op == "SD_READY":
            host += host_time.ready_entry
            wait = max(0, ready[ordinal] - host)
            if ordinal == wanted:
                wanted_wait += wait
            else:
                future_wait += wait
            if posts == count - retained:
                tail_wait += wait
            host += wait + host_time.ready_return
        elif op == "PI_ISSUE":
            pi = host + packet.pi
            host += host_time.pi_issue_return
        elif op == "PI_JOIN_RESTORE":
            pi_wait += max(0, pi - host)
            host = max(pi, host) + host_time.pi_restore
        elif op == "USE":
            host += packet.use
        elif op == "RELEASE":
            wanted = ordinal + 1
            if not retained and boundary == ordinal + 1:
                host += boundary_ticks
        else:
            raise ValueError("unknown rolling action")
    if posts != count - retained:
        raise ValueError("incomplete rolling issue stream")
    return dict(elapsed=host, posts=posts, sd_service=sd_service,
                sd_wait_on_pi=wanted_wait + future_wait,
                sd_wait_wanted=wanted_wait, sd_wait_future=future_wait,
                pi_wait=pi_wait + resident_pi_wait, resident_pi_wait=resident_pi_wait,
                sd_tail_wait=tail_wait, last_post=last_post, last_sd_ready=media)


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
