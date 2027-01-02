"""Explicit whole-token device prices and elapsed phase types (microseconds)."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))
import pwd0  # noqa: E402


PHASES = ("dense", "expert", "head", "other")


def prompt_pi_join_margin_us(jobs, machine):
    """Score explicit first-token PI spans without altering physical service."""
    from geometry import PlacementError

    joins = 0
    for job in jobs:
        members = job.get("prompt_pi_join_members", 1)
        if type(members) is not int or members < 1 or (members > 1 and (
                job["resource"] != "PI" or job.get("starts") != 1)):
            raise PlacementError(f"invalid prompt PI join for {job['id']}")
        joins += members - 1
    if not joins:
        return 0.
    try:
        return joins * number(machine.get("pi", {}), "join_extra_us", positive=True)
    except ValueError as error:
        raise PlacementError("prompt PI join requires machine pi.join_extra_us") from error


def number(record, name, *, positive=False):
    value = record.get(name)
    if (type(value) not in (int, float) or not isfinite(value) or value < 0
            or positive and value == 0):
        raise ValueError(f"invalid or missing price: {name}")
    return value


@dataclass(frozen=True)
class TransferPrice:
    rate_MBps: float
    fixed_us: float
    handover_us: float
    irq_us: float | None
    cpu_us: float = 0.  # CPU time to ask for one transfer. 0: already inside the measured work, or not priced.
    queued: bool = True # False: the program has no transfer queue, so the CPU can ask only once the bus is idle.
    one_block_ahead: bool = False   # True: of the matrix after the one being launched, the program asks for the first block only.

    def occupancy(self, size):
        return self.fixed_us + size / self.rate_MBps


@dataclass(frozen=True)
class CardPrice:
    rate_MBps: float
    fixed_us: float
    jump_us: float | None
    cpu_us: float = 0.
    join_us: float | None = None    # Each list entry joined to the one before it. Then a piece can be used once its entry has ended. None: not possible.

    def occupancy(self, size, jump):
        return self.fixed_us + card_jump_us(self, int(bool(jump))) + size / self.rate_MBps


def card_jump_us(price, count, *, override=None):
    """A no-jump price cannot supply the cost of a sector discontinuity."""
    if not count:
        return 0
    if price.jump_us is None:
        raise ValueError("no measured SD jump price for this card class")
    return count * (price.jump_us if override is None else override)



def require_card_clock(selected, offered, source):
    if offered is not None:
        number({"sd_clock_mhz": offered}, "sd_clock_mhz", positive=True)
    if selected is None:
        return
    if offered is None:
        raise ValueError(f"missing card clock for {source}; plan requires {selected:g} MHz")
    if selected != offered:
        raise ValueError(f"card clock mismatch: plan requires {selected:g} MHz, "
                         f"{source} uses {offered:g} MHz")


class PriceTable(dict):
    """Cartridge bus prices by class. Slower than PWD0 is refused unless the plan names the old build it replays."""
    def __init__(self, replay_bus=None):
        super().__init__()
        self.replay_bus = replay_bus

    def __setitem__(self, name, price):
        if self.replay_bus is None:
            pwd0.require(price.rate_MBps, f"bus class {name!r}")
        super().__setitem__(name, price)


class BuildPrices:
    bank = None  # Card service beside bus reads, by cartridge memory bank. None: not priced.

    def __init__(self, description, machine):
        build = description.get("build")
        offers = machine.get("build_prices", {})
        plan_clock = description.get("sd_clock_mhz")
        machine_clock = machine.get("sd", {}).get("clock_mhz")
        if plan_clock is None:
            raise ValueError("the plan states no card clock; set sd_clock_mhz")
        number(description, "sd_clock_mhz", positive=True)
        if machine_clock is not None:
            require_card_clock(plan_clock, machine_clock, "machine card")
        clock = plan_clock
        self.pi = PriceTable(description.get("replay_bus"))
        for name, row in machine["pi"].get("classes", {}).items():
            self.pi[name] = TransferPrice(number(row, "rate_MBps", positive=True),
                                          number(row, "fixed_us"), number(row, "handover_us"),
                                          None if row["irq_us"] is None else number(row, "irq_us"))
        if build is None:
            self.profile = "legacy-machine"
            self.source = "legacy machine/descriptor price (unbound to build)"
            self.pi["default"] = TransferPrice(
                description.get("bus_MBps", machine.get("bus_MBps",49.75)),
                description.get("bus_start_us", machine["pi"]["min_start_us"]), 0., None)
            require_card_clock(clock, 100, "legacy SD profile")
            row = {**machine["sd"], **machine["sd"]["clocks"]["100"]}
            self.check_bank_clocks(description, clock)
            self.sd = {"default": CardPrice(row["rate_MBps"],row["fixed_us"],row["jump_us"])}
            return

        if build not in offers:
            raise ValueError(f"no price profile for build {build!r}")
        profile = offers[build]
        self.profile, self.source = build, profile["source"]
        if "sd_bank" in profile:
            self.bank = bank_price(profile["sd_bank"], machine)
            require_card_clock(clock, self.bank["clock_mhz"], f"bank class {profile['sd_bank']!r}")
        for name, row in profile["pi"].items():
            if "irq_us" not in row:
                raise ValueError(f"price profile {build} must explicitly price or mark IRQ unknown")
            irq = None if row["irq_us"] is None else number(row, "irq_us")
            self.pi[name] = TransferPrice(number(row, "rate_MBps", positive=True),
                                           number(row, "fixed_us"), number(row, "handover_us"), irq,
                                           number({"cpu_us": 0., **row}, "cpu_us"), row.get("queued", True), row.get("one_block_ahead", False))
            if self.pi[name].one_block_ahead not in (True, False):
                raise ValueError(f"price profile {build}: one_block_ahead is true or false")
            if self.pi[name].queued not in (True, False) or not self.pi[name].queued and not self.pi[name].cpu_us:
                raise ValueError(f"price profile {build}: transfers the CPU starts one by one need queued false and a cpu_us")
        self.sd = {}
        profile_clock = profile.get("sd_clock_mhz")
        if profile_clock is not None:
            require_card_clock(clock, profile_clock, f"build {build!r}")
        for name, row in profile["sd"].items():
            require_card_clock(clock, row.get("sd_clock_mhz", profile_clock),
                               f"build {build!r} SD class {name!r}")
            jump = None if "jump_us" in row and row["jump_us"] is None else number(row, "jump_us")
            self.sd[name] = CardPrice(number(row, "rate_MBps", positive=True),
                                      number(row, "fixed_us"), jump, number({"cpu_us": 0., **row}, "cpu_us"),
                                      number(row, "join_us") if "join_us" in row else None)
        self.check_bank_clocks(description, clock)
        stages = description["stages"]
        for stage in stages:
            if "phase" in stage and stage["phase"] not in PHASES:
                raise ValueError(f"stage {stage['op']} needs a typed elapsed phase from {PHASES}")
            for block in stage["blocks"]:
                self.transfer(block)
            if "sd_class" in stage and stage.get("sd_class","default") not in self.sd:
                raise ValueError(f"missing SD price for {stage['sd_class']!r}")
            for job in stage.get("program", ()):
                if job["resource"] == "SD":
                    self.read(dict(stage, sd_class=job.get("sd_class", "default")))

    @staticmethod
    def check_bank_clocks(description, clock):
        for stage in description.get("stages", ()):
            for job in stage.get("program", ()):
                if "bank_samples" in job:
                    require_card_clock(clock, job.get("sd_bank_clock_mhz"),
                                       f"bank price for {job['id']!r}")

    def transfer(self, block):
        try:
            return self.pi[block.get("pi_class","default")]
        except KeyError as problem:
            raise ValueError(f"block {block['name']} has no matching PI price ({problem})") from problem

    def read(self, stage):
        try:
            return self.sd[stage.get("sd_class","default")]
        except KeyError as problem:
            raise ValueError(f"stage {stage['op']} has no matching SD price ({problem})") from problem


def phase_errors(predicted, measured):
    """Compare identical elapsed partitions. Unobserved phases stay missing."""
    return {phase: (predicted[phase] - measured[phase]
                    if phase in predicted and phase in measured else None)
            for phase in PHASES}


_BANK_CLOCKS = {"r8-108": 100, "r8-216": 100, "groupf-133": 133}

def bank_price(key, machine):
    """One row of the shared cartridge bank table, checked."""
    from geometry import PlacementError

    row = machine.get("sd_bank_overlap", {}).get(key)
    if not row or not row.get("source"):
        raise PlacementError(f"missing sourced SD bank price {key}")
    periods = [row[k] for k in ("idle_us_sector", "same_us_sector", "other_us_sector")]
    mask = row.get("bank_mask")
    if (type(mask) is not int or mask <= 0 or
            any(not isfinite(period) or period <= 0 for period in periods)):
        raise PlacementError(f"invalid SD bank price {key}")
    source_clock = row.get("sd_clock_mhz", _BANK_CLOCKS.get(key))
    known_clock = _BANK_CLOCKS.get(key)
    if known_clock is not None:
        require_card_clock(known_clock, source_clock, f"bank class {key!r}")
    # rows: in words, with its source, why the open memory row changes no time here beyond these figures.
    return dict(bank_samples=periods, bank_mask=mask, clock_mhz=source_clock, **({"rows": row["rows"]} if row.get("rows") else {}))


def priced_banks(job, machine):
    """Resolve an SD job's profile from the shared cartridge bank table."""
    from geometry import PlacementError

    key = job["bank_class"]
    if (job["resource"] != "SD" or "bank_pi_from" not in job or not job.get("bytes") or job["bytes"] % 512 or
            type(job.get("cart_address")) is not int or job["cart_address"] < 0):
        raise PlacementError(f"invalid SD bank payload for {job['id']}")
    price = bank_price(key, machine)
    row = machine["sd_bank_overlap"][key]
    result = dict(job, bank_samples=price["bank_samples"], bank_mask=price["bank_mask"],
                  sd_bank_clock_mhz=price["clock_mhz"])
    if "small_same_bank" in row:
        small = row["small_same_bank"]
        number(small, "us_per_sector", positive=True)
        if type(small.get("max_pi_bytes")) is not int or small["max_pi_bytes"] <= 0:
            raise PlacementError(f"invalid small PI bank price for {key}")
        result["bank_small"] = small
    return result
