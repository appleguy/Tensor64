"""Explicit whole-token device prices and elapsed phase types (microseconds)."""
from dataclasses import dataclass
from math import isfinite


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

    def occupancy(self, size):
        return self.fixed_us + size / self.rate_MBps


@dataclass(frozen=True)
class CardPrice:
    rate_MBps: float
    fixed_us: float
    jump_us: float

    def occupancy(self, size, jump):
        return self.fixed_us + (self.jump_us if jump else 0) + size / self.rate_MBps


class BuildPrices:
    def __init__(self, description, machine):
        build = description.get("build")
        offers = machine.get("build_prices", {})
        self.pi = {}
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
            row = {**machine["sd"], **machine["sd"]["clocks"]["100"]}
            self.sd = {"default": CardPrice(row["rate_MBps"],row["fixed_us"],row["jump_us"])}
            return

        if build not in offers:
            raise ValueError(f"no price profile for build {build!r}")
        profile = offers[build]
        self.profile, self.source = build, profile["source"]
        for name, row in profile["pi"].items():
            if "irq_us" not in row:
                raise ValueError(f"price profile {build} must explicitly price or mark IRQ unknown")
            irq = None if row["irq_us"] is None else number(row, "irq_us")
            self.pi[name] = TransferPrice(number(row, "rate_MBps", positive=True),
                                           number(row, "fixed_us"), number(row, "handover_us"), irq)
        self.sd = {}
        for name, row in profile["sd"].items():
            self.sd[name] = CardPrice(number(row, "rate_MBps", positive=True),
                                      number(row, "fixed_us"), number(row, "jump_us"))
        stages = description["stages"]
        for stage in stages:
            if "phase" in stage and stage["phase"] not in PHASES:
                raise ValueError(f"stage {stage['op']} needs a typed elapsed phase from {PHASES}")
            for block in stage["blocks"]:
                self.transfer(block)
            if "sd_class" in stage and stage.get("sd_class","default") not in self.sd:
                raise ValueError(f"missing SD price for {stage['sd_class']!r}")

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


def priced_banks(job, machine):
    """Resolve an SD job's profile from the shared cartridge bank table."""
    from geometry import PlacementError

    key = job["bank_class"]
    row = machine.get("sd_bank_overlap", {}).get(key)
    if job["resource"] != "SD" or not row or not row.get("source"):
        raise PlacementError(f"missing sourced SD bank price {key}")
    periods = [row[k] for k in ("idle_us_sector", "same_us_sector", "other_us_sector")]
    mask = row.get("bank_mask")
    if (type(mask) is not int or mask <= 0 or
            any(not isfinite(period) or period <= 0 for period in periods) or
            "bank_pi_from" not in job or not job.get("bytes") or job["bytes"] % 512 or
            type(job.get("cart_address")) is not int or job["cart_address"] < 0):
        raise PlacementError(f"invalid SD bank payload for {job['id']}")
    result = dict(job, bank_samples=periods, bank_mask=mask)
    if "small_same_bank" in row:
        small = row["small_same_bank"]
        number(small, "us_per_sector", positive=True)
        if type(small.get("max_pi_bytes")) is not int or small["max_pi_bytes"] <= 0:
            raise PlacementError(f"invalid small PI bank price for {key}")
        result["bank_small"] = small
    return result
