"""Every timing knob has a locator and a planning prior, never an implied CI."""
from dataclasses import asdict, dataclass

NEC = "NEC U10504EJ7V0UMJ1, 7th ed (2000)"
SGI = "SGI RSP Guide, cover v1.1 / footers rev1.0 (1996)"


@dataclass(frozen=True)
class Prior:
    point: int
    low: int
    high: int
    source: str
    evidence: str = "ANALYTIC unmeasured planning prior"

    def __post_init__(self):
        if any(type(x) is not int for x in (self.point, self.low, self.high)):
            raise ValueError("integer cycles required")
        if not 0 <= self.low <= self.point <= self.high:
            raise ValueError("prior must satisfy 0 <= low <= point <= high")


@dataclass(frozen=True)
class CPUParameters:
    i_fill: Prior = Prior(40, 1, 400, NEC + " §4.6.3, §11; system cost unknown")
    d_fill: Prior = Prior(40, 1, 400, NEC + " §4.6.6, §11; system cost unknown")
    writeback: Prior = Prior(40, 1, 400, NEC + " §11 data store miss; system cost unknown")
    uncached: Prior = Prior(80, 1, 800, NEC + " §11; KSEG1 system cost unknown")
    cache_op: Prior = Prior(1, 0, 100, NEC + " §4.6 cache-operation interlock")
    mult_stall: Prior = Prior(5, 5, 5, NEC + " table 3-12, p76", "ANALYTIC vendor documented")
    dmult_stall: Prior = Prior(8, 8, 8, NEC + " table 3-12", "ANALYTIC vendor documented")
    div_stall: Prior = Prior(37, 37, 37, NEC + " table 3-12", "ANALYTIC vendor documented")
    ddiv_stall: Prior = Prior(69, 69, 69, NEC + " table 3-12", "ANALYTIC vendor documented")
    eret_stall: Prior = Prior(2, 2, 2, NEC + " §4.5 ERET, p99", "ANALYTIC vendor documented")


@dataclass(frozen=True)
class RSPParameters:
    vector_ready: Prior = Prior(4, 4, 4, SGI + " p43 rule1", "ANALYTIC vendor documented")
    scalar_load_ready: Prior = Prior(3, 3, 3, SGI + " p43 rule2", "ANALYTIC vendor documented")
    scalar_alu_ready: Prior = Prior(1, 1, 1, SGI + " p44 bypass", "ANALYTIC vendor documented")
    acc_ready: Prior = Prior(1, 1, 4, SGI + " accumulator semantics pp35-37; forwarding unmeasured")
    flags_ready: Prior = Prior(1, 1, 4, SGI + " VCC select p85; other flag paths unmeasured")
    branch_bubble: Prior = Prior(1, 1, 1, SGI + " p43 rule5", "ANALYTIC vendor documented")
    load_store_bubble: Prior = Prior(1, 1, 1, SGI + " p43 rule3", "ANALYTIC vendor documented")
    dmem_bank_bytes: Prior = Prior(8, 1, 16, "ANALYTIC bank sensitivity hypothesis; not an established RSP bank map")
    dmem_bank_penalty: Prior = Prior(0, 0, 4, "ANALYTIC optional consecutive-access bank hypothesis; no PHYS fit")
    dmem_unaligned_penalty: Prior = Prior(0, 0, 4, SGI + " vector memory pp47-55; opcode/address dependent, not calibrated")


def manifest(parameters):
    return {name: asdict(value) for name, value in vars(parameters).items()}


RESIDUALS = (
    "UNCLEAN: priors uncalibrated; ranges are sensitivity envelopes, not confidence intervals",
    "No fitted PI/SP/RI arbitration, refresh, VI/AI/DP contention, or DMA coherency oracle",
    "Timing only: no vector arithmetic, saturation, partial-lane or wrong-value reproduction",
    "Dynamic traces require exact branch outcomes/addresses; no exceptions or TLB translation",
)
