"""r7 observer paths decoded from the ROM-embedded linked ELF."""
from fractions import Fraction

CPU_CYCLE_PS = Fraction(32000, 3)
# Addresses are from the PT_LOAD segment of ROM 740533cac309, not the
# subsequently rebuilt probe-standard.elf. The paths include delay slots.
SOLO_HEAD = (0x14450, 0x14454, 0x14490, 0x14494, 0x14498, 0x144A4, 0x144A8, 0x144AC,
             0x144B0, 0x144B4, 0x144B8, 0x144BC, 0x144C0, 0x144C4, 0x144C8, 0x14190,
             0x14194, 0x14198, 0x1419C, 0x141A0, 0x141A4, 0x141A8, 0x141AC, 0x14658,
             0x1465C, 0x14660, 0x1452C)
IRQ_HEAD = (0x14450, 0x14454, 0x14458, 0x1445C, 0x14464, 0x14468, 0x1446C, 0x14470, 0x14474,
            0x142F0, 0x142F4, 0x142F8, 0x142FC, 0x14300, 0x14304, 0x14308, 0x1430C,
            0x14310, 0x14314, 0x143B0, 0x143B4, 0x143B8, 0x143C0, 0x143C4)
PI_ONLY_TAIL = (0x143CC, 0x143D0, 0x143D4, 0x143D8, 0x143DC, 0x143E0, 0x143E4)
SP_ONLY_HEAD = SOLO_HEAD[:5] + (0x1449C, 0x144A0) + SOLO_HEAD[10:20] + (0x14578, 0x1457C)
SP_WITH_PI_HEAD = IRQ_HEAD + (0x143C8, 0x14428, 0x1442C)
SP_SAMPLE = (0x144F0, 0x144F4, 0x144F8, 0x144FC, 0x14500)
SP_BUSY_TAIL = (0x14650, 0x14654, 0x14510, 0x14514, 0x14518, 0x1451C, 0x14520,
                0x14524, 0x14528, 0x1452C)
SP_CLEAR_TAIL = (0x14504, 0x14508, 0x1450C) + SP_BUSY_TAIL[2:]
SP_SEEN_TAIL = (0x14580, 0x14584, 0x14588, 0x14440, 0x14444, 0x14448, 0x14530)
PI_STATUS = 0x142F4
SP_STATUS = 0x144F4

# SP status stops after the first HALTED observation. PI IRQ-path
# progress_pi only inspects the cached chain state; no polled-path second read.
def issue_cycles(pi, sp):
    if not sp:
        return len(IRQ_HEAD + PI_ONLY_TAIL) - 1 - len(SOLO_HEAD) if pi else 0
    prefix = SP_WITH_PI_HEAD if pi else SP_ONLY_HEAD
    return len(prefix + SP_SAMPLE + SP_BUSY_TAIL) - 1 - int(pi) - len(SOLO_HEAD)


def step(job, case, offset, prev):
    base = f"obs/{offset}"
    pi, sp = int(case["pi"]), int(case["sp"])
    if pi:
        prev = job(f"{base}/pi-status", "mmio_pi_status", "cpu", [prev], io_address=0x04600010)
        cycles = issue_cycles(True,False)
        prev = job(f"{base}/pi-instructions", f"observer_cycles_{cycles}", "cpu", [prev])
    if sp:
        prev = job(f"{base}/sp-status", "mmio_sp_status", "cpu", [prev], observe_flag="sp/halt",
                   latch_flag="obs/sp-seen", unless_flag="obs/sp-seen", io_address=0x04040010)
        cycles = issue_cycles(bool(pi),True) - (issue_cycles(True,False) if pi else 0)
        price = "observer_paired_issue" if pi and case.get("measured_observer") else f"observer_cycles_{cycles}"
        prev = job(f"{base}/sp-instructions", price, "cpu", [prev],
                   unless_flag="obs/sp-seen")
    return prev


def install(model):
    # The values are prior scenarios for diagnosis only. Each register remains
    # independent until observer arm A isolates its latency on the console.
    source = "unmeasured per register; MIRLO con_model.h generic RCP word-read prior, 24 CPU cycles"
    for reg in ("pi", "sp"):
        model.machine["prices"][f"mmio_{reg}_status"] = {
            "memory": False,
            "duration_ps": dict(value=256000, low=0, high=32 * 21334, source=source),
        }
    for pi, sp in ((True,False), (False,True), (True,True)):
        cycles = issue_cycles(pi,sp) - (issue_cycles(True,False) if pi and sp else 0)
        model._price(f"observer_cycles_{cycles}", round(cycles * CPU_CYCLE_PS),
                     "r7 linked CPU IR, issue count beyond the normalized solo step")


def install_measured(model, costs):
    """Apply effective A-arm path differences without charging issue twice."""
    install(model)
    pi_issue = Fraction(issue_cycles(True, False), 2)
    sp_issue = Fraction(issue_cycles(False, True), 2)
    for reg, issue in (("pi", pi_issue), ("sp", sp_issue)):
        model._price(f"mmio_{reg}_status", round((costs[reg]-issue) * 10**12 / 46875000),
                     "console observer A matched effective path delta minus nominal r7 issue")
    # The paired path has its own measured effective issue premium. Keep
    # either register's charge identical when both are sampled.
    paired = costs["both"] - costs["pi"] - costs["sp"] + sp_issue
    model._price("observer_paired_issue", round(paired * 10**12 / 46875000),
                 "console observer A combined path delta after separate read residuals and PI issue")
