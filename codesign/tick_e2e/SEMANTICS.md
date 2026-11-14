# IR semantics for ISR and alternatives (t64-hw-sonnet, from codesign/event_sim/engine.py and reply.txt lines 574-646, 929)

## ISR (interrupt) semantics, as the historical Tick engine does it (engine.py _cpu_main/_interrupt)
- An ISR is an event on resource "cpu" with kind=isr, a fixed integer duration (CP0 ticks), and an arrival time that is NOT free: it is the completion time of its triggering event (a PI-completion edge: arrival = end of the PI transfer event it names via `triggered_by`).
- Priority: an ISR preempts the running CPU main-line operation at its arrival tick. The interrupted op keeps `remaining = duration - elapsed` and resumes after ISR exit; its span is split in the timeline (cpu span up to arrival, isr span, cpu span for the rest).
- ISR service order at equal ticks: ISR before main-line CPU issue (OrderedTick order ISR < COMPLETE < CPU as in engine.py).
- Completion-to-next-issue: work that depends on the PI completion (e.g. next weight issue) is ready at ISR exit, not at PI end.
- Preemption points: the replay and current single-ISR CP-SAT solver model exact mid-op preemption at ISR arrival. A nonempty `interruptible_at` marks an operation preemptible; neither implementation restricts preemption to its listed offsets. This differs from the checkpoint-restricted design in reply.txt lines 644-646. Do not use the current solver as evidence that declared checkpoints or their latency are modeled. An atomic op makes the ISR wait (reported as `isr_blocked_by_atomic`), never silently reordered.
- IR fields: event.kind in {op, isr}; event.triggered_by (event id); event.interruptible_at (ordered positive offsets, empty = atomic; currently treated as a preemptibility flag); event.priority (isr=1, main=0).

## Alternatives / presence
- An alternative group is a set of mutually exclusive implementations of one logical operation (e.g. transfer from RDRAM-resident vs cart PI, ring mode full vs split). IR: event.alt_group (str), event.alt_choice (str); exactly one choice per group is present in a schedule.
- Absent events: take no resource, have zero duration, and do not constrain successors; successors of an absent event inherit its predecessors (a dependency through an absent node is transitive), and memory leases of absent events are not created.
- Replay takes a `choices: dict[group, choice]` argument (default = the G3 baseline choice recorded in the IR); the CP-SAT backend uses presence literals over the same groups. Unknown or missing choice = error, never a silent default.
- Every alternative's duration comes from the same service provider (service_catalog) used by replay.

## Acceptance for this lane
Fixtures: (a) CPU op 100 ticks with an ISR of 20 ticks arriving at tick 30 -> cpu spans [0,30], isr [30,50], cpu [50,120]; (b) ISR arriving inside an atomic op waits with a recorded wait reason; (c) two-choice alt group where choosing the absent path removes its PI occupancy and shifts a successor earlier; (d) deterministic same-tick order.
