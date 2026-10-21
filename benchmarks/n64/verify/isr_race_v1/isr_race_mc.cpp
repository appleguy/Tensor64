/* Explicit-state model check of the interrupt-chained PI ring (w7_chain.h / x5v4_chain.h): ANALYTIC (model check), never MEASURED.
 * The production headers run unchanged apart from a mechanical type substitution (sh_types.h): the CPU's loads and stores of
 * the shared words are the preemption points. Single-core interrupt model:
 *   main  = an explicit state machine of the ROM's pass loop (ring_pass_start + poll under masked interrupts, the wait loop at
 *           loop 0 with the stall predicate, the consumer's slot read, the x5v4 SD job). Masked sections are atomic against the
 *           ISR; the only hardware effect inside them is busy 1->0, injected at every busy read in the hw stub.
 *   env   = hw completion (busy->0, raise irq) at any time, and the ISR (w7_chain_isr, atomic) whenever irq is raised and main
 *           is not masked.
 *   inside the stall predicate (and the loop test before it) env steps may run before every shared load/store (hook).
 * The search is breadth-first over (memory, main pc), deduplicated, so a verdict is exhaustive for the stated bound and a
 * counterexample is a shortest unit-level schedule. One property per run (--prop). */
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_set>
#include <vector>
#include "sh_types.h"
#include CHAIN_HDR

void (*g_hook)() = nullptr;

static int PROP = 0;
static unsigned N = 6;
static int SPINS = 1, DRAIN_ROUNDS = 3, MAX_INJ = 3;
#define PASSES_PER_STEP (RING_LOADS_PER_STEP / RING_LAYERS_PER_GROUP * RING_LAYERS_PER_GROUP * RING_LOOPS_PER_GROUP)   /* 12 */
#define STEPS ((N + RING_LOADS_PER_STEP - 1) / RING_LOADS_PER_STEP)
#define TOTAL_PASSES (STEPS * PASSES_PER_STEP)

enum Pc { KICK, ARM, P_START, W_TEST, W_POLL, W_DRAIN, W_DRAIN_SD, ST_CONT, C_SET, C_CHECK, C_CLR, SDX, T_END, T_SD, FIN,
          SD_ENTER, SD_WAIT, SD_START, SD_Y1, SD_Y2, SD_END, SDX_RET, T_NEXT, DONE };
static const char *PCN[] = {"KICK", "ARM", "P_START", "W_TEST", "W_POLL", "W_DRAIN", "W_DRAIN_SD", "ST_CONT", "C_SET", "C_CHECK",
                            "C_CLR", "SDX", "T_END", "T_SD", "FIN", "SD_ENTER", "SD_WAIT", "SD_START", "SD_Y1", "SD_Y2", "SD_END", "SDX_RET", "T_NEXT", "DONE"};

struct World {
    w7_chain C;
    int hw_busy, hw_irq, hw_active, sd_running, sd_pending;
    int64_t hw_cur_k;
    int hw_writing[RING_SLOTS];
    int64_t slot_filled[RING_SLOTS], slot_reading[RING_SLOTS], slot_read_done[RING_SLOTS];
    int pc, pass, spin, drain, sdw, sd_ret, sd_force;
    uint32_t fin_now;
    uint32_t reach;                                   /* bit n set when REACH(n) happened on the path */
};
static World *W;
static std::string g_fail;
static std::string g_log;
static int g_hk;                                       /* index of the shared access inside the hooked region */

/* ---- nondeterminism: tape-driven replay ---- */
struct Ch { int val, n; };
static std::vector<Ch> tape;
static size_t tape_pos;
static int choose(int n) {
    if (tape_pos < tape.size()) return tape[tape_pos++].val;
    tape.push_back({0, n}); tape_pos++; return 0;
}
static bool next_tape() {
    while (!tape.empty() && tape.back().val + 1 >= tape.back().n) tape.pop_back();
    if (tape.empty()) return false;
    tape.back().val++; return true;
}

#define RAW(x) ((x).v)
#define FAIL(n, msg) do { if (g_fail.empty()) { g_fail = std::string("P") + std::to_string(n) + ": " + (msg); } } while (0)
#define CHK(n, cond, msg) do { if (PROP == (n) && !(cond)) FAIL(n, msg); } while (0)
#define REACH(n) do { W->reach |= 1u << (n); } while (0)

/* ---- hardware stub ---- */
static void hw_complete_locked() {
    unsigned s = ring_slot((uint64_t)W->hw_cur_k);
    W->hw_busy = 0; W->hw_active--; W->hw_writing[s] = 0; W->slot_filled[s] = W->hw_cur_k; W->hw_irq = 1;
    g_log += "{hw:done k=" + std::to_string(W->hw_cur_k) + "}";
}
static void inject_hw() {                              /* the DMA may finish just before this read of busy */
    if (W->hw_busy && choose(2)) hw_complete_locked();
}
static bool hw_dma_start(void *, uint64_t k) {
    inject_hw();
    unsigned s = ring_slot(k);
    if (W->hw_busy) { CHK(4, false, "dma_start attempted while PI busy"); return false; }
    CHK(4, !RAW(W->C.pending) && W->hw_active == 0, "PI start while the chain has a DMA in flight");
    CHK(5, W->slot_reading[s] == -1 && !W->hw_writing[s], "DMA into a slot the consumer is reading / a DMA is writing");
    if (k >= RING_SLOTS) {
        CHK(5, W->slot_read_done[s] >= (int64_t)k - (int64_t)RING_SLOTS, "DMA overwrites a slot whose previous load is not fully consumed");
        CHK(5, RAW(W->C.ring.finished[s]) >= (int64_t)k - (int64_t)RING_SLOTS, "DMA overwrites a slot the consumer has not released");
    }
#ifdef X5V4
    CHK(7, !RAW(W->C.sd_hold) && !W->sd_running, "PI DMA start during an SD job / with sd_hold set");
#endif
    W->hw_busy = 1; W->hw_active++; W->hw_cur_k = (int64_t)k; W->hw_writing[s] = 1;
    CHK(4, W->hw_active <= 1, "two DMAs active in hardware");
    return true;
}
static bool hw_dma_busy(void *) { inject_hw(); return W->hw_busy != 0; }
static void hw_dma_done(void *, uint64_t k) {
    unsigned s = ring_slot(k);
    CHK(5, W->slot_filled[s] == (int64_t)k && !W->hw_writing[s], "load finalized before its data is in the slot");
}
static const w7_chain_hw H = {nullptr, hw_dma_start, hw_dma_busy, hw_dma_done};
static void check_one_in_flight() {
    CHK(4, RAW(W->C.in_flight) <= 1 && RAW(W->C.max_in_flight) <= 1 && W->hw_active <= 1, "more than one DMA in flight");
}

/* ---- env steps ---- */
static void env_isr() {
    W->hw_irq = 0;
    g_log += "{isr}";
    bool issued = w7_chain_isr(&W->C, &H);
    if (issued) REACH(9);
    check_one_in_flight();
}
static void inject_env() {                             /* called by the hook: run env steps before this shared access */
    void (*saved)() = g_hook; g_hook = nullptr;
    int at = g_hk++;
    for (int i = 0; i < MAX_INJ; ++i) {
        int opt[3], k = 0;
        opt[k++] = 0;
        if (W->hw_busy) opt[k++] = 1;
        if (W->hw_irq) opt[k++] = 2;
        int c = opt[choose(k)];
        if (c == 0) break;
        g_log += "@access#" + std::to_string(at);
        if (c == 1) hw_complete_locked(); else env_isr();
    }
    g_hook = saved;
}

/* ---- main thread's calls ---- */
static void chain_poll() {
    uint32_t pi = W->C.poll_issued;
    w7_chain_poll(&W->C, &H);
    if (W->C.poll_issued != pi) REACH(10);
    check_one_in_flight();
}
static void hw_drain() { if (W->hw_busy) hw_complete_locked(); }       /* fairness: the hardware eventually completes */

static bool stalled_old(const w7_chain *c, uint32_t k) {                /* v2: finalized read FIRST */
#ifdef X5V4
    return c->finalized <= k && !c->pending && !c->sd_hold && !w7_chain_may_issue(c);
#else
    return c->finalized <= k && !c->pending && !w7_chain_may_issue(c);
#endif
}
static bool stall_pred(uint32_t id) {
    if (PROP == 1) return stalled_old(&W->C, id);
    return w7_chain_stalled(&W->C, id);
}

static void decode(unsigned p, unsigned &step, unsigned &g, unsigned &loop, unsigned &layer) {
    step = p / PASSES_PER_STEP; unsigned q = p % PASSES_PER_STEP; g = q / 4; loop = (q % 4) / 2; layer = q % 2;
}
static uint32_t id_of(unsigned p) { unsigned st, g, lp, ly; decode(p, st, g, lp, ly); return (uint32_t)ring_load_id(st, g, ly); }
static unsigned first_valid(unsigned p) { while (p < TOTAL_PASSES && id_of(p) >= N) ++p; return p; }
static uint32_t cur_id() { return id_of((unsigned)W->pass); }
static void next_pass() {                                               /* next pass of this token, else the token-end hook */
    unsigned q = first_valid((unsigned)W->pass + 1);
    if (q >= TOTAL_PASSES || q / PASSES_PER_STEP != (unsigned)W->pass / PASSES_PER_STEP) { W->pc = T_END; return; }
    W->pass = (int)q; W->pc = P_START;
}
#ifdef X5V4
static void enter_sd(int force, int ret) { W->sd_force = force; W->sd_ret = ret; W->pc = SD_ENTER; }
#endif

/* One atomic main-thread unit. */
static void main_unit() {
    World &w = *W;
    unsigned id = w.pass >= 0 && w.pass < (int)TOTAL_PASSES ? cur_id() : 0;
    g_log += std::string("main:") + PCN[w.pc] + "(pass=" + std::to_string(w.pass) + ")";
    switch (w.pc) {
    case KICK: chain_poll(); w.pc = ARM; break;
    case ARM:
#ifdef X5V4
        if (PROP != 3 && choose(2)) { w.sd_pending = 1; w.C.sd_hold = 1; g_log += "{sd armed}"; }
#endif
        { unsigned q = first_valid((unsigned)(w.pass + 1)); w.pass = (int)q; w.pc = P_START; }
        break;
    case P_START: {
        unsigned step, g, loop, layer; decode((unsigned)w.pass, step, g, loop, layer);
        ring_pass_start(&w.C.ring, step, g, loop, layer);
        w7_chain_poll(&w.C, &H); check_one_in_flight();
        w.spin = 0; w.drain = 0;
        w.pc = loop == 0 ? W_TEST : C_SET;
        break; }
    case W_TEST: {
        if (w.spin >= SPINS) { w.pc = W_DRAIN; w.drain = 0; break; }
        g_hk = 0; g_hook = inject_env;                                 /* preemptible at every shared access below */
        uint32_t f = w.C.finalized;
        bool fin_gt = f > id, st = false;
        if (!fin_gt) st = stall_pred(id);
        g_hook = nullptr;
        if (fin_gt) { w.pc = C_SET; break; }
        if (PROP == 3) CHK(3, st, "stopped=1 but the production predicate did not report the stall");
        if (st) {
            w.fin_now = RAW(w.C.finalized);
            g_log += "{stall reported fin_now=" + std::to_string(w.fin_now) + "}";
            w.drain = 0; w.pc = ST_CONT;
        } else w.pc = W_POLL;
        break; }
    case ST_CONT:                                                       /* fair continuation after a reported stall */
        if (w.drain < DRAIN_ROUNDS) { hw_drain(); chain_poll(); w.drain++; break; }
        {
            uint32_t fin_end = RAW(w.C.finalized);
            bool truth = w.fin_now <= id && fin_end <= id;
            CHK(1, truth, "stall reported although load k finalized (false stall)");
            CHK(2, truth, "stall reported although load k finalized (false stall)");
            CHK(3, truth, "stall reported although load k finalized (false stall)");
            CHK(6, false, "stall reported in a fair run");
            w.pc = DONE;
        }
        break;
    case W_POLL: chain_poll(); w.spin++; w.pc = W_TEST; break;
    case W_DRAIN:
        if (RAW(w.C.finalized) > id) { w.pc = C_SET; break; }
        if (w.drain >= DRAIN_ROUNDS) { CHK(6, false, "load never finalized although every DMA completed"); w.pc = DONE; break; }
#ifdef X5V4
        if (w.sd_pending) { enter_sd(1, W_DRAIN_SD); break; }
#endif
        hw_drain(); chain_poll(); w.drain++; break;
    case W_DRAIN_SD: hw_drain(); chain_poll(); w.drain++; w.pc = W_DRAIN; break;
    case SDX_RET: next_pass(); break;
    case C_SET: w.slot_reading[ring_slot(id)] = id; w.pc = C_CHECK; break;
    case C_CHECK: {
        unsigned s = ring_slot(id);
        CHK(5, RAW(w.C.finalized) > id, "consumer read load k before finalized > k");
        CHK(5, !w.hw_writing[s] && w.slot_filled[s] == (int64_t)id, "consumer read a slot a DMA is writing / that does not hold load k");
        w.pc = C_CLR; break; }
    case C_CLR: {
        unsigned s = ring_slot(id), rem = (unsigned)w.pass % 4, loop = rem / 2;
        w.slot_reading[s] = -1;
        if (loop + 1 == RING_LOOPS_PER_GROUP) w.slot_read_done[s] = id;
        w.pc = SDX; break; }
    case SDX:
#ifdef X5V4
        if (w.sd_pending && choose(2)) { enter_sd(0, SDX_RET); break; }
#endif
        next_pass(); break;
    case T_END:
        ring_token_end(&w.C.ring); w7_chain_poll(&w.C, &H); check_one_in_flight();
        w.pc = T_SD; break;
    case T_SD:
#ifdef X5V4
        if (w.sd_pending) { enter_sd(1, T_NEXT); break; }
#endif
        w.pc = T_NEXT; break;
    case T_NEXT: w.pc = first_valid((unsigned)w.pass + 1) >= TOTAL_PASSES ? FIN : ARM; break;
    case FIN:
        hw_drain(); chain_poll();
        CHK(6, RAW(w.C.finalized) == N && RAW(w.C.next_load) == N && RAW(w.C.pending) == 0 && RAW(w.C.in_flight) == 0,
            "run ended with loads outstanding");
        check_one_in_flight();
        REACH(8); w.pc = DONE; break;
#ifdef X5V4
    case SD_ENTER:
        if (!w.sd_pending) { w.pc = w.sd_ret; break; }
        chain_poll();
        if (RAW(w.C.pending)) { if (!w.sd_force) { w.pc = w.sd_ret; break; } w.sdw = 0; w.pc = SD_WAIT; }
        else w.pc = SD_START;
        break;
    case SD_WAIT:
        if (!RAW(w.C.pending)) { w.pc = SD_START; break; }
        if (w.sdw >= DRAIN_ROUNDS) { CHK(6, false, "SD deadline: PI never went idle"); w.pc = DONE; break; }
        hw_drain(); chain_poll(); w.sdw++; break;
    case SD_START:
        CHK(7, !w.hw_busy && !RAW(w.C.pending) && w.hw_active == 0, "SD read started while the PI was busy");
        w.sd_running = 1; REACH(11); w.pc = SD_Y1; break;
    case SD_Y1: w.pc = SD_Y2; break;                                    /* SD reads in progress: env steps may run */
    case SD_Y2: CHK(7, !w.hw_busy && w.hw_active == 0, "a PI DMA was active during the SD read"); w.pc = SD_END; break;
    case SD_END:
        w.sd_running = 0; w.sd_pending = 0; w.C.sd_hold = 0; chain_poll(); w.pc = w.sd_ret; break;
#endif
    default: break;
    }
}

static void normalise(World &w) {                                       /* drop statistics counters from the state key */
    w.C.isr_issued = w.C.poll_issued = w.C.isr_completed = w.C.poll_completed = w.C.isr_stale = 0;
    w.sd_force = w.pc == SD_ENTER || w.pc == SD_WAIT ? w.sd_force : 0;
}

struct Node { World w; int parent; std::string label; };
static std::vector<Node> nodes;
static std::unordered_set<std::string> seen;
static uint32_t reach_all;

static int report_trace(int idx) {
    std::vector<int> path;
    for (int i = idx; i > 0; i = nodes[(size_t)i].parent) path.push_back(i);
    int step = 0;
    for (size_t j = path.size(); j-- > 0;) std::printf("  %2d. %s\n", ++step, nodes[(size_t)path[j]].label.c_str());
    return step;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--prop") && i + 1 < argc) PROP = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--loads") && i + 1 < argc) N = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--spins") && i + 1 < argc) SPINS = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--drain") && i + 1 < argc) DRAIN_ROUNDS = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--inj") && i + 1 < argc) MAX_INJ = atoi(argv[++i]);
    }
    auto t0 = std::chrono::steady_clock::now();
    static World init;
    memset((void *)&init, 0, sizeof init);
    W = &init;
    w7_chain_init(&init.C, N);
    for (unsigned i = 0; i < RING_SLOTS; ++i) init.slot_filled[i] = init.slot_reading[i] = init.slot_read_done[i] = -1;
    init.hw_cur_k = -1;
    if (PROP == 3) init.C.stopped = 1;                                   /* stop before load 0 (and so any load) issues */
    init.pc = KICK; init.pass = -1;
    nodes.push_back({init, 0, "init"});
    seen.insert(std::string((const char *)&init, sizeof init));
    std::string failmsg; int failidx = -1; std::string failtail;
    for (size_t qi = 0; qi < nodes.size() && failidx < 0; ++qi) {
        World base = nodes[qi].w;
        reach_all |= base.reach;
        if (base.pc == DONE) continue;
        for (int act = 0; act < 3 && failidx < 0; ++act) {
            if (act == 1 && !base.hw_busy) continue;
            if (act == 2 && !base.hw_irq) continue;
            tape.clear();
            do {
                tape_pos = 0; g_fail.clear(); g_log.clear();
                World w = base; W = &w;
                if (act == 0) main_unit();
                else if (act == 1) hw_complete_locked();
                else env_isr();
                g_hook = nullptr;
                W = &init;
                if (!g_fail.empty()) { failmsg = g_fail; failtail = g_log; failidx = (int)qi; break; }
                normalise(w);
                std::string key((const char *)&w, sizeof w);
                if (seen.insert(key).second) nodes.push_back({w, (int)qi, (act == 0 ? "" : std::string("env:")) + g_log});
            } while (next_tape());
        }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (auto &n : nodes) reach_all |= n.w.reach;
    const char *chain =
#ifdef X5V4
        "x5v4";
#else
        "w7";
#endif
    if (PROP >= 8) {
        unsigned bit = (unsigned)PROP;
        std::printf("RESULT chain=%s prop=%d loads=%u verdict=%s states=%zu secs=%.2f\n", chain, PROP, N,
                    (reach_all >> bit) & 1 ? "REACHABLE" : "UNREACHABLE", nodes.size(), secs);
        return 0;
    }
    if (failidx >= 0) {
        std::printf("RESULT chain=%s prop=%d loads=%u verdict=COUNTEREXAMPLE states=%zu secs=%.2f\n", chain, PROP, N, nodes.size(), secs);
        std::printf("violation: %s\ntrace (unit-level schedule; {..} = env steps injected inside the unit):\n", failmsg.c_str());
        report_trace(failidx);
        std::printf("  -> %s\n", failtail.c_str());
        return 0;
    }
    std::printf("RESULT chain=%s prop=%d loads=%u verdict=VERIFIED states=%zu secs=%.2f\n", chain, PROP, N, nodes.size(), secs);
    return 0;
}
