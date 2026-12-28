/* Host-only fault injection for the actual exit wrapper. */
#include <assert.h>
#include <setjmp.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DRAIN_HOST 1
#define TICKS_FROM_MS(ms) ((ms) / 50u)
#define PI_STATUS next_status()
#define KEY 0x1fff0010u
struct observation { uint32_t tuple, pi, armed; };
static uint32_t profile_boot = 0x03071240u;
static int release, reopen;
static bool cleanup_blocked, irq;
static uint32_t seq[3], ticks, addr, data_written;
static unsigned reads, writes;
static jmp_buf stopped;
static const char *fault;
static uint32_t stopped_pi;

static uint32_t *next_status(void)
{
    assert(reads < 10);
    unsigned i = reads++;
    return seq + (i < 2 ? i : 2);
}
static uint32_t count_read(void) { return ticks++; }
static bool profile_cart_irq_enabled(void) { return irq; }
static void set_CART_interrupt(bool enabled) { irq = enabled; }
static _Noreturn void drain_stop(const char *where, uint32_t pi)
{
    fault = where;
    stopped_pi = pi;
    longjmp(stopped, 1);
}
void __real_io_write(uint32_t address, uint32_t value)
{
    addr = address;
    data_written = value;
    ++writes;
}
#include "drain.inc"

static void prepare(uint32_t first, uint32_t second, uint32_t third)
{
    drain = (struct drain_record){0};
    seq[0] = first;
    seq[1] = second;
    seq[2] = third;
    ticks = UINT32_MAX - 2;
    reads = writes = 0;
    irq = exit_scope = true;
    fault = NULL;
}

static void attempt(void)
{
    if (!setjmp(stopped))
        __wrap_io_write(KEY, UINT32_MAX);
}

static void test_boundary(struct observation o, bool after)
{
    fault = NULL;
    if (!setjmp(stopped)) {
        if (after) check_reopen(&o);
        else check_exit(&o);
    }
}

int main(void)
{
    prepare(4, 4, 4);
    exit_scope = false;
    __wrap_io_write(KEY, UINT32_MAX);
    assert(addr == KEY && data_written == UINT32_MAX);
    exit_scope = true;
    __wrap_io_write(KEY, 0);
    assert(addr == KEY && !data_written);
    __wrap_io_write(KEY + 4, UINT32_MAX);
    assert(addr == KEY + 4 && data_written == UINT32_MAX);
    assert(writes == 3 && !reads && !drain.keys && irq);

    for (unsigned i = 0; i < 16; ++i) {
        prepare(i, 10, 8);
        attempt();
        assert(writes == 1 && addr == KEY && data_written == UINT32_MAX && !irq);
        assert(drain.first == i && drain.keys == 1 && drain.reads == reads);
        if (i & 4) {
            assert(fault && !strcmp(fault, "PI ERROR") && stopped_pi == i);
            assert(reads == 1 && drain.last == i);
        } else if (i & 3) {
            assert(!fault && reads == 3 && drain.last == 8);
        } else {
            assert(!fault && reads == 1 && drain.last == i);
        }
    }
    prepare(10, 12, 8);
    attempt();
    assert(fault && !strcmp(fault, "PI ERROR") && drain.first == 10 && drain.last == 12);
    assert(reads == 2 && stopped_pi == 12 && writes == 1);
    prepare(10, 9, 11);
    attempt();
    assert(fault && !strcmp(fault, "TIMEOUT") && drain.first == 10 && drain.last == 11);
    assert(reads == 5 && stopped_pi == 11 && writes == 1 && ticks < 10);
    prepare(10, 8, 8);
    attempt();
    assert(!fault && reads == 2 && drain.last == 8);
    attempt();
    assert(fault && !strcmp(fault, "DUP KEY") && writes == 1);

    for (unsigned i = 0; i < 128; ++i) {
        prepare(8, 8, 8);
        irq = (i & 64) != 0;
        attempt();
        struct observation o = {profile_boot ^ (i & 1), 8 | ((i >> 1) & 7), (i >> 4) & 1};
        release = reopen = (i & 32) ? -1 : 0;
        test_boundary(o, false);
        assert(!!fault == !!(i & 63) && !irq);
        test_boundary(o, true);
        assert(!!fault == !!(i & 63));
        assert(irq == (i == 64));
    }
    prepare(8, 8, 8);
    release = reopen = 0;
    struct observation good = {profile_boot, 8, 0};
    test_boundary(good, false);
    assert(fault && !strcmp(fault, "EXIT"));
    attempt();
    cleanup_blocked = true;
    test_boundary(good, false);
    assert(fault && !strcmp(fault, "EXIT"));
    puts("TBFD pass: scope, KEY values, raw status, busy/error, wrap timeout, duplicate, exit/reopen, IRQ");
}
