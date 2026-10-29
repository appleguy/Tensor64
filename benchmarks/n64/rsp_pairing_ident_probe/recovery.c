/* HOST: task-local recovery keeps every failure path away from timing writes.
 * The shared crash_recovery/sc64aux implementation restores PI timing and can
 * warm reboot. SCO-191 explicitly forbids those writes; its narrower contract
 * takes precedence. Keep the required first-call install interface, report
 * failure and halt RSP. No console-side AUX service is installed by this ROM.
 */
#include <libdragon.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>

typedef void (*assert_fn)(const char *,int,const char *,const char *);
extern assert_fn __assert_func_ptr;

static void stop(void) __attribute__((noreturn));
static void stop(void)
{
    disable_interrupts();
    *(volatile uint32_t *)(uintptr_t)0xA4040010u=SP_WSTATUS_SET_HALT;
    for (;;) { __asm__ volatile("nop"); }
}

static void exception_handler(exception_t *ex)
{
    debugf("T64RSPPAIR,ERROR,kind=cpu,code=%d\n",ex ? (int)ex->code : -1);
    stop();
}

static void assert_handler(const char *file,int line,const char *func,const char *expr)
{
    debugf("T64RSPPAIR,ERROR,kind=assert,file=%s,line=%d,func=%s,expr=%s\n",
           file ? file:"?",line,func ? func:"?",expr ? expr:"?");
    stop();
}

void __wrap_debug_assert_func_f(const char *file,int line,const char *func,
                              const char *expr,const char *fmt,...)
    __attribute__((noreturn,format(printf,5,6)));
void __wrap_debug_assert_func_f(const char *file,int line,const char *func,
                              const char *expr,const char *fmt,...)
{
    (void)fmt;
    assert_handler(file,line,func,expr);
    __builtin_unreachable();
}

void abort(void) __attribute__((noreturn));
void abort(void)
{
    debugf("T64RSPPAIR,ERROR,kind=abort\n");
    stop();
}

void t64_crash_recovery_install(void)
{
    __assert_func_ptr=assert_handler;
    register_exception_handler(exception_handler);
}
