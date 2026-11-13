"""Bound a single child process group by a shared monotonic deadline.

POSIX only: it is not a Windows process-tree owner or deadline guarantee.
This component is not an admission check, paired-job owner or notifier. Caller
must run from a trusted stable owner, validate every gate and ensure children do
not escape their process group. No process starts on import.
"""
import os
import signal
import subprocess
import time


class DeadlineExpired(TimeoutError):
    pass


class Cancelled(Exception):
    pass


def run_owned(argv, *, deadline, cwd, env, stdout, cancelled=None):
    if os.name != 'posix':
        raise NotImplementedError('POSIX process groups are unavailable; Windows owner required')
    if time.monotonic() >= deadline:
        raise DeadlineExpired('deadline before process start')
    if cancelled is not None and cancelled():
        raise Cancelled('cancelled before process start')
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stdout,
                            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(argv, 0)
        if cancelled is None:
            return proc.wait(timeout=remaining)
        while True:
            if cancelled():
                raise Cancelled('owned process cancelled')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(argv, 0)
            try:
                return proc.wait(timeout=min(remaining, 0.1))
            except subprocess.TimeoutExpired:
                continue
    except BaseException as error:
        # The unreaped child reserves its PID; signal only the session/process
        # group created by Popen, never a discovered or user-supplied PID.
        try:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        finally:
            proc.wait()
        if isinstance(error, subprocess.TimeoutExpired):
            raise DeadlineExpired('owned process deadline') from error
        raise
