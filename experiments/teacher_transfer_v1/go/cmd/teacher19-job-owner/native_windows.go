//go:build windows

package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

const nativeSupported = true

type jobAccounting struct {
	TotalUserTime            int64
	TotalKernelTime          int64
	ThisPeriodUserTime       int64
	ThisPeriodKernelTime     int64
	TotalPageFaultCount      uint32
	TotalProcesses           uint32
	ActiveProcesses          uint32
	TotalTerminatedProcesses uint32
}

func processIdentity(handle windows.Handle, pid uint32) (identity, error) {
	var created, exited, kernel, user windows.Filetime
	if err := windows.GetProcessTimes(handle, &created, &exited, &kernel, &user); err != nil {
		return identity{}, err
	}
	return identity{PID: pid, Created: time.Unix(0, created.Nanoseconds()).UTC().Format(time.RFC3339Nano)}, nil
}

func ownerIdentity() (identity, error) {
	return processIdentity(windows.CurrentProcess(), uint32(os.Getpid()))
}

func inherited(handle windows.Handle) (windows.Handle, error) {
	var dup windows.Handle
	err := windows.DuplicateHandle(windows.CurrentProcess(), handle, windows.CurrentProcess(), &dup, 0, true, windows.DUPLICATE_SAME_ACCESS)
	return dup, err
}

func environment(overrides map[string]string) ([]uint16, error) {
	env := make(map[string]string)
	for _, item := range os.Environ() {
		// Windows may expose =C:=... drive-current-directory entries. Do not
		// reinterpret them as caller overrides; absolute cwd is already given.
		key, value, ok := strings.Cut(item, "=")
		if ok && key != "" {
			env[strings.ToUpper(key)] = value
		}
	}
	for key, value := range overrides {
		env[strings.ToUpper(key)] = value
	}
	keys := make([]string, 0, len(env))
	for key := range env {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	var block []uint16
	for _, key := range keys {
		item, err := windows.UTF16FromString(key + "=" + env[key])
		if err != nil {
			return nil, err
		}
		block = append(block, item...)
	}
	if len(block) == 0 {
		block = append(block, 0)
	}
	return append(block, 0), nil
}

// stopJob waits for all ordinary job descendants, not just the root. A job is
// not reported complete if quiescence cannot be observed within five seconds.
func stopJob(job windows.Handle) error {
	if err := windows.TerminateJobObject(job, 125); err != nil {
		return err
	}
	until := time.Now().Add(5 * time.Second)
	for {
		var a jobAccounting
		if err := windows.QueryInformationJobObject(job, windows.JobObjectBasicAccountingInformation, uintptr(unsafe.Pointer(&a)), uint32(unsafe.Sizeof(a)), nil); err != nil {
			return err
		}
		if a.ActiveProcesses == 0 {
			return nil
		}
		if !time.Now().Before(until) {
			return errors.New("job did not become empty after termination")
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func runNative(ctx context.Context, r request, logPath string, onStart func(identity) error) (uint32, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return 0, err
	}
	// Handle is unnamed, non-inheritable and absent from the child handle list.
	// Unexpected owner termination closes its last handle and kills this job.
	defer windows.CloseHandle(job)
	var limits windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION
	limits.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if _, err = windows.SetInformationJobObject(job, windows.JobObjectExtendedLimitInformation, uintptr(unsafe.Pointer(&limits)), uint32(unsafe.Sizeof(limits))); err != nil {
		return 0, err
	}
	log, err := os.OpenFile(logPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return 0, err
	}
	defer log.Close()
	out, err := inherited(windows.Handle(log.Fd()))
	if err != nil {
		return 0, err
	}
	defer windows.CloseHandle(out)
	nulPath, _ := windows.UTF16PtrFromString("NUL")
	nul, err := windows.CreateFile(nulPath, windows.GENERIC_READ, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE, nil, windows.OPEN_EXISTING, windows.FILE_ATTRIBUTE_NORMAL, 0)
	if err != nil {
		return 0, err
	}
	defer windows.CloseHandle(nul)
	in, err := inherited(nul)
	if err != nil {
		return 0, err
	}
	defer windows.CloseHandle(in)
	attrs, err := windows.NewProcThreadAttributeList(1)
	if err != nil {
		return 0, err
	}
	defer attrs.Delete()
	handles := []windows.Handle{in, out}
	if err = attrs.Update(windows.PROC_THREAD_ATTRIBUTE_HANDLE_LIST, unsafe.Pointer(&handles[0]), uintptr(len(handles))*unsafe.Sizeof(handles[0])); err != nil {
		return 0, err
	}
	var si windows.StartupInfoEx
	si.Cb = uint32(unsafe.Sizeof(si))
	si.Flags = windows.STARTF_USESTDHANDLES
	si.StdInput = in
	si.StdOutput = out
	si.StdErr = out
	si.ProcThreadAttributeList = attrs.List()
	app, err := windows.UTF16PtrFromString(r.Application)
	if err != nil {
		return 0, err
	}
	cmd, err := windows.UTF16FromString(windows.ComposeCommandLine(append([]string{r.Application}, r.Args...)))
	if err != nil {
		return 0, err
	}
	cwd, err := windows.UTF16PtrFromString(r.CWD)
	if err != nil {
		return 0, err
	}
	env, err := environment(r.Env)
	if err != nil {
		return 0, err
	}
	if err = ctx.Err(); err != nil {
		return 0, err
	}
	var pi windows.ProcessInformation
	flags := uint32(windows.CREATE_SUSPENDED | windows.CREATE_UNICODE_ENVIRONMENT | windows.EXTENDED_STARTUPINFO_PRESENT | windows.CREATE_NO_WINDOW)
	if err = windows.CreateProcess(app, &cmd[0], nil, nil, true, flags, &env[0], cwd, &si.StartupInfo, &pi); err != nil {
		return 0, err
	}
	defer windows.CloseHandle(pi.Process)
	defer windows.CloseHandle(pi.Thread)
	assigned := false
	defer func() {
		if !assigned {
			_ = windows.TerminateProcess(pi.Process, 125)
			_, _ = windows.WaitForSingleObject(pi.Process, 5000)
		}
	}()
	if err = windows.AssignProcessToJobObject(job, pi.Process); err != nil {
		return 0, fmt.Errorf("assign suspended child: %w", err)
	}
	assigned = true
	child, err := processIdentity(pi.Process, pi.ProcessId)
	if err == nil {
		err = onStart(child)
	}
	if err == nil {
		err = ctx.Err()
	}
	if err != nil {
		return 0, errors.Join(err, stopJob(job))
	}
	previous, err := windows.ResumeThread(pi.Thread)
	if err != nil || previous != 1 {
		return 0, errors.Join(fmt.Errorf("resume suspended child count=%d: %v", previous, err), stopJob(job))
	}
	for {
		if err = ctx.Err(); err != nil {
			return 0, errors.Join(err, stopJob(job))
		}
		event, e := windows.WaitForSingleObject(pi.Process, 100)
		if e != nil {
			return 0, errors.Join(e, stopJob(job))
		}
		if event == uint32(windows.WAIT_TIMEOUT) {
			continue
		}
		if event != windows.WAIT_OBJECT_0 {
			return 0, errors.Join(fmt.Errorf("unexpected process wait %d", event), stopJob(job))
		}
		var code uint32
		e = windows.GetExitCodeProcess(pi.Process, &code)
		// Even a successful root must not leave children writing after return.
		return code, errors.Join(e, ctx.Err(), stopJob(job))
	}
}
