package main

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"testing"
)

func TestReservation(t *testing.T) {
	d := t.TempDir()
	for _, n := range []string{"slot-1.lock", "slot-2.lock", "slot-3.lock"} {
		if err := os.WriteFile(filepath.Join(d, n), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	a, err := reserve(d)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := reserve(d); err == nil {
		release(b)
		t.Fatal("overlapping reservation acquired")
	}
	release(a)
	b, err := reserve(d)
	if err != nil {
		t.Fatal(err)
	}
	release(b)
}
func TestMissingSlotFailsClosed(t *testing.T) {
	if f, e := reserve(t.TempDir()); e == nil {
		release(f)
		t.Fatal("missing slot accepted")
	}
}

func TestLocksSurviveExec(t *testing.T) {
	if dir := os.Getenv("SABI_TEST_CHILD"); dir != "" {
		f, e := reserve(dir)
		if e != nil {
			os.Exit(2)
		}
		for _, item := range f {
			_, _, n := syscall.Syscall(syscall.SYS_FCNTL, item.Fd(), syscall.F_SETFD, 0)
			if n != 0 {
				os.Exit(3)
			}
		}
		fmt.Fprintln(os.Stdout, "ready")
		if syscall.Exec("/bin/sh", []string{"sh", "-c", "echo exec-ready; exec /bin/sleep 30"}, os.Environ()) != nil {
			os.Exit(4)
		}
	}
	d := t.TempDir()
	for _, n := range []string{"slot-1.lock", "slot-2.lock", "slot-3.lock"} {
		if err := os.WriteFile(filepath.Join(d, n), nil, 0600); err != nil {
			t.Fatal(err)
		}
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestLocksSurviveExec$")
	cmd.Env = append(os.Environ(), "SABI_TEST_CHILD="+d)
	out, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err = cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = cmd.Process.Kill(); _ = cmd.Wait() }()
	reader := bufio.NewReader(out)
	if line, err := reader.ReadString('\n'); err != nil || line != "ready\n" {
		t.Fatalf("child readiness: %q %v", line, err)
	}
	if line, err := reader.ReadString('\n'); err != nil || line != "exec-ready\n" {
		t.Fatalf("exec readiness: %q %v", line, err)
	}
	if f, err := reserve(d); err == nil {
		release(f)
		t.Fatal("exec lost reservation")
	}
}
