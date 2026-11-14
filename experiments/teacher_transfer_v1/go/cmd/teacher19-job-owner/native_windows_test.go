//go:build windows

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	"golang.org/x/sys/windows"
)

type testTree struct {
	Root identity
	Leaf identity
}

func childRequest(t *testing.T, dir, mode string) request {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	return request{Attempt: "windows-cpu-test", Deadline: time.Now().Add(20 * time.Second), Application: exe, CWD: dir,
		Args: []string{"-test.run=^TestWindowsChild$"}, Env: map[string]string{"T19_HELPER_MODE": mode, "T19_HELPER_FILE": filepath.Join(dir, "tree.json")}}
}

// A real executable child, grandchild and owner for Windows integration tests.
// It does not import CUDA, read weights, or allocate any GPU resource.
func TestWindowsChild(t *testing.T) {
	mode := os.Getenv("T19_HELPER_MODE")
	if mode == "" {
		return
	}
	file := os.Getenv("T19_HELPER_FILE")
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	switch mode {
	case "leaf":
		time.Sleep(30 * time.Second)
	case "tree", "root-exit":
		cmd := exec.Command(exe, "-test.run=^TestWindowsChild$")
		cmd.Env = append(os.Environ(), "T19_HELPER_MODE=leaf")
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(cmd.Process.Pid))
		if err != nil {
			t.Fatal(err)
		}
		leaf, err := processIdentity(h, uint32(cmd.Process.Pid))
		windows.CloseHandle(h)
		if err != nil {
			t.Fatal(err)
		}
		root, err := ownerIdentity()
		if err != nil {
			t.Fatal(err)
		}
		data, _ := json.Marshal(testTree{Root: root, Leaf: leaf})
		if err := os.WriteFile(file, data, 0600); err != nil {
			t.Fatal(err)
		}
		if mode == "root-exit" {
			time.Sleep(300 * time.Millisecond)
			return
		}
		time.Sleep(30 * time.Second)
	case "owner":
		r := childRequest(t, filepath.Dir(file), "tree")
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		_, err := runNative(ctx, r, filepath.Join(filepath.Dir(file), "crash-child.log"), func(identity) error { return nil })
		if err != nil {
			t.Fatal(err)
		}
	case "marker":
		if err := os.WriteFile(file, []byte("ran"), 0600); err != nil {
			t.Fatal(err)
		}
	case "exit7":
		os.Exit(7)
	case "args":
		args := os.Args
		for i, arg := range args {
			if arg == "--" {
				args = args[i+1:]
				break
			}
		}
		data, _ := json.Marshal(struct {
			Args []string
			Env  string
		}{Args: args, Env: os.Getenv("T19_MIXED")})
		if err := os.WriteFile(file, data, 0600); err != nil {
			t.Fatal(err)
		}
	default:
		t.Fatal("unknown helper mode", mode)
	}
}

func treeHandles(t *testing.T, dir string) (windows.Handle, windows.Handle) {
	t.Helper()
	until := time.Now().Add(5 * time.Second)
	for time.Now().Before(until) {
		data, err := os.ReadFile(filepath.Join(dir, "tree.json"))
		var tree testTree
		if err == nil && json.Unmarshal(data, &tree) == nil {
			open := func(id identity) windows.Handle {
				h, e := windows.OpenProcess(windows.SYNCHRONIZE|windows.PROCESS_QUERY_LIMITED_INFORMATION, false, id.PID)
				if e != nil {
					t.Fatal(e)
				}
				actual, e := processIdentity(h, id.PID)
				if e != nil || actual != id {
					windows.CloseHandle(h)
					t.Fatalf("PID identity mismatch: %v", e)
				}
				t.Cleanup(func() { windows.CloseHandle(h) })
				return h
			}
			return open(tree.Root), open(tree.Leaf)
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("child tree did not start within five seconds")
	return 0, 0
}

func requireDead(t *testing.T, h windows.Handle) {
	t.Helper()
	event, err := windows.WaitForSingleObject(h, 5000)
	if err != nil || event != windows.WAIT_OBJECT_0 {
		t.Fatalf("owned child survived: wait=%d err=%v", event, err)
	}
}

func TestWindowsCancelKillsDescendantsOnly(t *testing.T) {
	dir := t.TempDir()
	r := childRequest(t, dir, "tree")
	// A bystander outside the owned job must survive its termination.
	bystander := exec.Command(r.Application, "-test.run=^TestWindowsChild$")
	bystander.Env = append(os.Environ(), "T19_HELPER_MODE=leaf")
	if err := bystander.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = bystander.Process.Kill(); _ = bystander.Wait() })
	bystanderHandle, err := windows.OpenProcess(windows.SYNCHRONIZE, false, uint32(bystander.Process.Pid))
	if err != nil {
		t.Fatal(err)
	}
	defer windows.CloseHandle(bystanderHandle)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, e := runNative(ctx, r, filepath.Join(dir, "child.log"), func(identity) error { return nil })
		done <- e
	}()
	root, leaf := treeHandles(t, dir)
	cancel()
	select {
	case e := <-done:
		if !errors.Is(e, context.Canceled) {
			t.Fatal(e)
		}
	case <-time.After(8 * time.Second):
		t.Fatal("cancel did not return")
	}
	requireDead(t, root)
	requireDead(t, leaf)
	event, err := windows.WaitForSingleObject(bystanderHandle, 0)
	if err != nil || event != uint32(windows.WAIT_TIMEOUT) {
		t.Fatalf("bystander affected: %d %v", event, err)
	}
}

func TestWindowsDeadlineKillsTree(t *testing.T) {
	dir := t.TempDir()
	r := childRequest(t, dir, "tree")
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		_, e := runNative(ctx, r, filepath.Join(dir, "child.log"), func(identity) error { return nil })
		done <- e
	}()
	root, leaf := treeHandles(t, dir)
	select {
	case e := <-done:
		if !errors.Is(e, context.DeadlineExceeded) {
			t.Fatal(e)
		}
	case <-time.After(9 * time.Second):
		t.Fatal("deadline did not return")
	}
	requireDead(t, root)
	requireDead(t, leaf)
}

func TestWindowsRootExitStillKillsDescendant(t *testing.T) {
	dir := t.TempDir()
	r := childRequest(t, dir, "root-exit")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		code, e := runNative(ctx, r, filepath.Join(dir, "child.log"), func(identity) error { return nil })
		if code != 0 {
			e = fmt.Errorf("root exit %d: %v", code, e)
		}
		done <- e
	}()
	root, leaf := treeHandles(t, dir)
	select {
	case e := <-done:
		if e != nil {
			t.Fatal(e)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	requireDead(t, root)
	requireDead(t, leaf)
}

func TestWindowsOwnerCrashKillsJob(t *testing.T) {
	dir := t.TempDir()
	r := childRequest(t, dir, "owner")
	cmd := exec.Command(r.Application, r.Args...)
	cmd.Env = append(os.Environ(), "T19_HELPER_MODE=owner", "T19_HELPER_FILE="+filepath.Join(dir, "tree.json"))
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill(); _ = cmd.Wait() })
	root, leaf := treeHandles(t, dir)
	if err := cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	_ = cmd.Wait()
	requireDead(t, root)
	requireDead(t, leaf)
}

func TestWindowsAssignmentAndStatusBeforeChildRuns(t *testing.T) {
	dir := t.TempDir()
	r := childRequest(t, dir, "marker")
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	want := errors.New("status save failed")
	_, err := runNative(ctx, r, filepath.Join(dir, "child.log"), func(id identity) error {
		if id.PID == 0 || id.Created == "" {
			t.Error("missing identity")
		}
		return want
	})
	if !errors.Is(err, want) {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "tree.json")); !os.IsNotExist(err) {
		t.Fatal("child ran before assignment/status accepted")
	}
}

func TestWindowsArgumentsAndEnvironment(t *testing.T) {
	dir := t.TempDir()
	r := childRequest(t, dir, "args")
	want := []string{"space value", `tail\`, `\"quote\"`, "", "日本語"}
	r.Args = append(r.Args, append([]string{"--"}, want...)...)
	r.Env["t19_mixed"] = "value 日本語"
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	code, err := runNative(ctx, r, filepath.Join(dir, "child.log"), func(identity) error { return nil })
	if err != nil || code != 0 {
		t.Fatalf("exit=%d error=%v", code, err)
	}
	data, err := os.ReadFile(filepath.Join(dir, "tree.json"))
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Args []string
		Env  string
	}
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got.Args, want) || got.Env != "value 日本語" {
		t.Fatalf("argument/env corruption: %#v", got)
	}
}

func TestWindowsRunControlAndOneUseReservation(t *testing.T) {
	dir := t.TempDir()
	r := childRequest(t, dir, "tree")
	r.Deadline = time.Now().Add(10 * time.Second)
	attemptDir := filepath.Join(dir, "attempt")
	type result struct {
		status status
		err    error
	}
	done := make(chan result, 1)
	go func() { s, err := run(r, attemptDir); done <- result{s, err} }()
	root, leaf := treeHandles(t, dir)
	s, err := loadStatus(attemptDir, r.Attempt)
	if err != nil {
		t.Fatal(err)
	}
	if s.State != "running" || s.Owner.PID == 0 || s.Owner.Created == "" || s.Child == nil || s.Child.PID == 0 {
		t.Fatalf("missing running identity: %#v", s)
	}
	if err := requestCancel(attemptDir, r.Attempt, s.OwnerID); err != nil {
		t.Fatal(err)
	}
	select {
	case got := <-done:
		if !errors.Is(got.err, context.Canceled) || got.status.State != "error" || got.status.ExitCode != nil {
			t.Fatalf("cancel result: %#v %v", got.status, got.err)
		}
	case <-time.After(8 * time.Second):
		t.Fatal("control cancellation did not return")
	}
	requireDead(t, root)
	requireDead(t, leaf)
	before, err := os.ReadFile(filepath.Join(attemptDir, "status.json"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := run(r, attemptDir); !os.IsExist(err) {
		t.Fatalf("attempt was reused: %v", err)
	}
	after, err := os.ReadFile(filepath.Join(attemptDir, "status.json"))
	if err != nil || string(before) != string(after) {
		t.Fatal("rejected reuse changed status", err)
	}
}

func TestWindowsRunRecordsActualNonzeroExit(t *testing.T) {
	dir := t.TempDir()
	r := childRequest(t, dir, "exit7")
	s, err := run(r, filepath.Join(dir, "attempt"))
	if err != nil || s.State != "error" || s.ExitCode == nil || *s.ExitCode != 7 {
		t.Fatalf("exit result: %#v %v", s, err)
	}
}
