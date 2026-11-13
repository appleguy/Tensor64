// teacher19-job-owner is a finite, Windows-native child owner. It is a process
// control component, not GPU admission or an implementation of the teacher pair.
package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

var attemptPattern = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)

type request struct {
	Attempt     string            `json:"attempt"`
	Deadline    time.Time         `json:"deadline"`
	Application string            `json:"application"`
	Args        []string          `json:"args"`
	CWD         string            `json:"cwd"`
	Env         map[string]string `json:"env,omitempty"`
}

type identity struct {
	PID     uint32 `json:"pid"`
	Created string `json:"created_utc"`
}

type status struct {
	Version  int       `json:"version"`
	Attempt  string    `json:"attempt"`
	OwnerID  string    `json:"owner_id"`
	Owner    identity  `json:"owner"`
	Child    *identity `json:"child,omitempty"`
	Deadline time.Time `json:"deadline"`
	State    string    `json:"state"`
	ExitCode *uint32   `json:"exit_code,omitempty"`
	Error    string    `json:"error,omitempty"`
	Updated  time.Time `json:"updated"`
}

type cancellation struct {
	Attempt string `json:"attempt"`
	OwnerID string `json:"owner_id"`
}

func decodeFile(path string, target any) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() > 1<<20 {
		return errors.New("request must be a regular file of at most 1 MiB")
	}
	dec := json.NewDecoder(io.LimitReader(f, 1<<20))
	dec.DisallowUnknownFields()
	if err := dec.Decode(target); err != nil {
		return err
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		return errors.New("trailing JSON or oversized request")
	}
	return nil
}

// The executable and working directory must be local Windows drive paths;
// launching from UNC shares or drive-relative paths is intentionally unsupported.
func localWindowsPath(path string) bool {
	if len(path) < 3 || !((path[0] >= 'A' && path[0] <= 'Z') || (path[0] >= 'a' && path[0] <= 'z')) || path[1] != ':' || (path[2] != '\\' && path[2] != '/') {
		return false
	}
	if strings.ContainsRune(path, 0) || strings.Contains(path[2:], ":") {
		return false
	}
	for _, part := range strings.FieldsFunc(path[3:], func(c rune) bool { return c == '\\' || c == '/' }) {
		if part == "." || part == ".." {
			return false
		}
	}
	return true
}

func (r request) validate(now time.Time) error {
	if !attemptPattern.MatchString(r.Attempt) {
		return errors.New("invalid attempt")
	}
	if !r.Deadline.After(now) || r.Deadline.Sub(now) > 24*time.Hour {
		return errors.New("deadline must be future and at most 24 hours away")
	}
	if !localWindowsPath(r.Application) || !localWindowsPath(r.CWD) {
		return errors.New("application and cwd must be absolute local Windows paths")
	}
	for _, arg := range r.Args {
		if strings.ContainsRune(arg, 0) {
			return errors.New("NUL in argument")
		}
	}
	seen := make(map[string]bool)
	for key, value := range r.Env {
		if key == "" || strings.ContainsAny(key, "=\x00") || strings.ContainsRune(value, 0) {
			return errors.New("invalid environment override")
		}
		upper := strings.ToUpper(key)
		if seen[upper] {
			return errors.New("duplicate case-insensitive environment key")
		}
		seen[upper] = true
	}
	return nil
}

func writeStatus(dir string, s status) error {
	s.Updated = time.Now().UTC()
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".status-*")
	if err != nil {
		return err
	}
	name := f.Name()
	defer os.Remove(name)
	if _, err = f.Write(append(data, '\n')); err == nil {
		err = f.Sync()
	}
	if closeErr := f.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	return os.Rename(name, filepath.Join(dir, "status.json"))
}

func loadStatus(dir, attempt string) (status, error) {
	var s status
	if err := decodeFile(filepath.Join(dir, "status.json"), &s); err != nil {
		return s, err
	}
	if s.Version != 1 || s.Attempt != attempt || s.OwnerID == "" {
		return s, errors.New("attempt identity mismatch")
	}
	return s, nil
}

func requestCancel(dir, attempt, ownerID string) error {
	s, err := loadStatus(dir, attempt)
	if err != nil {
		return err
	}
	if ownerID == "" || s.OwnerID != ownerID {
		return errors.New("owner identity mismatch")
	}
	if s.State != "starting" && s.State != "running" {
		return errors.New("attempt is not running")
	}
	path := filepath.Join(dir, "cancel.json")
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if os.IsExist(err) {
		var c cancellation
		if e := decodeFile(path, &c); e == nil && c.Attempt == attempt && c.OwnerID == ownerID {
			return nil
		}
		return errors.New("existing cancellation identity mismatch")
	}
	if err != nil {
		return err
	}
	err = json.NewEncoder(f).Encode(cancellation{Attempt: attempt, OwnerID: ownerID})
	if err == nil {
		err = f.Sync()
	}
	if e := f.Close(); err == nil {
		err = e
	}
	return err
}

func cancelMatches(dir string, s status) bool {
	var c cancellation
	return decodeFile(filepath.Join(dir, "cancel.json"), &c) == nil && c.Attempt == s.Attempt && c.OwnerID == s.OwnerID
}

func run(r request, dir string) (status, error) {
	var s status
	if err := r.validate(time.Now()); err != nil {
		return s, err
	}
	if !nativeSupported {
		return s, errors.New("execution requires Windows; no POSIX fallback")
	}
	if !localWindowsPath(dir) {
		return s, errors.New("attempt directory must be an absolute local Windows path")
	}
	// A directory is a one-use reservation. Never reuse or remove another run,
	// including one whose recorded owner PID no longer exists.
	if err := os.Mkdir(dir, 0700); err != nil {
		return s, err
	}
	var nonce [16]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		return s, err
	}
	owner, err := ownerIdentity()
	if err != nil {
		return s, err
	}
	s = status{Version: 1, Attempt: r.Attempt, OwnerID: hex.EncodeToString(nonce[:]), Owner: owner, Deadline: r.Deadline, State: "starting"}
	if err := writeStatus(dir, s); err != nil {
		return s, err
	}
	ctx, cancel := context.WithDeadline(context.Background(), r.Deadline)
	defer cancel()
	watchDone := make(chan struct{})
	defer close(watchDone)
	go func() {
		ticker := time.NewTicker(100 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-watchDone:
				return
			case <-ctx.Done():
				return
			case <-ticker.C:
				if cancelMatches(dir, status{Attempt: r.Attempt, OwnerID: s.OwnerID}) {
					cancel()
					return
				}
			}
		}
	}()
	code, runErr := runNative(ctx, r, filepath.Join(dir, "child.log"), func(child identity) error {
		s.Child = &child
		s.State = "running"
		return writeStatus(dir, s)
	})
	s.State = "complete"
	if runErr != nil {
		s.State = "error"
		s.Error = runErr.Error()
	} else if code != 0 {
		s.ExitCode = &code
		s.State = "error"
		s.Error = fmt.Sprintf("child exit %d", code)
	} else {
		s.ExitCode = &code
	}
	if err := writeStatus(dir, s); err != nil {
		return s, errors.Join(runErr, err)
	}
	return s, runErr
}

func cli(args []string, output io.Writer) error {
	f := flag.NewFlagSet("teacher19-job-owner", flag.ContinueOnError)
	f.SetOutput(io.Discard)
	path := f.String("request", "", "JSON command request")
	dir := f.String("dir", "", "exclusive local attempt directory")
	execute := f.Bool("execute", false, "explicitly run a Windows child; not GPU admission")
	show := f.Bool("status", false, "read attempt status")
	stop := f.Bool("cancel", false, "request cancellation of the exact owner")
	attempt := f.String("attempt", "", "expected attempt for status/cancel")
	owner := f.String("owner-id", "", "expected owner for cancellation")
	if err := f.Parse(args); err != nil {
		return err
	}
	if f.NArg() != 0 {
		return errors.New("unexpected positional arguments")
	}
	if *show || *stop {
		if *show && *stop || *execute || *path != "" || *dir == "" || !attemptPattern.MatchString(*attempt) {
			return errors.New("invalid status/cancel arguments")
		}
		if *stop {
			if err := requestCancel(*dir, *attempt, *owner); err != nil {
				return err
			}
			return json.NewEncoder(output).Encode(map[string]any{"cancel_requested": true, "attempt": *attempt})
		}
		s, err := loadStatus(*dir, *attempt)
		if err != nil {
			return err
		}
		return json.NewEncoder(output).Encode(s)
	}
	if *attempt != "" || *owner != "" {
		return errors.New("identity arguments only apply to status/cancel")
	}
	if *path == "" {
		if *execute {
			return errors.New("--execute requires --request and --dir")
		}
		return json.NewEncoder(output).Encode(map[string]any{"mode": "non-executing", "gpu_admission": false})
	}
	var r request
	if err := decodeFile(*path, &r); err != nil {
		return err
	}
	if err := r.validate(time.Now()); err != nil {
		return err
	}
	if !*execute {
		return json.NewEncoder(output).Encode(map[string]any{"mode": "validated-only", "attempt": r.Attempt, "gpu_admission": false})
	}
	if *dir == "" {
		return errors.New("--execute requires --dir")
	}
	s, err := run(r, *dir)
	if s.Version != 0 {
		if e := json.NewEncoder(output).Encode(s); e != nil {
			return errors.Join(err, e)
		}
	}
	if err != nil {
		return err
	}
	if s.State != "complete" {
		return errors.New(s.Error)
	}
	return nil
}

func main() {
	if err := cli(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
