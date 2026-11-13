package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func validRequest() request {
	return request{Attempt: "t19.test.sqqwen.export", Deadline: time.Now().Add(time.Minute), Application: `D:\runtime\python.exe`, CWD: `D:\w680\t64-teacher19`, Args: []string{"-B", "export.py"}}
}

func TestDefaultAndValidateNeverExecute(t *testing.T) {
	var output bytes.Buffer
	if err := cli(nil, &output); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(output.String(), `"non-executing"`) {
		t.Fatal(output.String())
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "request.json")
	data, _ := json.Marshal(validRequest())
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	output.Reset()
	if err := cli([]string{"--request", path, "--dir", filepath.Join(dir, "must-not-exist")}, &output); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(output.String(), `"validated-only"`) {
		t.Fatal(output.String())
	}
	if _, err := os.Stat(filepath.Join(dir, "must-not-exist")); !os.IsNotExist(err) {
		t.Fatal("validation created attempt directory")
	}
}

func TestRejectUnsafeOrAmbiguousRequests(t *testing.T) {
	cases := map[string]func(*request){
		"past deadline":         func(r *request) { r.Deadline = time.Now().Add(-time.Second) },
		"unbounded deadline":    func(r *request) { r.Deadline = time.Now().Add(25 * time.Hour) },
		"relative executable":   func(r *request) { r.Application = "python.exe" },
		"UNC executable":        func(r *request) { r.Application = `\\host\share\python.exe` },
		"relative drive":        func(r *request) { r.CWD = `D:working` },
		"parent traversal":      func(r *request) { r.CWD = `D:\runtime\..\other` },
		"attempt traversal":     func(r *request) { r.Attempt = "../other" },
		"NUL argument":          func(r *request) { r.Args = []string{"x\x00y"} },
		"bad environment":       func(r *request) { r.Env = map[string]string{"X=Y": "z"} },
		"ambiguous environment": func(r *request) { r.Env = map[string]string{"Path": "one", "PATH": "two"} },
	}
	for name, change := range cases {
		t.Run(name, func(t *testing.T) {
			r := validRequest()
			change(&r)
			if err := r.validate(time.Now()); err == nil {
				t.Fatal("accepted invalid request")
			}
		})
	}
}

func TestStrictJSON(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "request.json")
	for _, data := range []string{`{"unknown":true}`, `{} {}`, `{}` + strings.Repeat(" ", 1<<20)} {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		var r request
		if err := decodeFile(path, &r); err == nil {
			t.Fatal("accepted malformed/oversize request")
		}
	}
}

func TestCancellationCannotTargetAnotherAttemptOrOwner(t *testing.T) {
	dir := t.TempDir()
	s := status{Version: 1, Attempt: "one", OwnerID: "owner-a", State: "running"}
	if err := writeStatus(dir, s); err != nil {
		t.Fatal(err)
	}
	if err := requestCancel(dir, "two", "owner-a"); err == nil {
		t.Fatal("accepted other attempt")
	}
	if err := requestCancel(dir, "one", "owner-b"); err == nil {
		t.Fatal("accepted other owner")
	}
	if _, err := os.Stat(filepath.Join(dir, "cancel.json")); !os.IsNotExist(err) {
		t.Fatal("bad cancellation changed control file")
	}
	if err := requestCancel(dir, "one", "owner-a"); err != nil {
		t.Fatal(err)
	}
	if !cancelMatches(dir, s) {
		t.Fatal("valid cancellation not observed")
	}
	if err := requestCancel(dir, "one", "owner-a"); err != nil {
		t.Fatal("same request must be retryable", err)
	}
	if cancelMatches(dir, status{Attempt: "one", OwnerID: "new-owner"}) {
		t.Fatal("stale cancellation matched new owner")
	}
	s.State = "complete"
	if err := writeStatus(dir, s); err != nil {
		t.Fatal(err)
	}
	if err := requestCancel(dir, "one", "owner-a"); err == nil {
		t.Fatal("cancelled terminal attempt")
	}
}

func TestUnsupportedHostDoesNotReserveOrRun(t *testing.T) {
	if nativeSupported {
		t.Skip("non-Windows guard")
	}
	dir := filepath.Join(t.TempDir(), "attempt")
	if _, err := run(validRequest(), dir); err == nil {
		t.Fatal("executed Windows command on other OS")
	}
	if _, err := os.Stat(dir); !os.IsNotExist(err) {
		t.Fatal("unsupported execution reserved a directory")
	}
}
