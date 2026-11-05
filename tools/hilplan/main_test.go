package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

type fixture struct {
	dir, manifest, lock, reservations string
	doc                               map[string]any
}

func newFixture(t *testing.T) *fixture {
	t.Helper()
	d := t.TempDir()
	f := &fixture{dir: d, manifest: filepath.Join(d, "manifest.json"), lock: filepath.Join(d, "console.lock"), reservations: filepath.Join(d, "reservations")}
	t.Setenv("T64_SC64_LOCK_PATH", f.lock)
	t.Setenv("T64_SC64_RESERVATION_DIR", f.reservations)
	if err := os.Mkdir(f.reservations, 0700); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"rom.z64", "layout.json", "input.bin"} {
		if err := os.WriteFile(filepath.Join(d, name), []byte(name), 0600); err != nil {
			t.Fatal(err)
		}
	}
	art := func(name string) map[string]any {
		h := sha256.Sum256([]byte(name))
		return map[string]any{"path": name, "sha256": fmt.Sprintf("%x", h)}
	}
	f.doc = map[string]any{"schema": "t64.hilplan-manifest.v0", "run_id": "run-1", "admission_ticket_id": "run-1", "rom": art("rom.z64"), "layout": art("layout.json"), "layout_format": "deployment_layout_v1", "ctx": 128, "repetitions": 2, "expected_token_hashes": []string{strings.Repeat("a", 64)}, "capture_plan": map[string]any{"sram_regions": []any{map[string]any{"offset": 0, "length": 16}}, "sim_pre": true, "sim_post": true}, "artifacts": []any{art("input.bin")}, "output_paths": []string{"capture"}, "timing": map[string]any{"clock_source": "sc64_usb_arrival", "cp0_count_hz": 46875000, "records": []any{}}}
	f.reserve(t, "run-1", time.Now().Add(-time.Minute), time.Now().Add(time.Hour))
	f.write(t)
	return f
}
func (f *fixture) write(t *testing.T) {
	t.Helper()
	b, e := json.Marshal(f.doc)
	if e != nil {
		t.Fatal(e)
	}
	if e = os.WriteFile(f.manifest, b, 0600); e != nil {
		t.Fatal(e)
	}
}
func (f *fixture) reserve(t *testing.T, who string, created, expires time.Time) {
	t.Helper()
	b, _ := json.Marshal(map[string]any{"who": who, "created": float64(created.UnixNano()) / 1e9, "expires": float64(expires.UnixNano()) / 1e9, "expires_local": "fixture"})
	if e := os.WriteFile(filepath.Join(f.reservations, who+".json"), b, 0600); e != nil {
		t.Fatal(e)
	}
}
func (f *fixture) run(t *testing.T, want int) {
	t.Helper()
	var out, err bytes.Buffer
	got := run([]string{"dry-run", f.manifest}, &out, &err)
	if got != want {
		t.Fatalf("exit %d, want %d; stdout=%s stderr=%s", got, want, out.String(), err.String())
	}
}

func TestDryRun(t *testing.T) {
	t.Run("valid reservation", func(t *testing.T) { f := newFixture(t); f.run(t, 0) })
	t.Run("missing artifact", func(t *testing.T) {
		f := newFixture(t)
		if err := os.Remove(filepath.Join(f.dir, "input.bin")); err != nil {
			t.Fatal(err)
		}
		f.run(t, exitMissing)
	})
	t.Run("mismatched hash", func(t *testing.T) {
		f := newFixture(t)
		if err := os.WriteFile(filepath.Join(f.dir, "rom.z64"), []byte("changed"), 0600); err != nil {
			t.Fatal(err)
		}
		f.run(t, exitHash)
	})
	t.Run("busy flock", func(t *testing.T) {
		f := newFixture(t)
		lock, err := os.OpenFile(f.lock, os.O_CREATE|os.O_RDWR, 0600)
		if err != nil {
			t.Fatal(err)
		}
		defer lock.Close()
		if err = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
			t.Fatal(err)
		}
		defer syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		f.run(t, exitBusy)
	})
	t.Run("no admission", func(t *testing.T) {
		f := newFixture(t)
		if err := os.Remove(filepath.Join(f.reservations, "run-1.json")); err != nil {
			t.Fatal(err)
		}
		f.run(t, exitAdmission)
	})
	t.Run("wrong run", func(t *testing.T) {
		f := newFixture(t)
		f.doc["admission_ticket_id"] = "run-2"
		f.write(t)
		f.run(t, exitAdmission)
	})
	t.Run("older reservation", func(t *testing.T) {
		f := newFixture(t)
		f.reserve(t, "other", time.Now().Add(-2*time.Minute), time.Now().Add(time.Hour))
		f.run(t, exitBusy)
	})
	t.Run("newer reservation", func(t *testing.T) {
		f := newFixture(t)
		f.reserve(t, "other", time.Now(), time.Now().Add(time.Hour))
		f.run(t, 0)
	})
	t.Run("expired reservation remains untouched", func(t *testing.T) {
		f := newFixture(t)
		f.reserve(t, "old", time.Now().Add(-time.Hour), time.Now().Add(-time.Minute))
		f.run(t, 0)
		if _, e := os.Stat(filepath.Join(f.reservations, "old.json")); e != nil {
			t.Fatal(e)
		}
	})
	t.Run("malformed reservation", func(t *testing.T) {
		f := newFixture(t)
		if err := os.WriteFile(filepath.Join(f.reservations, "other.json"), []byte("{"), 0600); err != nil {
			t.Fatal(err)
		}
		f.run(t, exitBusy)
	})
	t.Run("stale metadata is not lock", func(t *testing.T) {
		f := newFixture(t)
		if err := os.WriteFile(f.lock, []byte(`{"pid":123}`), 0600); err != nil {
			t.Fatal(err)
		}
		f.run(t, 0)
		b, _ := os.ReadFile(f.lock)
		if string(b) != `{"pid":123}` {
			t.Fatal("lock content changed")
		}
	})
	t.Run("real run receipt", func(t *testing.T) {
		f := newFixture(t)
		f.doc["admission_receipt"] = map[string]any{"lock_path": f.lock, "holder_pid": 123, "acquired_at": "2026-01-01T00:00:00Z", "released_at": "2026-01-01T00:01:00Z", "reservation_who": "run-1", "reservation_created": 100, "reservation_expires": 200}
		f.write(t)
		f.run(t, 0)
		f.doc["admission_receipt"].(map[string]any)["reservation_who"] = "other"
		f.write(t)
		f.run(t, exitUsage)
	})
	t.Run("schema rejects invalid", func(t *testing.T) { f := newFixture(t); f.doc["ctx"] = 0; f.write(t); f.run(t, exitUsage) })
	t.Run("timing must be coherent", func(t *testing.T) {
		f := newFixture(t)
		f.doc["timing"] = map[string]any{"clock_source": "sc64_usb_arrival", "cp0_count_hz": 46875000, "records": []any{map[string]any{"repetition": 3, "host_start": "2026-01-01T00:00:00Z", "host_end": "2026-01-01T00:00:01Z", "cp0_start": 1, "cp0_end": 2}}}
		f.write(t)
		f.run(t, exitUsage)
	})
}

func TestEmbeddedSchemaMatchesPublished(t *testing.T) {
	b, err := os.ReadFile("../../codesign/schemas/hil_manifest_v0.schema.json")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b, schemaBytes) {
		t.Fatal("embedded schema differs from published schema")
	}
}
