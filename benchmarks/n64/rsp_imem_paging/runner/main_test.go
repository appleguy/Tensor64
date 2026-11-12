package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const fixtureHash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

func fixture(hash string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "ARES; FUNCTIONAL-ONLY\nROM_SHA256=%s\nT64PAGE,START,version=1,dispatches=1200,pages=3\n", hash)
	b.WriteString("T64PAGE,CLOCK,dp_status=0,dpc_delta=100,count_delta=75,nominal_count_hz=46875000,nominal_rcp_hz=62500000,scope=uncalibrated\n")
	for i := 0; i < 1200; i++ {
		fmt.Fprintf(&b, "T64PAGE,SAMPLE,index=%d,page=%d,bytes=2304,load_dpc=500,wall_count=900,errors=0,guard_errors=0,signature=%d,issue_dpc=100,entry_dpc=600,timing_valid=1,checksum=%d\n", i, i%3+1, i%3+1, i+100)
	}
	for i := 0; i < 6; i++ {
		status := 3
		if i == 0 {
			status = 2
		}
		fmt.Fprintf(&b, "T64PAGE,REJECT,case=%d,status=%d,errors=0\n", i, status)
	}
	b.WriteString("T64PAGE,DONE,ok=1,dispatches=1200,mismatches=0,guard_errors=0,reject_cases=6,reject_errors=0,timing_invalid=0,page1=400,page2=400,page3=400,checksum=1299\n")
	return b.String()
}

func validate(s string) error {
	w := &captureWriter{raw: io.Discard, trace: newTrace(fixtureHash)}
	// Deliberately split records across writes, as real subprocess pipes do.
	for len(s) > 0 {
		n := 37
		if len(s) < n {
			n = len(s)
		}
		if _, err := w.Write([]byte(s[:n])); err != nil {
			return err
		}
		s = s[n:]
	}
	return w.finish()
}

func TestCompleteLog(t *testing.T) {
	if err := validate(fixture(fixtureHash)); err != nil {
		t.Fatal(err)
	}
	physical := strings.Replace(fixture(fixtureHash), "ARES; FUNCTIONAL-ONLY", "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED", 1)
	if err := validate(physical); err != nil {
		t.Fatal(err)
	}
	for _, zeroClock := range []bool{false, true} {
		invalid := fixture(fixtureHash)
		if zeroClock {
			invalid = strings.Replace(invalid, "dpc_delta=100", "dpc_delta=0", 1)
		} else {
			invalid = strings.ReplaceAll(invalid, "load_dpc=500", "load_dpc=0")
			invalid = strings.ReplaceAll(invalid, "entry_dpc=600", "entry_dpc=100")
		}
		invalid = strings.ReplaceAll(invalid, "timing_valid=1", "timing_valid=0")
		invalid = strings.ReplaceAll(invalid, "timing_invalid=0", "timing_invalid=1200")
		if err := validate(invalid); err != nil {
			t.Fatalf("functionally valid but untimed capture rejected: %v", err)
		}
	}
	wrapped := strings.ReplaceAll(fixture(fixtureHash), "issue_dpc=100,entry_dpc=600", fmt.Sprintf("issue_dpc=%d,entry_dpc=400", (1<<24)-100))
	if err := validate(wrapped); err != nil {
		t.Fatalf("valid DPC wrap rejected: %v", err)
	}
}

func TestFailClosedLogs(t *testing.T) {
	good := fixture(fixtureHash)
	lines := strings.SplitAfter(good, "\n")
	cases := map[string]string{
		"missing_clock":            strings.Replace(good, lines[3], "", 1),
		"duplicate_clock":          strings.Replace(good, lines[3], lines[3]+lines[3], 1),
		"clock_after_samples":      strings.Replace(good, lines[3], "", 1) + lines[3],
		"wrong_clock_scope":        strings.Replace(good, "scope=uncalibrated", "scope=physical", 1),
		"wrong_nominal_clock":      strings.Replace(good, "nominal_rcp_hz=62500000", "nominal_rcp_hz=1", 1),
		"missing_reject":           strings.Replace(good, "T64PAGE,REJECT,case=5,status=3,errors=0\n", "", 1),
		"duplicate_reject":         strings.Replace(good, "REJECT,case=5", "REJECT,case=4", 1),
		"wrong_reject_status":      strings.Replace(good, "REJECT,case=0,status=2", "REJECT,case=0,status=3", 1),
		"reject_error":             strings.Replace(good, "REJECT,case=5,status=3,errors=0", "REJECT,case=5,status=3,errors=1", 1),
		"early_reject":             strings.Replace(good, lines[3], lines[3]+"T64PAGE,REJECT,case=0,status=2,errors=0\n", 1),
		"wrong_signature":          strings.Replace(good, "signature=1,", "signature=3,", 1),
		"wrong_dpc_delta":          strings.Replace(good, "entry_dpc=600", "entry_dpc=601", 1),
		"raw_counter_overflow":     strings.Replace(good, "issue_dpc=100", "issue_dpc=16777216", 1),
		"invalid_timing_flag":      strings.Replace(good, "timing_valid=1", "timing_valid=2", 1),
		"inconsistent_timing_flag": strings.Replace(good, "timing_valid=1", "timing_valid=0", 1),
		"wrong_timing_total":       strings.Replace(good, "timing_invalid=0", "timing_invalid=1", 1),
		"wrong_reject_total":       strings.Replace(good, "reject_cases=6", "reject_cases=5", 1),
		"wrong_page_total":         strings.Replace(good, "page2=400", "page2=399", 1),
		"wrong_final_checksum":     strings.Replace(good, "page3=400,checksum=1299", "page3=400,checksum=1298", 1),
		"unknown_record":           strings.Replace(good, lines[3], "T64PAGE,IGNORED,x=0\n", 1),
		"missing_start":            strings.Replace(good, lines[2], "", 1),
		"duplicate_start":          good[:strings.Index(good, "T64PAGE,SAMPLE")] + lines[2] + good[strings.Index(good, "T64PAGE,SAMPLE"):],
		"missing_sample":           strings.Replace(good, lines[8], "", 1),
		"duplicate_sample":         strings.Replace(good, lines[8], lines[8]+lines[8], 1),
		"missing_done":             good[:strings.Index(good, "T64PAGE,DONE")],
		"duplicate_done":           good + lines[len(lines)-2],
		"too_few_samples":          strings.Replace(good, "dispatches=1200", "dispatches=999", 1),
		"missing_page":             strings.ReplaceAll(good, "page=3,", "page=2,"),
		"page_zero":                strings.Replace(good, "page=1,", "page=0,", 1),
		"byte_alignment":           strings.Replace(good, "bytes=2304", "bytes=2303", 1),
		"changed_page_size":        strings.Replace(good, "bytes=2304", "bytes=2048", 1),
		"wrong_count":              strings.Replace(good, "DONE,ok=1,dispatches=1200", "DONE,ok=1,dispatches=1199", 1),
		"oracle":                   strings.Replace(good, ",errors=0,", ",errors=1,", 1),
		"guard":                    strings.Replace(good, ",guard_errors=0,", ",guard_errors=1,", 1),
		"missing_counter":          strings.Replace(good, ",load_dpc=500", "", 1),
		"counter_overflow":         strings.Replace(good, "load_dpc=500", "load_dpc=16777216", 1),
		"negative_counter":         strings.Replace(good, "wall_count=900", "wall_count=-1", 1),
		"duplicate_field":          strings.Replace(good, "wall_count=900", "wall_count=900,wall_count=900", 1),
		"failed_done":              strings.Replace(good, "DONE,ok=1", "DONE,ok=0", 1),
		"crash":                    strings.Replace(good, lines[8], "RSP CRASH\n", 1),
		"crash_after_done":         good + "T64BENCH,CRASH,code=1\n",
		"unterminated_done":        strings.TrimSuffix(good, "\n"),
		"stale_rom":                strings.Replace(good, fixtureHash, strings.Repeat("0", 64), 1),
		"no_provenance":            strings.TrimPrefix(good, "ARES; FUNCTIONAL-ONLY\n"),
		"no_rom_hash":              strings.Replace(good, "ROM_SHA256="+fixtureHash+"\n", "", 1),
	}
	for name, log := range cases {
		t.Run(name, func(t *testing.T) {
			if err := validate(log); err == nil {
				t.Fatal("accepted invalid log")
			}
		})
	}
}

func TestRunnerChild(t *testing.T) {
	if os.Getenv("T64PAGE_RUNNER_CHILD") != "1" {
		return
	}
	mode := os.Args[len(os.Args)-1]
	switch mode {
	case "done":
		fmt.Print(fixture(fixtureHash))
	case "crash":
		fmt.Println("RSP CRASH")
	case "premature":
		fmt.Println("ARES started without guest completion")
		os.Exit(0)
	case "timeout":
	default:
		os.Exit(2)
	}
	time.Sleep(30 * time.Second)
	os.Exit(0)
}

func TestOwnChildLifetime(t *testing.T) {
	t.Setenv("T64PAGE_RUNNER_CHILD", "1")
	for _, mode := range []string{"done", "crash", "premature", "timeout"} {
		t.Run(mode, func(t *testing.T) {
			limit := 5 * time.Second
			if mode == "timeout" {
				limit = 100 * time.Millisecond
			}
			ctx, cancel := context.WithTimeout(context.Background(), limit)
			defer cancel()
			var raw bytes.Buffer
			err := capture(ctx, []string{os.Args[0], "-test.run=TestRunnerChild", "--", mode}, &raw, newTrace(fixtureHash))
			if mode == "done" && err != nil {
				t.Fatal(err)
			}
			if mode != "done" && err == nil {
				t.Fatal("accepted incomplete/failing child")
			}
			if mode == "done" && !strings.Contains(raw.String(), "T64PAGE,DONE") {
				t.Fatal("lost raw terminal bytes")
			}
		})
	}
}

func TestOfflineReceiptAndOverwriteRefusal(t *testing.T) {
	dir := t.TempDir()
	rom, log, out := filepath.Join(dir, "probe.z64"), filepath.Join(dir, "input.log"), filepath.Join(dir, "receipt")
	if err := os.WriteFile(rom, make([]byte, 65536), 0600); err != nil {
		t.Fatal(err)
	}
	hash, err := hashFile(rom)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(log, []byte(fixture(hash)), 0600); err != nil {
		t.Fatal(err)
	}
	args := []string{"--rom", rom, "--log", log, "--out", out}
	if err = runCLI(args); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(out, "receipt.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r receipt
	if err = json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	logHash, _ := hashFile(log)
	if !r.Passed || r.Samples != 1200 || r.Evidence != "ARES" || r.LogSHA256 != logHash || r.ROMSHA256 != hash || r.SourceROMPath != rom || r.ExecutedROMPath != "" {
		t.Fatalf("receipt lost evidence or identity: %+v", r)
	}
	if err = runCLI(args); err == nil {
		t.Fatal("overwrote completed run")
	}
}

func TestPinROMIdentityAndRefusals(t *testing.T) {
	dir := t.TempDir()
	source, pinned := filepath.Join(dir, "source.z64"), filepath.Join(dir, "pinned.z64")
	original := bytes.Repeat([]byte{0x37}, 65536)
	if err := os.WriteFile(source, original, 0600); err != nil {
		t.Fatal(err)
	}
	hash, err := hashFile(source)
	if err != nil {
		t.Fatal(err)
	}
	if err = pinROM(source, pinned, hash); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(pinned)
	if err != nil || info.Mode().Perm() != 0444 {
		t.Fatalf("pinned file must be read-only: %v %v", info, err)
	}
	if err = os.WriteFile(source, []byte("replaced by a build"), 0600); err != nil {
		t.Fatal(err)
	}
	pinnedHash, err := hashFile(pinned)
	if err != nil || pinnedHash != hash {
		t.Fatalf("source mutation changed pinned identity: %s %v", pinnedHash, err)
	}
	if err = pinROM(source, pinned, hash); err == nil {
		t.Fatal("overwrote an existing pinned ROM")
	}
	if err = pinROM(source, filepath.Join(dir, "stale.z64"), hash); err == nil {
		t.Fatal("accepted source bytes changed since initial hashing")
	}
}

func TestLiveRunnerExecutesPinnedROM(t *testing.T) {
	dir := t.TempDir()
	rom, out := filepath.Join(dir, "probe.z64"), filepath.Join(dir, "run")
	mock, settings := filepath.Join(dir, "mock-ares"), filepath.Join(dir, "settings.bml")
	guestLog, opened := filepath.Join(dir, "guest.log"), filepath.Join(dir, "opened-rom.txt")
	if err := os.WriteFile(rom, make([]byte, 65536), 0600); err != nil {
		t.Fatal(err)
	}
	hash, err := hashFile(rom)
	if err != nil {
		t.Fatal(err)
	}
	// The version query deliberately rebuilds the original path before the
	// capture child opens its ROM. Only the private pinned path is still valid.
	script := `#!/bin/sh
if [ "$1" = "--version" ]; then
  printf rebuilt > "$T64PAGE_SOURCE_ROM"
  printf 'fixture-emulator\n'
  exit 0
fi
for arg do last="$arg"; done
printf '%s\n' "$last" > "$T64PAGE_OPENED_ROM"
cat "$T64PAGE_GUEST_LOG"
`
	for path, content := range map[string][]byte{
		mock: []byte(script), settings: []byte("Video\n  Driver: Metal\n"),
		guestLog: []byte(strings.SplitN(fixture(hash), "\n", 3)[2]),
	} {
		if err = os.WriteFile(path, content, 0700); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("T64PAGE_SOURCE_ROM", rom)
	t.Setenv("T64PAGE_OPENED_ROM", opened)
	t.Setenv("T64PAGE_GUEST_LOG", guestLog)
	if err = runCLI([]string{"--rom", rom, "--out", out, "--ares", mock, "--settings-template", settings, "--timeout", "5s"}); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(out, "receipt.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r receipt
	if err = json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	pinned := filepath.Join(out, "executed-probe.z64")
	if !r.Passed || r.SourceROMPath != rom || r.ROMPath != pinned || r.ExecutedROMPath != pinned || r.ROMSHA256 != hash ||
		len(r.Command) == 0 || r.Command[len(r.Command)-1] != pinned {
		t.Fatalf("receipt lost source/executed identity: %+v", r)
	}
	actualOpened, err := os.ReadFile(opened)
	if err != nil || strings.TrimSpace(string(actualOpened)) != pinned {
		t.Fatalf("child did not open the pinned path: %q %v", actualOpened, err)
	}
	pinnedHash, err := hashFile(pinned)
	if err != nil || pinnedHash != hash {
		t.Fatalf("executed copy lost byte identity: %s %v", pinnedHash, err)
	}
	if sourceHash, err := hashFile(rom); err != nil || sourceHash == hash {
		t.Fatalf("fixture did not rebuild the original: %s %v", sourceHash, err)
	}
}
