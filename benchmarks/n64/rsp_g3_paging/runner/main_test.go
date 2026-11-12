package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

const fixtureHash = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

func fixture(hash, variant string, zeroDPC bool) string {
	rows := []uint64{32, 64, 128, 512, 704, 640, 512, 512, 128, 1024}
	cols := []uint64{64, 128, 512, 512, 512, 512, 576, 640, 704, 512}
	dataset := fnvOffset
	for id := uint32(0); id < 10; id++ {
		dataset = (dataset ^ (100 + id)) * fnvPrime
		dataset = (dataset ^ (200 + id)) * fnvPrime
	}
	var b strings.Builder
	fmt.Fprintf(&b, "ARES; FUNCTIONAL-ONLY\nROM_SHA256=%s\nT64G3,START,version=1,variant=%s,calls=1024,fixtures=10,source_sha=1234abcd,dataset=%08x\n", hash, variant, dataset)
	clock := 100
	if zeroDPC {
		clock = 0
	}
	fmt.Fprintf(&b, "T64G3,CLOCK,dp_status=0,dpc_delta=%d,count_delta=75,nominal_count_hz=46875000,nominal_rcp_hz=62500000,scope=uncalibrated\n", clock)
	var reloads, cached, wide, invalid uint64
	lastPage := uint64(99)
	checksum := fnvOffset
	for index := uint64(0); index < 1024; index++ {
		id := (index*7 + (index/10)*3) % 10
		n := sample{}
		for _, key := range sampleKeys {
			n[key] = 0
		}
		n["index"], n["fixture"], n["rows"], n["cols"] = index, id, rows[id], cols[id]
		n["groups_seen"] = (rows[id] / 32) * (cols[id] / 64)
		n["kernel_start"], n["kernel_end"], n["kernel_dpc"], n["compute_dpc"] = 100, 700, 600, 500
		n["wall_count"], n["prep_count"], n["timing_valid"] = 900, 30, 1
		n["input_crc"], n["expected_crc"], n["output_crc"] = 100+id, 200+id, 200+id
		if zeroDPC {
			n["kernel_start"], n["kernel_end"], n["kernel_dpc"], n["compute_dpc"], n["timing_valid"] = 0, 0, 0, 0, 0
			invalid++
		}
		page := uint64(1)
		if cols[id] > 512 {
			page = 2
			wide++
		} else {
			cached++
		}
		if variant == "paged" {
			n["page"] = page
			if page != lastPage {
				n["reload"], n["page_bytes"] = 1, 2048+page*8
				n["load_issue_count"], n["load_ready_count"], n["load_observed_count"] = 1000, 1200, 200
				n["load_wait_count"], n["load_enqueue_count"] = 150, 20
				reloads++
			}
		}
		lastPage = page
		b.WriteString("T64G3,SAMPLE")
		for _, key := range sampleKeys {
			fmt.Fprintf(&b, ",%s=%d", key, n[key])
		}
		b.WriteByte('\n')
		checksum = (checksum ^ uint32(n["output_crc"])) * fnvPrime
	}
	fmt.Fprintf(&b, "T64G3,DONE,ok=1,calls=1024,oracle_errors=0,guard_errors=0,timing_invalid=%d,reloads=%d,cached_calls=%d,wide_calls=%d,checksum=%d\n", invalid, reloads, cached, wide, checksum)
	return b.String()
}
func parse(log, variant string) (*trace, error) {
	return parseWithHash(log, variant, fixtureHash)
}
func parseWithHash(log, variant, hash string) (*trace, error) {
	t := newTrace(hash, variant)
	w := &captureWriter{raw: &bytes.Buffer{}, trace: t}
	_, err := w.Write([]byte(log))
	if err != nil {
		return t, err
	}
	return t, w.finish()
}
func TestValidPairAndUncalibratedTiming(t *testing.T) {
	for _, zero := range []bool{false, true} {
		a, err := parse(fixture(fixtureHash, "generic", zero), "generic")
		if err != nil {
			t.Fatal(err)
		}
		b, err := parse(fixture(fixtureHash, "paged", zero), "paged")
		if err != nil {
			t.Fatal(err)
		}
		r := pairReceipt{}
		if err = compare(a, b, &r); err != nil {
			t.Fatal(err)
		}
		if r.MatchedSamples != 1024 {
			t.Fatal("lost samples")
		}
		if zero && (r.PairedValidTimingSamples != 0 || r.Ratios["compute_dpc_paired_valid_samples"] != nil) {
			t.Fatal("invalid DPC became timing evidence")
		}
		if !zero && (r.PairedValidTimingSamples != 1024 || *r.Ratios["kernel_dpc_paired_valid_samples"] != 1) {
			t.Fatal("wrong paired timing ratio")
		}
	}
}
func TestMalformedCapturesFailClosed(t *testing.T) {
	good := fixture(fixtureHash, "paged", false)
	lines := strings.SplitAfter(good, "\n")
	cases := map[string]string{
		"missing_start":          strings.Replace(good, lines[2], "", 1),
		"duplicate_clock":        strings.Replace(good, lines[3], lines[3]+lines[3], 1),
		"missing_sample":         strings.Replace(good, lines[5], "", 1),
		"duplicate_sample":       strings.Replace(good, lines[5], lines[5]+lines[5], 1),
		"reordered_samples":      strings.Replace(good, lines[4]+lines[5], lines[5]+lines[4], 1),
		"unknown_record":         strings.Replace(good, "T64G3,DONE", "T64G3,UNKNOWN,x=1\nT64G3,DONE", 1),
		"extra_field":            strings.Replace(good, ",rows=32,", ",extra=0,rows=32,", 1),
		"missing_field":          strings.Replace(good, ",prep_count=30", "", 1),
		"duplicate_field":        strings.Replace(good, ",prep_count=30", ",prep_count=30,prep_count=30", 1),
		"wrong_fixture_schedule": strings.Replace(good, "fixture=0,", "fixture=1,", 1),
		"shape":                  strings.Replace(good, "rows=32,", "rows=33,", 1),
		"groups":                 strings.Replace(good, "groups_seen=1,", "groups_seen=2,", 1),
		"output":                 strings.Replace(good, "output_crc=200,", "output_crc=201,", 1),
		"guard":                  strings.Replace(good, "guard_errors=0,", "guard_errors=1,", 1),
		"guest_error":            strings.Replace(good, ",errors=0,", ",errors=1,", 1),
		"uint32_overflow":        strings.Replace(good, "wall_count=900,", "wall_count=4294967296,", 1),
		"nondecimal":             strings.Replace(good, "wall_count=900,", "wall_count=0x384,", 1),
		"kernel_delta":           strings.Replace(good, "kernel_end=700,", "kernel_end=701,", 1),
		"compute_exceeds_kernel": strings.Replace(good, "compute_dpc=500,", "compute_dpc=601,", 1),
		"timing_valid":           strings.Replace(good, "timing_valid=1", "timing_valid=0", 1),
		"wrong_page":             strings.Replace(good, "page=1,reload=1", "page=2,reload=1", 1),
		"missing_first_reload":   strings.Replace(good, "page=1,reload=1", "page=1,reload=0", 1),
		"page_alignment":         strings.Replace(good, "page_bytes=2056,", "page_bytes=2057,", 1),
		"page_too_large":         strings.Replace(good, "page_bytes=2056,", "page_bytes=3592,", 1),
		"load_delta":             strings.Replace(good, "load_ready_count=1200,", "load_ready_count=1201,", 1),
		"load_wait":              strings.Replace(good, "load_wait_count=150,", "load_wait_count=201,", 1),
		"load_enqueue":           strings.Replace(good, "load_enqueue_count=20,", "load_enqueue_count=201,", 1),
		"load_without_reload":    strings.Replace(good, "page_bytes=0,", "page_bytes=8,", 1),
		"done_count":             strings.Replace(good, "DONE,ok=1,calls=1024", "DONE,ok=1,calls=1023", 1),
		"done_checksum":          strings.Replace(good, fmt.Sprintf("checksum=%d", checksumForTest(good)), "checksum=0", 1),
		"failed_done":            strings.Replace(good, "DONE,ok=1", "DONE,ok=0", 1),
		"truncated_done":         strings.TrimSuffix(good, "\n"),
		"record_after_done":      good + "T64G3,CLOCK,x=0\n",
		"crash_after_done":       good + "RSP CRASH\n",
		"stale_rom":              strings.Replace(good, fixtureHash, strings.Repeat("0", 64), 1),
		"no_provenance":          strings.TrimPrefix(good, "ARES; FUNCTIONAL-ONLY\n"),
		"bad_dataset":            strings.Replace(good, "dataset=", "dataset=0", 1),
	}
	for name, log := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := parse(log, "paged"); err == nil {
				t.Fatal("accepted malformed capture")
			}
		})
	}
}
func checksumForTest(log string) uint64 {
	// Parse the already-known-good fixture once to locate its terminal digest.
	t, err := parse(log, "paged")
	if err != nil {
		panic(err)
	}
	return uint64(t.checksum)
}
func TestCounterWrapAndCrossRunIdentity(t *testing.T) {
	good := fixture(fixtureHash, "paged", false)
	wrap := strings.Replace(good, "kernel_start=100,kernel_end=700,", "kernel_start=16776916,kernel_end=300,", 1)
	wrap = strings.Replace(wrap, "load_issue_count=1000,load_ready_count=1200,", "load_issue_count=4294967196,load_ready_count=100,", 1)
	if _, err := parse(wrap, "paged"); err != nil {
		t.Fatal(err)
	}
	a, _ := parse(fixture(fixtureHash, "generic", false), "generic")
	b, _ := parse(good, "paged")
	b.source = "8765abcd"
	if err := compare(a, b, &pairReceipt{}); err == nil {
		t.Fatal("accepted unrelated source")
	}
	b.source = a.source
	b.samples[0]["input_crc"]++
	if err := compare(a, b, &pairReceipt{}); err == nil {
		t.Fatal("accepted unequal paired input")
	}
}
func TestRunnerChild(t *testing.T) {
	if os.Getenv("T64G3_RUNNER_CHILD") != "1" {
		return
	}
	switch os.Args[len(os.Args)-1] {
	case "done":
		fmt.Print(fixture(fixtureHash, "generic", false))
	case "crash":
		fmt.Println("RSP CRASH")
	case "premature":
		fmt.Println("no guest completion")
		os.Exit(0)
	case "timeout":
	default:
		os.Exit(2)
	}
	time.Sleep(30 * time.Second)
	os.Exit(0)
}
func TestOwnChildLifetime(t *testing.T) {
	t.Setenv("T64G3_RUNNER_CHILD", "1")
	for _, mode := range []string{"done", "crash", "premature", "timeout"} {
		t.Run(mode, func(t *testing.T) {
			deadline := 5 * time.Second
			if mode == "timeout" {
				deadline = 100 * time.Millisecond
			}
			ctx, cancel := context.WithTimeout(context.Background(), deadline)
			defer cancel()
			var raw bytes.Buffer
			err := capture(ctx, []string{os.Args[0], "-test.run=TestRunnerChild", "--", mode}, &raw, newTrace(fixtureHash, "generic"))
			if (err == nil) != (mode == "done") {
				t.Fatalf("mode %s: %v", mode, err)
			}
		})
	}
}
func writePair(t *testing.T, dir string) (string, string, string, string) {
	t.Helper()
	roms := []string{filepath.Join(dir, "generic.z64"), filepath.Join(dir, "paged.z64")}
	logs := []string{filepath.Join(dir, "generic.log"), filepath.Join(dir, "paged.log")}
	for i, variant := range []string{"generic", "paged"} {
		data := make([]byte, 65536)
		data[0] = byte(i)
		if err := os.WriteFile(roms[i], data, 0600); err != nil {
			t.Fatal(err)
		}
		hash, err := hashFile(roms[i])
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(logs[i], []byte(fixture(hash, variant, false)), 0600); err != nil {
			t.Fatal(err)
		}
	}
	return roms[0], roms[1], logs[0], logs[1]
}
func TestOfflinePairReceiptsAndOverwriteRefusal(t *testing.T) {
	dir := t.TempDir()
	a, b, al, bl := writePair(t, dir)
	out := filepath.Join(dir, "run")
	args := []string{"--baseline", a, "--paged", b, "--baseline-log", al, "--paged-log", bl, "--out", out}
	if err := runCLI(args); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(out, "receipt.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r pairReceipt
	if err = json.Unmarshal(data, &r); err != nil {
		t.Fatal(err)
	}
	if !r.Passed || r.Evidence != "ARES" || r.MatchedSamples != 1024 || r.Baseline.ExecutedROMPath != "" || r.Baseline.SourceROMPath != a {
		t.Fatalf("bad receipt: %+v", r)
	}
	for _, v := range []runReceipt{r.Baseline, r.Paged} {
		hash, err := hashFile(v.ROMPath)
		if err != nil || hash != v.ROMSHA256 {
			t.Fatal("lost pinned identity")
		}
		info, err := os.Stat(v.ROMPath)
		if err != nil || info.Mode().Perm() != 0444 {
			t.Fatal("ROM not read-only")
		}
	}
	if err = runCLI(args); err == nil {
		t.Fatal("overwrote paired capture")
	}
}
func TestPinRejectsStaleSource(t *testing.T) {
	dir := t.TempDir()
	source := filepath.Join(dir, "source.z64")
	if err := os.WriteFile(source, []byte("original"), 0600); err != nil {
		t.Fatal(err)
	}
	hash, _ := hashFile(source)
	if err := os.WriteFile(source, []byte("rebuilt"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := pinROM(source, filepath.Join(dir, "pinned.z64"), hash); err == nil {
		t.Fatal("accepted stale source hash")
	}
}

func TestPinnedLegacyPhysicalLoadCounter(t *testing.T) {
	hashes := []string{
		"6c9ee2c6e25b8fbd7e55daa92acc87c339e82de914e4f932825fce19c001f031",
		"df3dcd1a871e687f8f44cc6caf8fd8bcd541b7f74b58d68d680df5f54dfa9ad6",
		"ff16804ee8803a8ae401589d844c71c8164a58f15c1e94fee9d604a76f300832",
	}
	for _, hash := range hashes {
		good := strings.Replace(fixture(hash, "paged", false), "ARES; FUNCTIONAL-ONLY", "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED", 1)
		short := strings.Replace(good, "load_observed_count=200,", "load_observed_count=199,", 1)
		for _, wrap := range []bool{false, true} {
			log := short
			if wrap {
				log = strings.Replace(log, "load_issue_count=1000,load_ready_count=1200,", "load_issue_count=4294967196,load_ready_count=100,", 1)
			}
			trace, err := parseWithHash(log, "paged", hash)
			if err != nil {
				t.Fatal(err)
			}
			var receipt runReceipt
			summarize(&receipt, trace)
			if receipt.LogVersion != 1 || receipt.LegacyLoadOneTickShort != 1 || trace.samples[0]["load_observed_count"] != 199 {
				t.Fatal("legacy adapter lost evidence or rewrote raw sample")
			}
			if receipt.Totals["load_endpoint_count_sum"] != trace.reloads*200 ||
				receipt.Totals["load_observed_count_sum"] != trace.reloads*200-1 ||
				!strings.Contains(receipt.LoadCounterPolicy, "pinned v1 physical ROM") {
				t.Fatal("legacy duration policy or endpoint totals missing")
			}
		}
		cases := map[string]string{
			"ares":              strings.Replace(short, "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED", "ARES; FUNCTIONAL-ONLY", 1),
			"v2":                strings.Replace(short, "version=1,", "version=2,", 1),
			"opposite_sign":     strings.Replace(good, "load_observed_count=200,", "load_observed_count=201,", 1),
			"two_ticks_short":   strings.Replace(good, "load_observed_count=200,", "load_observed_count=198,", 1),
			"unsigned_rollover": strings.Replace(strings.Replace(good, "load_ready_count=1200,", "load_ready_count=1000,", 1), "load_observed_count=200,", "load_observed_count=4294967295,", 1),
		}
		for name, log := range cases {
			t.Run(hash[:8]+"/"+name, func(t *testing.T) {
				if _, err := parseWithHash(log, "paged", hash); err == nil {
					t.Fatal("accepted counter discrepancy outside pinned legacy contract")
				}
			})
		}
		unknown := strings.Replace(short, hash, fixtureHash, 1)
		if _, err := parse(unknown, "paged"); err == nil {
			t.Fatal("accepted discrepancy from unrecognized ROM")
		}
	}
}

func TestV2CountersRemainStrictAndVersionPairsMatch(t *testing.T) {
	var traces [2]*trace
	for i, variant := range []string{"generic", "paged"} {
		log := strings.Replace(fixture(fixtureHash, variant, false), "version=1,", "version=2,", 1)
		var err error
		traces[i], err = parse(log, variant)
		if err != nil {
			t.Fatal(err)
		}
		var receipt runReceipt
		summarize(&receipt, traces[i])
		if receipt.LogVersion != 2 || receipt.LegacyLoadOneTickShort != 0 || receipt.LoadCounterPolicy != "strict uint32 endpoint difference" {
			t.Fatal("v2 did not retain strict snapshot contract")
		}
	}
	if err := compare(traces[0], traces[1], &pairReceipt{}); err != nil {
		t.Fatal(err)
	}
	traces[0].version = 1
	if err := compare(traces[0], traces[1], &pairReceipt{}); err == nil {
		t.Fatal("accepted mixed instrumentation versions")
	}
}
