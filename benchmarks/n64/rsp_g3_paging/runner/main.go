// Sequential bounded Ares captures and strict generic/paged comparison.
// No console access; the separate adapter brackets hardware sessions.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	defaultAres = "/Applications/ares.app/Contents/MacOS/ares"
	maxLine     = 1024 * 1024
	callsV1     = 1024
	fixturesV1  = 10
	fnvOffset   = uint32(2166136261)
	fnvPrime    = uint32(16777619)
)

var sampleKeys = strings.Fields("index fixture rows cols page reload page_bytes groups_seen compute_dpc kernel_dpc kernel_start kernel_end wall_count prep_count load_issue_count load_ready_count load_observed_count load_wait_count load_enqueue_count input_crc expected_crc output_crc errors guard_errors timing_valid")
var loadKeys = strings.Fields("page_bytes load_issue_count load_ready_count load_observed_count load_wait_count load_enqueue_count")

type sample map[string]uint64
type fixtureIdentity struct {
	Rows, Cols, InputCRC, ExpectedCRC uint64
}
type trace struct {
	romHash, variant, provenance, source, dataset          string
	header, started, clockSeen, done                       bool
	version, legacyLoadOneTickShort                        uint64
	expected, fixtureCount, reloads, cached, wide, invalid uint64
	checksum                                               uint32
	clock                                                  map[string]uint64
	samples                                                []sample
	fixtures                                               map[uint64]fixtureIdentity
	pageBytes                                              map[uint64]uint64
	err                                                    error
}

// These exact v1 binaries have the captured one-tick-short derived duration.
// main.c uses one Count snapshot, but its final ELF consumes MFC0 immediately
// in SUBU. The silicon mechanism is unresolved; this is a compatibility rule
// for preserved physical evidence, not a general timer tolerance. New v2
// binaries separate Count reads from their consumers and remain strict.
func legacyLoadCounterROM(hash string) bool {
	switch hash {
	case "6c9ee2c6e25b8fbd7e55daa92acc87c339e82de914e4f932825fce19c001f031", // frozen source ROM
		"df3dcd1a871e687f8f44cc6caf8fd8bcd541b7f74b58d68d680df5f54dfa9ad6", // console/deployed.z64
		"ff16804ee8803a8ae401589d844c71c8164a58f15c1e94fee9d604a76f300832": // console2/deployed.z64
		return true
	}
	return false
}

func newTrace(hash, variant string) *trace {
	return &trace{romHash: hash, variant: variant, checksum: fnvOffset,
		fixtures: map[uint64]fixtureIdentity{}, pageBytes: map[uint64]uint64{}}
}
func (t *trace) fail(format string, args ...any) {
	if t.err == nil {
		t.err = fmt.Errorf(format, args...)
	}
}
func (t *trace) fields(fields []string, keys string) map[string]string {
	kv := map[string]string{}
	for _, field := range fields {
		key, value, ok := strings.Cut(field, "=")
		if _, exists := kv[key]; !ok || key == "" || value == "" || exists {
			t.fail("malformed or duplicate field %q", field)
			return nil
		}
		kv[key] = value
	}
	want := strings.Fields(keys)
	if len(kv) != len(want) {
		t.fail("unexpected number of fields")
		return nil
	}
	for _, key := range want {
		if _, exists := kv[key]; !exists {
			t.fail("missing field %s", key)
			return nil
		}
	}
	return kv
}
func (t *trace) number(kv map[string]string, key string) uint64 {
	value := kv[key]
	for _, c := range value {
		if c < '0' || c > '9' {
			t.fail("nondecimal unsigned field %s", key)
			return 0
		}
	}
	n, err := strconv.ParseUint(value, 10, 32)
	if err != nil {
		t.fail("invalid uint32 field %s", key)
	}
	return n
}
func validID(value string) bool {
	if len(value) != 8 {
		return false
	}
	_, err := hex.DecodeString(value)
	return err == nil
}
func (t *trace) line(line string) {
	if t.err != nil {
		return
	}
	line = strings.TrimSpace(line)
	for _, marker := range []string{"RSP CRASH", "T64BENCH,CRASH", "T64G3,FAIL", "T64G3,ERROR"} {
		if strings.Contains(line, marker) {
			t.fail("guest failure: %s", line)
			return
		}
	}
	switch line {
	case "ARES; FUNCTIONAL-ONLY", "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED":
		if t.provenance != "" || t.started {
			t.fail("duplicate/out-of-order provenance")
			return
		}
		t.provenance = line
		return
	}
	if strings.HasPrefix(line, "ROM_SHA256=") {
		if t.header || t.started || strings.TrimPrefix(line, "ROM_SHA256=") != t.romHash {
			t.fail("duplicate/out-of-order/mismatched ROM_SHA256")
			return
		}
		t.header = true
		return
	}
	at := strings.Index(line, "T64G3,")
	if at < 0 {
		return
	}
	if !t.header || t.provenance == "" {
		t.fail("record before provenance/ROM header")
		return
	}
	if t.done {
		t.fail("record after DONE")
		return
	}
	fields := strings.Split(line[at:], ",")
	if len(fields) < 3 {
		t.fail("malformed G3 record")
		return
	}
	switch fields[1] {
	case "START":
		if t.started {
			t.fail("duplicate START")
			return
		}
		kv := t.fields(fields[2:], "version variant calls fixtures source_sha dataset")
		if t.err != nil {
			return
		}
		version, calls, fixtures := t.number(kv, "version"), t.number(kv, "calls"), t.number(kv, "fixtures")
		if t.err != nil {
			return
		}
		if (version != 1 && version != 2) || calls != callsV1 || fixtures != fixturesV1 || kv["variant"] != t.variant ||
			!validID(kv["source_sha"]) || !validID(kv["dataset"]) {
			t.fail("unsupported START identity/counts")
			return
		}
		t.started, t.expected, t.fixtureCount, t.version = true, calls, fixtures, version
		t.source, t.dataset = strings.ToLower(kv["source_sha"]), strings.ToLower(kv["dataset"])
	case "CLOCK":
		if !t.started || t.clockSeen || len(t.samples) != 0 {
			t.fail("out-of-order CLOCK")
			return
		}
		kv := t.fields(fields[2:], "dp_status dpc_delta count_delta nominal_count_hz nominal_rcp_hz scope")
		if t.err != nil {
			return
		}
		t.clock = map[string]uint64{}
		for _, key := range strings.Fields("dp_status dpc_delta count_delta nominal_count_hz nominal_rcp_hz") {
			t.clock[key] = t.number(kv, key)
		}
		if t.err != nil {
			return
		}
		if t.clock["dpc_delta"] > 0xffffff || t.clock["nominal_count_hz"] != 46875000 ||
			t.clock["nominal_rcp_hz"] != 62500000 || kv["scope"] != "uncalibrated" {
			t.fail("invalid CLOCK")
			return
		}
		t.clockSeen = true
	case "SAMPLE":
		if !t.started || !t.clockSeen {
			t.fail("SAMPLE before CLOCK")
			return
		}
		kv := t.fields(fields[2:], strings.Join(sampleKeys, " "))
		if t.err != nil {
			return
		}
		n := sample{}
		for _, key := range sampleKeys {
			n[key] = t.number(kv, key)
		}
		if t.err != nil {
			return
		}
		index := uint64(len(t.samples))
		if n["index"] != index || index >= t.expected || n["fixture"] >= t.fixtureCount ||
			n["fixture"] != (index*7+(index/10)*3)%10 {
			t.fail("nonsequential/invalid sample identity at %d", index)
			return
		}
		if n["rows"] == 0 || n["rows"]%32 != 0 || n["cols"] == 0 || n["cols"]%64 != 0 ||
			n["groups_seen"] != (n["rows"]/32)*(n["cols"]/64) {
			t.fail("invalid shape/group count at %d", index)
			return
		}
		if n["errors"] != 0 || n["guard_errors"] != 0 || n["output_crc"] != n["expected_crc"] {
			t.fail("numerical/guard mismatch at %d", index)
			return
		}
		id := fixtureIdentity{n["rows"], n["cols"], n["input_crc"], n["expected_crc"]}
		if old, exists := t.fixtures[n["fixture"]]; exists && old != id {
			t.fail("fixture identity changed at %d", index)
			return
		}
		if n["kernel_start"] > 0xffffff || n["kernel_end"] > 0xffffff || n["kernel_dpc"] > 0xffffff ||
			(n["kernel_end"]-n["kernel_start"])&0xffffff != n["kernel_dpc"] || n["compute_dpc"] > n["kernel_dpc"] {
			t.fail("inconsistent kernel/compute counters at %d", index)
			return
		}
		valid := uint64(0)
		if t.clock["dpc_delta"] != 0 && n["kernel_dpc"] != 0 && n["compute_dpc"] != 0 && n["wall_count"] < (1<<24)*3/4 {
			valid = 1
		}
		if n["timing_valid"] != valid {
			t.fail("invalid timing_valid at %d", index)
			return
		}
		wantPage := uint64(1)
		if n["cols"] > 512 {
			wantPage = 2
		}
		wantReload := uint64(0)
		if t.variant == "generic" {
			wantPage = 0
		} else if index == 0 || t.samples[index-1]["page"] != wantPage {
			wantReload = 1
		}
		if n["page"] != wantPage || n["reload"] != wantReload {
			t.fail("invalid page/reload transition at %d", index)
			return
		}
		if wantReload == 0 {
			for _, key := range loadKeys {
				if n[key] != 0 {
					t.fail("nonzero %s without reload at %d", key, index)
					return
				}
			}
		} else {
			size := n["page_bytes"]
			endpointDelta := uint64(uint32(n["load_ready_count"] - n["load_issue_count"]))
			legacyShort := t.version == 1 && t.provenance == "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED" &&
				legacyLoadCounterROM(t.romHash) && endpointDelta > 0 && n["load_observed_count"] == endpointDelta-1
			if size == 0 || size%8 != 0 || size > 3584 ||
				(endpointDelta != n["load_observed_count"] && !legacyShort) ||
				n["load_wait_count"] > n["load_observed_count"] || n["load_enqueue_count"] > n["load_observed_count"] {
				t.fail("invalid reload size/counts at %d", index)
				return
			}
			if old, exists := t.pageBytes[wantPage]; exists && old != size {
				t.fail("page size changed")
				return
			}
			t.pageBytes[wantPage] = size
			t.reloads++
			if legacyShort {
				t.legacyLoadOneTickShort++
			}
		}
		t.fixtures[n["fixture"]] = id
		if n["cols"] <= 512 {
			t.cached++
		} else {
			t.wide++
		}
		t.invalid += 1 - valid
		t.checksum = (t.checksum ^ uint32(n["output_crc"])) * fnvPrime
		t.samples = append(t.samples, n)
	case "DONE":
		kv := t.fields(fields[2:], "ok calls oracle_errors guard_errors timing_invalid reloads cached_calls wide_calls checksum")
		if t.err != nil {
			return
		}
		n := sample{}
		for key := range kv {
			n[key] = t.number(kv, key)
		}
		if t.err != nil {
			return
		}
		if !t.started || !t.clockSeen || uint64(len(t.samples)) != t.expected || len(t.samples) < 1000 ||
			uint64(len(t.fixtures)) != t.fixtureCount || t.cached == 0 || t.wide == 0 ||
			n["ok"] != 1 || n["calls"] != t.expected || n["oracle_errors"] != 0 || n["guard_errors"] != 0 ||
			n["timing_invalid"] != t.invalid || n["reloads"] != t.reloads || n["cached_calls"] != t.cached ||
			n["wide_calls"] != t.wide || n["checksum"] != uint64(t.checksum) {
			t.fail("incomplete/mismatched DONE summary")
			return
		}
		dataset := fnvOffset
		for i := uint64(0); i < t.fixtureCount; i++ {
			id, ok := t.fixtures[i]
			if !ok {
				t.fail("missing fixture")
				return
			}
			dataset = (dataset ^ uint32(id.InputCRC)) * fnvPrime
			dataset = (dataset ^ uint32(id.ExpectedCRC)) * fnvPrime
		}
		if fmt.Sprintf("%08x", dataset) != t.dataset {
			t.fail("dataset digest mismatch")
			return
		}
		t.done = true
	default:
		t.fail("unknown T64G3 record %q", fields[1])
	}
}
func (t *trace) finish() error {
	if t.err != nil {
		return t.err
	}
	if !t.header || t.provenance == "" || !t.started || !t.clockSeen || !t.done {
		return errors.New("incomplete capture: missing provenance, ROM header, START, CLOCK or DONE")
	}
	return nil
}

// os/exec copies both child streams through this writer. The lock also makes
// raw-byte preservation and state transitions safe if a caller writes directly.
type captureWriter struct {
	mu      sync.Mutex
	raw     io.Writer
	trace   *trace
	pending []byte
	cancel  context.CancelFunc
	err     error
}

func (w *captureWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	n, err := w.raw.Write(p)
	if err == nil && n != len(p) {
		err = io.ErrShortWrite
	}
	if err != nil {
		w.err = err
		if w.cancel != nil {
			w.cancel()
		}
		return n, err
	}
	w.pending = append(w.pending, p...)
	for {
		at := bytes.IndexByte(w.pending, '\n')
		if at < 0 {
			break
		}
		if at > maxLine {
			w.trace.fail("capture line exceeds limit")
		} else {
			w.trace.line(string(w.pending[:at]))
		}
		w.pending = w.pending[at+1:]
		if (w.trace.err != nil || w.trace.done) && w.cancel != nil {
			w.cancel()
		}
	}
	if len(w.pending) > maxLine {
		w.trace.fail("unterminated capture line exceeds limit")
		w.pending = nil
		if w.cancel != nil {
			w.cancel()
		}
	}
	return n, nil
}

func (w *captureWriter) finish() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.err != nil {
		return w.err
	}
	// A truncated terminal record is not a completed capture.
	if strings.Contains(string(w.pending), "T64G3,") {
		return errors.New("unterminated G3 record")
	}
	return w.trace.finish()
}

func capture(ctx context.Context, command []string, log io.Writer, t *trace) error {
	childCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	writer := &captureWriter{raw: log, trace: t, cancel: cancel}
	cmd := exec.CommandContext(childCtx, command[0], command[1:]...)
	cmd.Stdout, cmd.Stderr = writer, writer
	cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
	// After DONE, failure or timeout, reap only this child; forcibly kill it
	// if graceful termination or stream drainage does not complete.
	cmd.WaitDelay = 2 * time.Second
	runErr := cmd.Run()
	if ctx.Err() != nil {
		return fmt.Errorf("capture timeout/cancellation: %w", ctx.Err())
	}
	if err := writer.finish(); err != nil {
		return err
	}
	// A complete clean DONE triggers our SIGTERM and thus a nonzero wait status.
	if t.done {
		return nil
	}
	return fmt.Errorf("child exited without complete capture: %v", runErr)
}

func hashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err = io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// Pin the input in the fresh run directory before starting any child. Builds may
// replace the original path while Ares is starting; the executed bytes must match
// the hash captured before the copy, and the private copy must be read-only.
func pinROM(source, destination, expectedHash string) error {
	input, err := os.Open(source)
	if err != nil {
		return err
	}
	defer input.Close()
	output, err := os.OpenFile(destination, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_, copyErr := io.Copy(output, input)
	closeErr := output.Close()
	if copyErr != nil {
		return copyErr
	}
	if closeErr != nil {
		return closeErr
	}
	actualHash, err := hashFile(destination)
	if err != nil {
		return err
	}
	if actualHash != expectedHash {
		return errors.New("ROM changed while preparing the pinned copy")
	}
	return os.Chmod(destination, 0444)
}

type runReceipt struct {
	Schema                 string                       `json:"schema"`
	Variant                string                       `json:"variant"`
	Evidence               string                       `json:"evidence"`
	Scope                  string                       `json:"scope"`
	Passed                 bool                         `json:"passed"`
	Error                  string                       `json:"error,omitempty"`
	SourceROMPath          string                       `json:"source_rom_path"`
	ROMPath                string                       `json:"rom_path"`
	ExecutedROMPath        string                       `json:"executed_rom_path,omitempty"`
	ROMSHA256              string                       `json:"rom_sha256"`
	LogPath                string                       `json:"raw_log_path"`
	LogSHA256              string                       `json:"raw_log_sha256"`
	Executable             string                       `json:"executable,omitempty"`
	ExecutableSHA256       string                       `json:"executable_sha256,omitempty"`
	Version                string                       `json:"executable_version,omitempty"`
	SettingsTemplate       string                       `json:"settings_template,omitempty"`
	SettingsTemplateSHA256 string                       `json:"settings_template_sha256,omitempty"`
	Command                []string                     `json:"command,omitempty"`
	Timeout                string                       `json:"timeout"`
	LogVersion             uint64                       `json:"log_version"`
	LoadCounterPolicy      string                       `json:"load_counter_policy"`
	LegacyLoadOneTickShort uint64                       `json:"legacy_load_one_tick_short_samples"`
	SourceSHA              string                       `json:"source_sha"`
	Dataset                string                       `json:"dataset"`
	Clock                  map[string]uint64            `json:"uncalibrated_clock_observation,omitempty"`
	PageBytes              map[uint64]uint64            `json:"padded_page_bytes,omitempty"`
	Totals                 map[string]uint64            `json:"totals"`
	ByFixture              map[uint64]map[string]uint64 `json:"totals_per_fixture"`
	Samples                []sample                     `json:"samples"`
	Checksum               uint32                       `json:"checksum"`
}
type pairReceipt struct {
	Schema                   string              `json:"schema"`
	Passed                   bool                `json:"passed"`
	Error                    string              `json:"error,omitempty"`
	Evidence                 string              `json:"evidence"`
	Scope                    string              `json:"scope"`
	Baseline                 runReceipt          `json:"baseline"`
	Paged                    runReceipt          `json:"paged"`
	MatchedSamples           uint64              `json:"matched_samples"`
	PairedValidTimingSamples uint64              `json:"paired_valid_timing_samples"`
	Ratios                   map[string]*float64 `json:"paged_over_generic_timing_ratios"`
}
type runOptions struct {
	ares, settingsTemplate string
	timeout                time.Duration
}

func writeJSON(path string, value any) error {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	_, err = f.Write(append(data, '\n'))
	closeErr := f.Close()
	if err != nil {
		return err
	}
	return closeErr
}
func addTotals(totals map[string]uint64, s sample) {
	totals["calls"]++
	totals["reloads"] += s["reload"]
	totals["timing_invalid"] += 1 - s["timing_valid"]
	// Preserve the guest-derived observation verbatim; expose a separate,
	// reproducible duration from its immutable uint32 endpoints.
	totals["load_endpoint_count_sum"] += uint64(uint32(s["load_ready_count"] - s["load_issue_count"]))
	for _, key := range strings.Fields("wall_count prep_count compute_dpc kernel_dpc load_observed_count load_wait_count load_enqueue_count") {
		totals[key+"_sum"] += s[key]
	}
	if s["cols"] <= 512 {
		totals["cached_calls"]++
	} else {
		totals["wide_calls"]++
	}
}
func summarize(r *runReceipt, t *trace) {
	if t == nil {
		return
	}
	r.LogVersion, r.LegacyLoadOneTickShort = t.version, t.legacyLoadOneTickShort
	r.LoadCounterPolicy = "strict uint32 endpoint difference"
	if t.version == 1 && t.provenance == "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED" && legacyLoadCounterROM(t.romHash) {
		r.LoadCounterPolicy = "pinned v1 physical ROM: guest duration equals endpoint difference or is one tick short; raw observations retained; use load_endpoint_count_sum"
	}
	r.SourceSHA, r.Dataset, r.Clock, r.PageBytes = t.source, t.dataset, t.clock, t.pageBytes
	r.Samples, r.Checksum = t.samples, t.checksum
	r.Totals = map[string]uint64{}
	r.ByFixture = map[uint64]map[string]uint64{}
	for _, s := range t.samples {
		addTotals(r.Totals, s)
		if r.ByFixture[s["fixture"]] == nil {
			r.ByFixture[s["fixture"]] = map[string]uint64{}
		}
		addTotals(r.ByFixture[s["fixture"]], s)
	}
	switch t.provenance {
	case "ARES; FUNCTIONAL-ONLY":
		r.Evidence = "ARES"
		r.Scope = "Functional emulator capture only. Counters and ratios are emulator observations, not physical speedup or RSP active-cycle measurements."
	case "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED":
		r.Evidence = "MEASURED-PHYS; UNREVIEWED"
		r.Scope = "Caller-supplied physical provenance. This validator checks bytes and guest results; it does not establish hardware identity, ROM readback, park verification or calibrated timing."
	default:
		r.Evidence = "UNVERIFIED"
		r.Scope = "Incomplete capture; no performance claim."
	}
}
func runVariant(source, inputLog, out, variant string, opts runOptions) (r runReceipt, t *trace, retErr error) {
	r = runReceipt{Schema: "tensor64-rsp-g3-paging-run-v1", Variant: variant, SourceROMPath: source,
		ROMPath: filepath.Join(out, "executed-"+filepath.Base(source)), LogPath: filepath.Join(out, "raw.log"), Timeout: opts.timeout.String()}
	if retErr = os.Mkdir(out, 0755); retErr != nil {
		return
	}
	defer func() {
		summarize(&r, t)
		r.Passed = retErr == nil
		if retErr != nil {
			r.Error = retErr.Error()
		}
		if err := writeJSON(filepath.Join(out, "receipt.json"), r); retErr == nil {
			retErr = err
		}
	}()
	r.ROMSHA256, retErr = hashFile(source)
	if retErr != nil {
		return
	}
	retErr = pinROM(source, r.ROMPath, r.ROMSHA256)
	if retErr != nil {
		return
	}
	t = newTrace(r.ROMSHA256, variant)
	var raw *os.File
	raw, retErr = os.OpenFile(r.LogPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if retErr != nil {
		return
	}
	defer func() {
		closeErr := raw.Close()
		var hashErr error
		r.LogSHA256, hashErr = hashFile(r.LogPath)
		if retErr == nil {
			retErr = closeErr
		}
		if retErr == nil {
			retErr = hashErr
		}
	}()
	if inputLog != "" {
		var input *os.File
		input, retErr = os.Open(inputLog)
		if retErr != nil {
			return
		}
		w := &captureWriter{raw: raw, trace: t}
		_, retErr = io.Copy(w, input)
		closeErr := input.Close()
		if retErr == nil {
			retErr = closeErr
		}
		if retErr == nil {
			retErr = w.finish()
		}
		return
	}
	var executable string
	executable, retErr = exec.LookPath(opts.ares)
	if retErr != nil {
		return
	}
	r.Executable, retErr = filepath.Abs(executable)
	if retErr != nil {
		return
	}
	r.ExecutableSHA256, retErr = hashFile(r.Executable)
	if retErr != nil {
		return
	}
	versionCtx, stop := context.WithTimeout(context.Background(), 5*time.Second)
	version, err := exec.CommandContext(versionCtx, r.Executable, "--version").CombinedOutput()
	stop()
	if err != nil {
		retErr = fmt.Errorf("Ares version query: %w", err)
		return
	}
	r.Version = strings.TrimSpace(string(version))
	template := opts.settingsTemplate
	if template == "" {
		var home string
		home, retErr = os.UserHomeDir()
		if retErr != nil {
			return
		}
		template = filepath.Join(home, "Library", "Application Support", "ares", "settings.bml")
	}
	r.SettingsTemplate, retErr = filepath.Abs(template)
	if retErr != nil {
		return
	}
	var seed []byte
	seed, retErr = os.ReadFile(r.SettingsTemplate)
	if retErr != nil {
		return
	}
	if len(seed) == 0 {
		retErr = errors.New("empty Ares settings template")
		return
	}
	sum := sha256.Sum256(seed)
	r.SettingsTemplateSHA256 = hex.EncodeToString(sum[:])
	settings := filepath.Join(out, "ares-settings.bml")
	retErr = os.WriteFile(settings, seed, 0600)
	if retErr != nil {
		return
	}
	header := "ARES; FUNCTIONAL-ONLY\nROM_SHA256=" + r.ROMSHA256 + "\n"
	t.line("ARES; FUNCTIONAL-ONLY")
	t.line("ROM_SHA256=" + r.ROMSHA256)
	_, retErr = io.WriteString(raw, header)
	if retErr != nil {
		return
	}
	r.ExecutedROMPath = r.ROMPath
	r.Command = []string{r.Executable, "--system", "Nintendo 64", "--no-file-prompt", "--settings-file", settings,
		"--setting", "Audio/Driver=None", "--setting", "Video/Driver=Metal", "--setting", "Video/Blocking=false",
		"--setting", "Input/Defocus=Block", "--setting", "Nintendo64/ExpansionPak=true", r.ROMPath}
	ctx, cancel := context.WithTimeout(context.Background(), opts.timeout)
	retErr = capture(ctx, r.Command, raw, t)
	cancel()
	if retErr == nil {
		var after string
		after, retErr = hashFile(r.ROMPath)
		if retErr == nil && after != r.ROMSHA256 {
			retErr = errors.New("pinned ROM changed during execution")
		}
	}
	return
}
func ratio(numerator, denominator uint64) *float64 {
	if denominator == 0 {
		return nil
	}
	value := float64(numerator) / float64(denominator)
	return &value
}
func compare(a, b *trace, receipt *pairReceipt) error {
	if err := a.finish(); err != nil {
		return err
	}
	if err := b.finish(); err != nil {
		return err
	}
	if a.variant != "generic" || b.variant != "paged" || a.provenance != b.provenance ||
		a.version != b.version || a.source != b.source || a.dataset != b.dataset || a.expected != b.expected || len(a.samples) != len(b.samples) {
		return errors.New("baseline/paged provenance, version, source, dataset or counts differ")
	}
	var aw, bw, ak, bk, ac, bc uint64
	for i, left := range a.samples {
		right := b.samples[i]
		for _, key := range strings.Fields("index fixture rows cols input_crc expected_crc output_crc") {
			if left[key] != right[key] {
				return fmt.Errorf("baseline/paged %s differs at sample %d", key, i)
			}
		}
		aw += left["wall_count"]
		bw += right["wall_count"]
		if left["timing_valid"] == 1 && right["timing_valid"] == 1 {
			receipt.PairedValidTimingSamples++
			ak += left["kernel_dpc"]
			bk += right["kernel_dpc"]
			ac += left["compute_dpc"]
			bc += right["compute_dpc"]
		}
	}
	receipt.MatchedSamples = uint64(len(a.samples))
	receipt.Ratios = map[string]*float64{
		"wall_count_all_samples":           ratio(bw, aw),
		"kernel_dpc_paired_valid_samples":  ratio(bk, ak),
		"compute_dpc_paired_valid_samples": ratio(bc, ac),
	}
	return nil
}
func runCLI(args []string) (retErr error) {
	fs := flag.NewFlagSet("rsp-g3-paging-ab", flag.ContinueOnError)
	baseline := fs.String("baseline", "", "generic ROM")
	paged := fs.String("paged", "", "paged ROM")
	baselineLog := fs.String("baseline-log", "", "existing generic raw capture; requires --paged-log")
	pagedLog := fs.String("paged-log", "", "existing paged raw capture; launches no emulator")
	out := fs.String("out", "", "new output directory")
	ares := fs.String("ares", defaultAres, "Ares executable")
	settings := fs.String("settings-template", "", "existing BML copied privately; default macOS Ares settings")
	timeout := fs.Duration("timeout", 120*time.Second, "per-ROM live process deadline, at most 10m")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *baseline == "" || *paged == "" || *out == "" || fs.NArg() != 0 || (*baselineLog == "") != (*pagedLog == "") ||
		*timeout <= 0 || *timeout > 10*time.Minute {
		return errors.New("require --baseline, --paged, new --out; both log flags together; timeout in (0,10m]")
	}
	paths := []*string{baseline, paged, out}
	for _, path := range paths {
		var err error
		*path, err = filepath.Abs(*path)
		if err != nil {
			return err
		}
	}
	for _, rom := range []string{*baseline, *paged} {
		info, err := os.Stat(rom)
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() || info.Size() < 65536 {
			return errors.New("ROM missing, nonregular or suspiciously short")
		}
	}
	if *baseline == *paged {
		return errors.New("baseline and paged ROM paths must differ")
	}
	if err := os.MkdirAll(filepath.Dir(*out), 0755); err != nil {
		return err
	}
	if err := os.Mkdir(*out, 0755); err != nil {
		return fmt.Errorf("create fresh output directory: %w", err)
	}
	r := pairReceipt{Schema: "tensor64-rsp-g3-paging-ab-v1", Evidence: "UNVERIFIED", Scope: "Incomplete paired capture; no performance claim."}
	defer func() {
		r.Passed = retErr == nil
		if retErr != nil {
			r.Error = retErr.Error()
		}
		if err := writeJSON(filepath.Join(*out, "receipt.json"), r); retErr == nil {
			retErr = err
		}
		if retErr == nil {
			fmt.Printf("PASS %s functional comparison samples=%d receipt=%s\n", r.Evidence, r.MatchedSamples, filepath.Join(*out, "receipt.json"))
		}
	}()
	opts := runOptions{*ares, *settings, *timeout}
	var a, b *trace
	r.Baseline, a, retErr = runVariant(*baseline, *baselineLog, filepath.Join(*out, "baseline"), "generic", opts)
	if retErr != nil {
		return
	}
	r.Paged, b, retErr = runVariant(*paged, *pagedLog, filepath.Join(*out, "paged"), "paged", opts)
	if retErr != nil {
		return
	}
	retErr = compare(a, b, &r)
	if retErr != nil {
		return
	}
	if r.Baseline.ExecutableSHA256 != r.Paged.ExecutableSHA256 ||
		r.Baseline.SettingsTemplateSHA256 != r.Paged.SettingsTemplateSHA256 {
		retErr = errors.New("baseline/paged emulator or settings template changed")
		return
	}
	r.Evidence = r.Baseline.Evidence
	r.Scope = r.Baseline.Scope + " Ratios are paged/generic; DPC ratios use only jointly valid samples. Pure-compute observations can include instruction stalls from concurrent data DMA."
	return
}
func main() {
	if err := runCLI(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "rsp-g3-paging:", err)
		os.Exit(1)
	}
}
