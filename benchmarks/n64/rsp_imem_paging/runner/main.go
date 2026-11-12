// Bounded functional runner and strict capture validator. No SC64 access.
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
	defaultROM  = "/Volumes/NVM/AI_Agent_Runtime/tmp/rsp-imem-paging-pro/rsp_imem_paging.z64"
	defaultAres = "/Applications/ares.app/Contents/MacOS/ares"
	maxLine     = 1024 * 1024
)

type trace struct {
	romHash                              string
	header                               bool
	provenance                           string
	started, done, clockSeen             bool
	expected, pages, samples             uint64
	rejects, timingInvalid, lastChecksum uint64
	clock                                map[string]uint64
	pageCounts, pageBytes                map[uint64]uint64
	err                                  error
}

func newTrace(hash string) *trace {
	return &trace{romHash: hash, pageCounts: map[uint64]uint64{}, pageBytes: map[uint64]uint64{}}
}

func (t *trace) fail(format string, args ...any) {
	if t.err == nil {
		t.err = fmt.Errorf(format, args...)
	}
}

func (t *trace) line(line string) {
	if t.err != nil {
		return
	}
	line = strings.TrimSpace(line)
	for _, marker := range []string{"RSP CRASH", "T64BENCH,CRASH", "T64PAGE,FAIL", "T64PAGE,ERROR"} {
		if strings.Contains(line, marker) {
			t.fail("guest failure: %s", line)
			return
		}
	}
	switch line {
	case "ARES; FUNCTIONAL-ONLY", "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED":
		if t.provenance != "" {
			t.fail("duplicate provenance header")
			return
		}
		t.provenance = line
		return
	}
	if strings.HasPrefix(line, "ROM_SHA256=") {
		if t.header || strings.TrimPrefix(line, "ROM_SHA256=") != t.romHash {
			t.fail("duplicate or mismatched ROM_SHA256 header")
			return
		}
		t.header = true
		return
	}
	pos := strings.Index(line, "T64PAGE,")
	if pos < 0 {
		return
	}
	fields := strings.Split(line[pos:], ",")
	if len(fields) < 3 {
		t.fail("malformed page record")
		return
	}
	if t.done {
		t.fail("page record after DONE")
		return
	}
	kv := make(map[string]string)
	for _, field := range fields[2:] {
		k, v, ok := strings.Cut(field, "=")
		if _, exists := kv[k]; !ok || k == "" || v == "" || exists {
			t.fail("malformed or duplicate field %q", field)
			return
		}
		kv[k] = v
	}
	number := func(key string) uint64 {
		s, exists := kv[key]
		if !exists {
			t.fail("missing %s in %s", key, fields[1])
			return 0
		}
		base := 10
		if strings.HasPrefix(s, "0x") {
			s, base = s[2:], 16
		}
		v, err := strconv.ParseUint(s, base, 64)
		if err != nil {
			t.fail("invalid unsigned %s in %s", key, fields[1])
		}
		return v
	}
	switch fields[1] {
	case "START":
		if t.started || t.samples != 0 {
			t.fail("duplicate/out-of-order START")
			return
		}
		version, dispatches, pages := number("version"), number("dispatches"), number("pages")
		if t.err != nil {
			return
		}
		if version != 1 || dispatches < 1000 || dispatches > 1000000 || pages != 3 {
			t.fail("unsupported START version/count/pages")
			return
		}
		t.started, t.expected, t.pages = true, dispatches, pages
	case "CLOCK":
		if !t.started || t.clockSeen || t.samples != 0 {
			t.fail("missing/duplicate/out-of-order CLOCK")
			return
		}
		t.clock = map[string]uint64{}
		for _, key := range []string{"dp_status", "dpc_delta", "count_delta", "nominal_count_hz", "nominal_rcp_hz"} {
			t.clock[key] = number(key)
		}
		if t.err != nil {
			return
		}
		if t.clock["dp_status"] > 0xffffffff || t.clock["dpc_delta"] > 0xffffff || t.clock["count_delta"] > 0xffffffff || t.clock["nominal_count_hz"] != 46875000 || t.clock["nominal_rcp_hz"] != 62500000 || kv["scope"] != "uncalibrated" {
			t.fail("invalid CLOCK record")
			return
		}
		t.clockSeen = true
	case "SAMPLE":
		if !t.started || !t.clockSeen || t.rejects != 0 {
			t.fail("SAMPLE before CLOCK or after rejection checks")
			return
		}
		index, page, size := number("index"), number("page"), number("bytes")
		load, wall := number("load_dpc"), number("wall_count")
		bad, guards, signature := number("errors"), number("guard_errors"), number("signature")
		issue, entry, valid, checksum := number("issue_dpc"), number("entry_dpc"), number("timing_valid"), number("checksum")
		if t.err != nil {
			return
		}
		if index != t.samples || t.samples >= t.expected {
			t.fail("missing/duplicate/out-of-order sample index %d; want %d", index, t.samples)
			return
		}
		if page < 1 || page > t.pages || size == 0 || size > 4096 || size%8 != 0 {
			t.fail("invalid page ID or padded length at sample %d", index)
			return
		}
		if load > 0xffffff || wall > 0xffffffff || signature != page || issue > 0xffffff || entry > 0xffffff || valid > 1 || checksum > 0xffffffff || bad != 0 || guards != 0 {
			t.fail("counter, oracle or guard failure at sample %d", index)
			return
		}
		if (entry-issue)&0xffffff != load {
			t.fail("DPC delta mismatch at sample %d", index)
			return
		}
		expectValid := uint64(0)
		if t.clock["dpc_delta"] != 0 && load != 0 && wall < (1<<24)*3/4 {
			expectValid = 1
		}
		if valid != expectValid {
			t.fail("timing-validity mismatch at sample %d", index)
			return
		}
		if valid == 0 {
			t.timingInvalid++
		}
		t.lastChecksum = checksum
		if previous, ok := t.pageBytes[page]; ok && previous != size {
			t.fail("page %d changed immutable padded size", page)
			return
		}
		t.pageBytes[page] = size
		t.pageCounts[page]++
		t.samples++
	case "REJECT":
		which, status, bad := number("case"), number("status"), number("errors")
		if t.err != nil {
			return
		}
		expectStatus := uint64(3)
		if which == 0 {
			expectStatus = 2
		}
		if !t.clockSeen || t.samples != t.expected || which != t.rejects || which >= 6 || status != expectStatus || bad != 0 {
			t.fail("invalid/incomplete/out-of-order rejection check")
			return
		}
		t.rejects++
	case "DONE":
		if !t.started {
			t.fail("DONE before START")
			return
		}
		ok, dispatches, bad, guards := number("ok"), number("dispatches"), number("mismatches"), number("guard_errors")
		rejectCases, rejectErrors, invalid, checksum := number("reject_cases"), number("reject_errors"), number("timing_invalid"), number("checksum")
		for page := uint64(1); page <= t.pages; page++ {
			if number(fmt.Sprintf("page%d", page)) != t.pageCounts[page] {
				t.fail("DONE per-page count mismatch")
			}
		}
		if t.err != nil {
			return
		}
		if ok != 1 || bad != 0 || guards != 0 || dispatches != t.expected || t.samples != t.expected || uint64(len(t.pageCounts)) != t.pages || !t.clockSeen || t.rejects != 6 || rejectCases != 6 || rejectErrors != 0 || invalid != t.timingInvalid || checksum != t.lastChecksum {
			t.fail("unclean or incomplete DONE")
			return
		}
		t.done = true
	default:
		t.fail("unknown page record %q", fields[1])
	}
}

func (t *trace) finish() error {
	if t.err != nil {
		return t.err
	}
	if !t.header || t.provenance == "" {
		return errors.New("missing ROM/provenance header")
	}
	if !t.started || !t.done {
		return errors.New("premature exit or incomplete log: missing START/DONE")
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
	if strings.Contains(string(w.pending), "T64PAGE,") {
		return errors.New("unterminated page record")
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

type receipt struct {
	Schema                 string            `json:"schema"`
	Evidence               string            `json:"evidence"`
	Scope                  string            `json:"scope"`
	Passed                 bool              `json:"passed"`
	Error                  string            `json:"error,omitempty"`
	ROMPath                string            `json:"rom_path"`
	SourceROMPath          string            `json:"source_rom_path"`
	ExecutedROMPath        string            `json:"executed_rom_path,omitempty"`
	ROMSHA256              string            `json:"rom_sha256"`
	LogPath                string            `json:"raw_log_path"`
	LogSHA256              string            `json:"raw_log_sha256"`
	Executable             string            `json:"executable,omitempty"`
	ExecutableSHA256       string            `json:"executable_sha256,omitempty"`
	SettingsTemplate       string            `json:"settings_template,omitempty"`
	SettingsTemplateSHA256 string            `json:"settings_template_sha256,omitempty"`
	Version                string            `json:"executable_version,omitempty"`
	Command                []string          `json:"command,omitempty"`
	Timeout                string            `json:"timeout,omitempty"`
	Samples                uint64            `json:"samples"`
	Expected               uint64            `json:"expected_dispatches"`
	Pages                  map[uint64]uint64 `json:"samples_per_page"`
	PageBytes              map[uint64]uint64 `json:"padded_bytes_per_page"`
	Clock                  map[string]uint64 `json:"uncalibrated_clock_observation"`
	RejectCases            uint64            `json:"rejection_cases"`
	TimingInvalid          uint64            `json:"timing_invalid"`
	FinalChecksum          uint64            `json:"final_checksum"`
}

func runCLI(args []string) error {
	fs := flag.NewFlagSet("rsp-imem-paging-runner", flag.ContinueOnError)
	rom := fs.String("rom", defaultROM, "exact ROM whose hash must match the capture")
	out := fs.String("out", "", "new output directory; existing paths are refused")
	ares := fs.String("ares", defaultAres, "Ares executable (live mode)")
	settingsTemplate := fs.String("settings-template", "", "existing BML copied privately; default is this user's macOS Ares settings")
	logInput := fs.String("log", "", "validate an existing raw log; never launches an emulator or console")
	timeout := fs.Duration("timeout", 60*time.Second, "live process deadline, e.g. 60s")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *out == "" || fs.NArg() != 0 || *timeout <= 0 || *timeout > 10*time.Minute {
		return errors.New("--out is required; timeout must be in (0,10m]")
	}
	romPath, err := filepath.Abs(*rom)
	if err != nil {
		return err
	}
	info, err := os.Stat(romPath)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() < 65536 {
		return errors.New("ROM is missing, nonregular or suspiciously short")
	}
	romHash, err := hashFile(romPath)
	if err != nil {
		return err
	}
	outPath, err := filepath.Abs(*out)
	if err != nil {
		return err
	}
	if err = os.MkdirAll(filepath.Dir(outPath), 0755); err != nil {
		return err
	}
	if err = os.Mkdir(outPath, 0755); err != nil {
		return fmt.Errorf("create new output directory: %w", err)
	}
	rawPath := filepath.Join(outPath, "raw.log")
	raw, err := os.OpenFile(rawPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	t := newTrace(romHash)
	r := receipt{Schema: "tensor64-rsp-imem-paging-run-v1", ROMPath: romPath, SourceROMPath: romPath, ROMSHA256: romHash, LogPath: rawPath, Timeout: timeout.String()}
	var validationErr error
	if *logInput != "" {
		var input *os.File
		input, validationErr = os.Open(*logInput)
		if validationErr == nil {
			w := &captureWriter{raw: raw, trace: t}
			_, validationErr = io.Copy(w, input)
			closeErr := input.Close()
			if validationErr == nil {
				validationErr = closeErr
			}
			if validationErr == nil {
				validationErr = w.finish()
			}
		}
	} else {
		pinnedROM := filepath.Join(outPath, "executed-"+filepath.Base(romPath))
		validationErr = pinROM(romPath, pinnedROM, romHash)
		if validationErr == nil {
			r.ROMPath = pinnedROM
			var executable string
			executable, validationErr = exec.LookPath(*ares)
			if validationErr == nil {
				r.Executable, validationErr = filepath.Abs(executable)
			}
		}
		if validationErr == nil {
			r.ExecutableSHA256, validationErr = hashFile(r.Executable)
		}
		if validationErr == nil {
			versionCtx, stop := context.WithTimeout(context.Background(), 5*time.Second)
			version, versionErr := exec.CommandContext(versionCtx, r.Executable, "--version").CombinedOutput()
			stop()
			if versionErr != nil {
				validationErr = fmt.Errorf("Ares version query: %w", versionErr)
			} else {
				r.Version = strings.TrimSpace(string(version))
			}
		}
		settings := filepath.Join(outPath, "ares-settings.bml")
		if validationErr == nil {
			// This installed Ares rejects --setting against an empty BML,
			// including Audio/Driver. Seed the established settings tree;
			// only the private copy can be changed by Ares.
			source := *settingsTemplate
			if source == "" {
				var home string
				home, validationErr = os.UserHomeDir()
				source = filepath.Join(home, "Library", "Application Support", "ares", "settings.bml")
			}
			if validationErr == nil {
				r.SettingsTemplate, validationErr = filepath.Abs(source)
			}
			if validationErr == nil {
				var seed []byte
				seed, validationErr = os.ReadFile(r.SettingsTemplate)
				if validationErr == nil && len(seed) == 0 {
					validationErr = errors.New("Ares settings template is empty")
				}
				if validationErr == nil {
					sum := sha256.Sum256(seed)
					r.SettingsTemplateSHA256 = hex.EncodeToString(sum[:])
					validationErr = os.WriteFile(settings, seed, 0600)
				}
			}
		}
		if validationErr == nil {
			t.line("ARES; FUNCTIONAL-ONLY")
			t.line("ROM_SHA256=" + romHash)
			_, validationErr = fmt.Fprintf(raw, "ARES; FUNCTIONAL-ONLY\nROM_SHA256=%s\n", romHash)
		}
		if validationErr == nil {
			r.ExecutedROMPath = pinnedROM
			r.Command = []string{r.Executable, "--system", "Nintendo 64", "--no-file-prompt", "--settings-file", settings,
				"--setting", "Audio/Driver=None", "--setting", "Video/Driver=Metal",
				"--setting", "Video/Blocking=false", "--setting", "Input/Defocus=Block",
				"--setting", "Nintendo64/ExpansionPak=true", pinnedROM}
			ctx, stop := context.WithTimeout(context.Background(), *timeout)
			validationErr = capture(ctx, r.Command, raw, t)
			stop()
			if validationErr == nil {
				var executedHash string
				executedHash, validationErr = hashFile(pinnedROM)
				if validationErr == nil && executedHash != romHash {
					validationErr = errors.New("pinned ROM changed during execution")
				}
			}
		}
	}
	if closeErr := raw.Close(); validationErr == nil {
		validationErr = closeErr
	}
	r.LogSHA256, err = hashFile(rawPath)
	if validationErr == nil {
		validationErr = err
	}
	switch t.provenance {
	case "ARES; FUNCTIONAL-ONLY":
		r.Evidence = "ARES"
		r.Scope = "Functional-only emulator capture. Timing counters are not physical measurements; guest errors report the ROM's numerical oracle."
	case "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED":
		r.Evidence = "MEASURED-PHYS; UNREVIEWED"
		r.Scope = "Caller-supplied physical-capture provenance; log structure, guest checks and ROM hash validated. This CLI did not verify hardware identity or park receipt."
	default:
		r.Evidence, r.Scope = "UNVERIFIED", "Incomplete capture; no performance claim."
	}
	r.Samples, r.Expected, r.Pages, r.PageBytes = t.samples, t.expected, t.pageCounts, t.pageBytes
	r.Clock, r.RejectCases, r.TimingInvalid, r.FinalChecksum = t.clock, t.rejects, t.timingInvalid, t.lastChecksum
	r.Passed = validationErr == nil
	if validationErr != nil {
		r.Error = validationErr.Error()
	}
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	if err = os.WriteFile(filepath.Join(outPath, "receipt.json"), append(data, '\n'), 0644); err != nil {
		return err
	}
	if validationErr != nil {
		return fmt.Errorf("%w; receipt=%s", validationErr, filepath.Join(outPath, "receipt.json"))
	}
	fmt.Printf("PASS %s samples=%d pages=%d receipt=%s\n", r.Evidence, r.Samples, len(r.Pages), filepath.Join(outPath, "receipt.json"))
	return nil
}

func main() {
	if err := runCLI(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
