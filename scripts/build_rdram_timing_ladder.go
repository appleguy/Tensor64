// build_rdram_timing_ladder builds one create-only private RDRAM timing-ladder ROM.
package main

import (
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
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	privateRoot = "/Volumes/Vault/Agentic/Tensor64/working/rdram_timing_sprint"
	heapLimit   = uint64(0x00080000)
	stackLimit  = uint64(0x00200000)
)

var sourcePaths = []string{
	"benchmarks/n64/rdram_ras_probe/Makefile",
	"benchmarks/n64/rdram_ras_probe/main.c",
	"benchmarks/n64/rdram_ras_probe/timing_ladder.c",
	"benchmarks/n64/rdram_ras_probe/record_format.h",
	"benchmarks/n64/rdram_ras_probe/t64_stack_entry.S",
	"benchmarks/n64/gen_pi_payload.py",
	"benchmarks/n64/crash_recovery.c",
	"benchmarks/n64/crash_recovery.h",
	"benchmarks/n64/hardware_telemetry.h",
	"benchmarks/n64/sc64aux.c",
	"benchmarks/n64/sc64aux.h",
	"scripts/build_rdram_timing_ladder.go",
	"scripts/build_rdram_timing_ladder_test.go",
	"scripts/run_rdram_probe_physical.py",
	"scripts/verify_rdram_timing_ladder.py",
	"scripts/test_rdram_timing_ladder.py",
	"scripts/sc64_live.py",
	"scripts/sc64_lock.py",
	"scripts/sc64_aux_control.py",
	"benchmarks/n64/rdram_ras_probe/test_record_format.c",
	"benchmarks/n64/rdram_ras_probe/test_ras_write_runner.py",
	"benchmarks/n64/rdram_ras_probe/verify_capture.py",
	"benchmarks/n64/rdram_ras_probe/test_verify_capture.py",
	"docs/research_notes/2026-10-29_rdram_pak_slow_control_spec_v1.md",
	"docs/research_notes/2026-10-29_ri_refresh_clean_52_to_51_spec_v1.md",
	"docs/research_notes/2026-12-11_rdram_chip2_confirmation_spec_v1.md",
}

type configuration struct {
	Profile                string   `json:"profile"`
	BootRAS                []int    `json:"boot_ras_fields,omitempty"`
	CandidateRAS           []int    `json:"candidate_ras_fields,omitempty"`
	RASField               string   `json:"ras_field,omitempty"`
	RASValue               int      `json:"ras_value,omitempty"`
	WriteSelector          int      `json:"write_selector,omitempty"`
	CoupledReadback        []int    `json:"coupled_readback_selectors,omitempty"`
	FinalSelectors         []int    `json:"final_selectors,omitempty"`
	PositiveControlWords   int      `json:"positive_control_words,omitempty"`
	CandidateDwellMS       []int    `json:"candidate_dwell_ms"`
	RefreshField           string   `json:"refresh_field,omitempty"`
	RefreshFieldBuildValue int      `json:"refresh_field_build_value,omitempty"`
	RefreshBootClean       int      `json:"refresh_boot_clean,omitempty"`
	RefreshBootDirty       int      `json:"refresh_boot_dirty,omitempty"`
	RefreshMask            string   `json:"refresh_dynamic_mask,omitempty"`
	RefreshGlobal          bool     `json:"refresh_global,omitempty"`
	RefreshChips           []int    `json:"refresh_integrity_chips,omitempty"`
	RefreshDwellMS         []int    `json:"refresh_dwell_ms,omitempty"`
	RefreshRepetitions     int      `json:"refresh_timing_repetitions,omitempty"`
	RefreshMetrics         []string `json:"refresh_metrics,omitempty"`
	CountHz                int      `json:"count_hz"`
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "build_rdram_timing_ladder:", err)
		os.Exit(1)
	}
}

func run() error {
	_, scriptFile, _, ok := runtime.Caller(0)
	if !ok {
		return errors.New("cannot locate build script")
	}
	repo := filepath.Dir(filepath.Dir(scriptFile))
	profile := flag.String("profile", "", "pak-slow-control or ri-refresh")
	rung := flag.String("refresh-rung", "clean:51", "RI_REFRESH build-time field:value; change this single parameter for the next rung")
	outputFlag := flag.String("output", "", "create-only private build output directory")
	captureFlag := flag.String("capture-output", "", "private physical capture destination")
	n64InstDefault := os.Getenv("N64_INST")
	if n64InstDefault == "" {
		n64InstDefault = "/Users/tech/.local/share/n64-toolchain"
	}
	n64InstFlag := flag.String("n64-inst", n64InstDefault, "native libdragon toolchain prefix")
	flag.Parse()

	if *profile != "pak-slow-control" && *profile != "ri-refresh" && *profile != "chip2-tight" {
		return fmt.Errorf("unsupported profile %q", *profile)
	}
	field, value, err := parseRung(*profile, *rung)
	if err != nil {
		return err
	}
	profileKey := strings.ReplaceAll(*profile, "-", "_")
	defaultOutput := filepath.Join(privateRoot, profileKey+"_v1")
	outputValue := *outputFlag
	if outputValue == "" {
		outputValue = defaultOutput
	}
	output, err := privatePath(outputValue)
	if err != nil {
		return err
	}
	if _, err := os.Stat(output); err == nil {
		return fmt.Errorf("build output is create-only and already exists: %s", output)
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("inspect build output %s: %w", output, err)
	}
	if err := os.Mkdir(output, 0o755); err != nil {
		return fmt.Errorf("create build output %s: %w", output, err)
	}
	capture := *captureFlag
	if capture == "" {
		capture = filepath.Join(privateRoot, "captures", profileKey+"_v1")
	}
	capture, err = privatePath(capture)
	if err != nil {
		return err
	}
	if _, err := os.Stat(capture); err == nil {
		return fmt.Errorf("capture destination is create-only and already exists: %s", capture)
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("inspect capture destination %s: %w", capture, err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	if out, err := command(ctx, repo, filepath.Join(repo, "scripts", "check_upstream_main_only.sh")); err != nil {
		return fmt.Errorf("main-only repository check: %w: %s", err, strings.TrimSpace(out))
	}
	branch, err := command(ctx, repo, "git", "branch", "--show-current")
	if err != nil {
		return err
	}
	if strings.TrimSpace(branch) != "main" {
		return fmt.Errorf("expected canonical main, found %q", strings.TrimSpace(branch))
	}
	commit, err := command(ctx, repo, "git", "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	commit = strings.TrimSpace(commit)
	if len(commit) != 40 {
		return fmt.Errorf("unexpected source commit %q", commit)
	}
	sourceHash, err := committedSources(ctx, repo)
	if err != nil {
		return err
	}

	kind, pak := 2, 0
	buildKey := "ri-refresh-" + field + "-" + strconv.Itoa(value)
	refreshCfg := configuration{
		Profile: "ri_refresh", RefreshField: field, RefreshFieldBuildValue: value,
		RefreshBootClean: 52, RefreshBootDirty: 54, RefreshMask: "0x00010000", RefreshGlobal: true,
		RefreshChips: []int{0, 2, 4, 6}, RefreshDwellMS: []int{1000, 10000, 60000}, RefreshRepetitions: 7,
		RefreshMetrics:   []string{"pi64k", "sp64k", "pi_sp_concurrent", "row_hit", "row_miss", "sequential_fill", "pi_tail8k"},
		CandidateDwellMS: []int{1000, 10000, 60000}, CountHz: 46875000,
	}
	cfg := refreshCfg
	if *profile == "pak-slow-control" {
		kind, pak = 1, 1
		buildKey = "pak-sense-7-to-8"
		cfg = configuration{
			Profile: "pak_slow_control", BootRAS: []int{1, 7, 10, 4}, CandidateRAS: []int{1, 8, 10, 4},
			RASField: "sense", RASValue: 8, WriteSelector: 4, CoupledReadback: []int{4, 6},
			FinalSelectors: []int{0, 2, 4, 6}, PositiveControlWords: 131072,
			CandidateDwellMS: []int{}, CountHz: 46875000,
		}
	} else if *profile == "chip2-tight" {
		kind, pak = 3, 0
		buildKey = "chip2-combo-1-1-1-1"
		cfg = configuration{
			Profile: "chip2_tight", BootRAS: []int{1, 7, 10, 4}, CandidateRAS: []int{1, 1, 1, 1},
			RASField: "combo", RASValue: 1, WriteSelector: 2, CoupledReadback: []int{2},
			FinalSelectors:   []int{0, 2, 4, 6},
			CandidateDwellMS: []int{}, CountHz: 46875000,
		}
	}
	buildID := "rdram-ladder-" + buildKey + "-" + commit[:10]
	buildDir := filepath.Join(output, "build")
	makeLog := filepath.Join(output, "build.log")
	makeArgs := []string{
		"-f", filepath.Join(repo, "benchmarks/n64/rdram_ras_probe/Makefile"),
		"N64_INST=" + *n64InstFlag, "BUILD_DIR=" + buildDir,
		"T64_RAS_PAK=" + strconv.Itoa(pak), "T64_RAS_READ_ONLY=1", "T64_RAS_SINGLE_CANDIDATE=0",
		"T64_LADDER_KIND=" + strconv.Itoa(kind), "T64_RI_REFRESH_FIELD=" + mapField(field),
		"T64_RI_REFRESH_VALUE=" + strconv.Itoa(value), "T64_RAS_BUILD_ID=" + buildID,
	}
	buildOutput, buildErr := commandOutput(ctx, output, "make", makeArgs...)
	buildEvidence := "Evidence: HOST build; cleanliness: UNCLEAN. Residuals: no physical execution; no new PHYS integrity or timing observation; no EMU or SIM execution; no throughput claim; no independent reviewer.\n\n"
	if err := os.WriteFile(makeLog, []byte(buildEvidence+buildOutput), 0o644); err != nil {
		return fmt.Errorf("save build log: %w", err)
	}
	if buildErr != nil {
		return fmt.Errorf("native ROM build failed; retained %s: %w", makeLog, buildErr)
	}

	rom := filepath.Join(output, "t64_rdram_ras.z64")
	elf := filepath.Join(buildDir, "t64_rdram_ras.elf")
	linkMap := filepath.Join(buildDir, "t64_rdram_ras.map")
	for _, artifact := range []string{rom, elf, linkMap} {
		info, err := os.Stat(artifact)
		if err != nil || !info.Mode().IsRegular() {
			return fmt.Errorf("required build artifact missing: %s", artifact)
		}
	}
	romHash, romSize, err := fileHash(rom)
	if err != nil {
		return err
	}
	mapHash, mapSize, err := fileHash(linkMap)
	if err != nil {
		return err
	}
	elfHash, elfSize, err := fileHash(elf)
	if err != nil {
		return err
	}
	romBytes, err := os.ReadFile(rom)
	if err != nil {
		return err
	}
	if !strings.Contains(string(romBytes), "t64_rdram_timing_ladder_probe_v1") || !strings.Contains(string(romBytes), buildID) {
		return errors.New("ROM is missing the timing-ladder identity marker or build ID")
	}

	nm := filepath.Join(*n64InstFlag, "bin", "mips64-elf-nm")
	if _, err := os.Stat(nm); err != nil {
		nm, err = exec.LookPath("mips64-elf-nm")
		if err != nil {
			return fmt.Errorf("locate mips64-elf-nm: %w", err)
		}
	}
	nmOutput, err := command(ctx, output, nm, "-n", "-S", elf)
	if err != nil {
		return fmt.Errorf("read linked symbols: %w", err)
	}
	if err := os.WriteFile(filepath.Join(buildDir, "nm_symbols.txt"), []byte(nmOutput), 0o644); err != nil {
		return fmt.Errorf("save linked symbols: %w", err)
	}
	symbols, err := parseSymbols(nmOutput)
	if err != nil {
		return err
	}
	if err := verifyIsolation(symbols); err != nil {
		return err
	}
	symbolsPath := filepath.Join(buildDir, "link_symbols.json")
	symbolData, err := json.MarshalIndent(map[string]any{
		"schema": "t64_rdram_link_symbols_v1", "passed": true, "symbols": symbols,
	}, "", "  ")
	if err != nil {
		return err
	}
	symbolData = append(symbolData, '\n')
	if err := os.WriteFile(symbolsPath, symbolData, 0o644); err != nil {
		return fmt.Errorf("save linked symbol manifest: %w", err)
	}
	symbolsHash, symbolsSize, err := fileHash(symbolsPath)
	if err != nil {
		return err
	}
	runnerHash, _, err := fileHash(filepath.Join(repo, "scripts", "run_rdram_probe_physical.py"))
	if err != nil {
		return err
	}
	buildScriptHash, _, err := fileHash(filepath.Join(repo, "scripts", "build_rdram_timing_ladder.go"))
	if err != nil {
		return err
	}
	verifierHash, _, err := fileHash(filepath.Join(repo, "scripts", "verify_rdram_timing_ladder.py"))
	if err != nil {
		return err
	}
	specPath := "docs/research_notes/2026-10-29_ri_refresh_clean_52_to_51_spec_v1.md"
	if *profile == "pak-slow-control" {
		specPath = "docs/research_notes/2026-10-29_rdram_pak_slow_control_spec_v1.md"
	} else if *profile == "chip2-tight" {
		specPath = "docs/research_notes/2026-12-11_rdram_chip2_confirmation_spec_v1.md"
	}
	specHash, _, err := fileHash(filepath.Join(repo, filepath.FromSlash(specPath)))
	if err != nil {
		return err
	}
	makeHash, _, err := fileHash(makeLog)
	if err != nil {
		return err
	}
	currentCommit, err := command(ctx, repo, "git", "rev-parse", "HEAD")
	if err != nil {
		return err
	}
	currentSourceHash, err := committedSources(ctx, repo)
	if err != nil {
		return err
	}
	if strings.TrimSpace(currentCommit) != commit || currentSourceHash != sourceHash {
		return errors.New("tracked build sources changed during the ROM build")
	}

	donePrefix := "T64LADDER,DONE"
	purpose := "RDRAM Pak sense 7-to-8 slow-control positive control"
	if *profile == "ri-refresh" {
		purpose = "RDRAM global RI_REFRESH " + field + " delay " + strconv.Itoa(value) + " one-step probe"
	} else if *profile == "chip2-tight" {
		purpose = "RDRAM chip-2 accepted-frontier 1/1/1/1 matched confirmation"
	}
	runCommand := fmt.Sprintf(
		"# HOST build artifact; UNCLEAN. Residuals: no physical execution, no integrity/timing observation, no throughput claim, no independent review.\npython3 scripts/run_rdram_probe_physical.py --rom %s --expect-sha %s --done-prefix %s --output %s --build-receipt %s --purpose %q --session-limit 600 --wait-lock 300\n",
		rom, romHash, donePrefix, capture, filepath.Join(output, "build_receipt.json"), purpose,
	)
	runCommandPath := filepath.Join(output, "run_command.txt")
	if err := os.WriteFile(runCommandPath, []byte(runCommand), 0o644); err != nil {
		return fmt.Errorf("save exact runner command: %w", err)
	}
	runCommandHash, _, err := fileHash(runCommandPath)
	if err != nil {
		return err
	}
	result := map[string]any{
		"schema": "t64_rdram_timing_ladder_build_receipt_v1", "build_id": buildID,
		"evidence_class": "HOST", "cleanliness": "UNCLEAN",
		"residuals": []string{
			"no physical execution", "no new PHYS integrity or timing observation", "no EMU or SIM execution",
			"no throughput claim", "no independent reviewer",
		},
		"source_commit_full": commit, "source_paths": sourcePaths, "source_sha256": sourceHash,
		"dirty_sources": false, "configuration": cfg,
		"specification_path": specPath, "specification_sha256": specHash,
		"rom": rom, "rom_bytes": romSize, "rom_sha256": romHash,
		"elf_path": elf, "elf_bytes": elfSize, "elf_sha256": elfHash,
		"map_path": linkMap, "map_bytes": mapSize, "map_sha256": mapHash,
		"symbols_path": symbolsPath, "symbols_bytes": symbolsSize, "symbols_sha256": symbolsHash,
		"physical_runner_path": "scripts/run_rdram_probe_physical.py", "physical_runner_sha256": runnerHash,
		"build_script_path": "scripts/build_rdram_timing_ladder.go", "build_script_sha256": buildScriptHash,
		"verifier_path": "scripts/verify_rdram_timing_ladder.py", "verifier_sha256": verifierHash,
		"toolchain": *n64InstFlag, "make_log": makeLog, "make_log_sha256": makeHash,
		"run_command_path": runCommandPath, "run_command_sha256": runCommandHash,
		"capture_output": capture, "done_prefix": donePrefix,
		"console_command": strings.TrimSpace(runCommand), "physical_run_performed": false,
	}
	receiptData, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return err
	}
	receiptData = append(receiptData, '\n')
	receiptPath := filepath.Join(output, "build_receipt.json")
	if err := writeCreateOnly(receiptPath, receiptData, 0o644); err != nil {
		return err
	}
	fmt.Printf("ROM: %s\nSHA-256: %s\nReceipt: %s\nConsole command: %s",
		rom, romHash, receiptPath, runCommand)
	return nil
}

func parseRung(profile, rung string) (string, int, error) {
	if profile == "pak-slow-control" {
		if rung != "clean:51" {
			return "", 0, errors.New("Pak slow-control does not accept an RI_REFRESH rung")
		}
		return "", 0, nil
	}
	if profile == "chip2-tight" {
		if rung != "clean:51" {
			return "", 0, errors.New("chip-2 confirmation does not accept an RI_REFRESH rung")
		}
		return "", 0, nil
	}
	parts := strings.Split(rung, ":")
	if len(parts) != 2 || (parts[0] != "clean" && parts[0] != "dirty") {
		return "", 0, fmt.Errorf("invalid RI_REFRESH rung %q; use clean:51 or dirty:53 style", rung)
	}
	value, err := strconv.Atoi(parts[1])
	if err != nil {
		return "", 0, fmt.Errorf("invalid RI_REFRESH value in rung %q", rung)
	}
	if (parts[0] == "clean" && (value < 48 || value > 51)) ||
		(parts[0] == "dirty" && (value < 50 || value > 53)) {
		return "", 0, fmt.Errorf("RI_REFRESH rung %q is outside the sprint's four-count envelope", rung)
	}
	return parts[0], value, nil
}

func mapField(field string) string {
	if field == "dirty" {
		return "1"
	}
	return "0"
}

// refreshCandidateWord models the one-byte build parameter against a captured
// raw register value; every other bit, including dynamic bit 16, is retained.
func refreshCandidateWord(raw uint32, field string, value int) (uint32, error) {
	parsedField, parsedValue, err := parseRung("ri-refresh", fmt.Sprintf("%s:%d", field, value))
	if err != nil {
		return 0, err
	}
	shift := uint(0)
	mask := uint32(0x000000FF)
	if parsedField == "dirty" {
		shift = 8
		mask = 0x0000FF00
	}
	return (raw &^ mask) | (uint32(parsedValue) << shift), nil
}

func privatePath(path string) (string, error) {
	root, err := filepath.Abs(privateRoot)
	if err != nil {
		return "", err
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	abs = filepath.Clean(abs)
	rel, err := filepath.Rel(root, abs)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("artifact path must be below %s: %s", root, abs)
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", fmt.Errorf("create private artifact parent: %w", err)
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(abs))
	if err != nil {
		return "", fmt.Errorf("resolve artifact parent: %w", err)
	}
	rel, err = filepath.Rel(root, parent)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("artifact parent escapes %s: %s", root, parent)
	}
	return filepath.Join(parent, filepath.Base(abs)), nil
}

func command(ctx context.Context, dir, name string, args ...string) (string, error) {
	out, err := commandOutput(ctx, dir, name, args...)
	if err != nil {
		return out, fmt.Errorf("%s failed: %w", name, err)
	}
	return out, nil
}

func commandOutput(ctx context.Context, dir, name string, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func committedSources(ctx context.Context, repo string) (string, error) {
	paths := append([]string(nil), sourcePaths...)
	sort.Strings(paths)
	hash := sha256.New()
	for _, rel := range paths {
		if _, err := command(ctx, repo, "git", "ls-files", "--error-unmatch", "--", rel); err != nil {
			return "", fmt.Errorf("source is not committed (%s): %w", rel, err)
		}
		status, err := command(ctx, repo, "git", "status", "--porcelain", "--untracked-files=all", "--", rel)
		if err != nil {
			return "", err
		}
		if strings.TrimSpace(status) != "" {
			return "", fmt.Errorf("build source has uncommitted changes: %s", rel)
		}
		data, err := os.ReadFile(filepath.Join(repo, filepath.FromSlash(rel)))
		if err != nil {
			return "", fmt.Errorf("read build source %s: %w", rel, err)
		}
		_, _ = io.WriteString(hash, rel)
		_, _ = hash.Write([]byte{0})
		_, _ = hash.Write(data)
		_, _ = hash.Write([]byte{0})
	}
	return hex.EncodeToString(hash.Sum(nil)), nil
}

func fileHash(path string) (string, int64, error) {
	file, err := os.Open(path)
	if err != nil {
		return "", 0, fmt.Errorf("open %s: %w", path, err)
	}
	defer file.Close()
	hash := sha256.New()
	size, err := io.Copy(hash, file)
	if err != nil {
		return "", 0, fmt.Errorf("hash %s: %w", path, err)
	}
	return hex.EncodeToString(hash.Sum(nil)), size, nil
}

func parseSymbols(output string) (map[string]map[string]any, error) {
	symbols := make(map[string]map[string]any)
	for _, line := range strings.Split(output, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 3 {
			continue
		}
		address, err := strconv.ParseUint(fields[0], 16, 64)
		if err != nil {
			continue
		}
		size, nameAt := uint64(0), 2
		if len(fields) >= 4 {
			if parsed, err := strconv.ParseUint(fields[1], 16, 64); err == nil {
				size, nameAt = parsed, 3
			}
		}
		name := strings.Join(fields[nameAt:], " ")
		symbols[name] = map[string]any{"address": fmt.Sprintf("%08x", address), "size": size}
	}
	required := []string{
		"t64_stack_entry", "main", "t64_crash_recovery_install", "t64_exception_handler",
		"t64_crash_recovery_set_pre_crash_hook", "__text_start", "__text_end", "__data_end", "__bss_end", "__stack",
		"g_ovh_buf", "g_win", "g_island_canary",
	}
	for _, name := range required {
		if _, ok := symbols[name]; !ok {
			return nil, fmt.Errorf("link map is missing required symbol %s", name)
		}
	}
	return symbols, nil
}

func verifyIsolation(symbols map[string]map[string]any) error {
	address := func(name string) (uint64, error) {
		row := symbols[name]
		text, ok := row["address"].(string)
		if !ok {
			return 0, fmt.Errorf("invalid address for %s", name)
		}
		value, err := strconv.ParseUint(text, 16, 64)
		return value & 0x1FFFFFFF, err
	}
	for _, name := range []string{
		"t64_stack_entry", "main", "t64_crash_recovery_install", "t64_exception_handler",
		"t64_crash_recovery_set_pre_crash_hook", "__text_start", "__text_end", "__data_end", "__bss_end",
	} {
		value, err := address(name)
		if err != nil || value >= heapLimit {
			return fmt.Errorf("linked symbol %s is outside chip-0 low memory", name)
		}
	}
	stack, err := address("__stack")
	if err != nil || stack < heapLimit || stack >= stackLimit {
		return fmt.Errorf("linked stack is outside chip 0: %08x", stack)
	}
	for name, expectedSize := range map[string]uint64{"g_ovh_buf": 4096, "g_win": 256, "g_island_canary": 256} {
		start, err := address(name)
		size, ok := symbols[name]["size"].(uint64)
		if err != nil || !ok || size != expectedSize || start+expectedSize > heapLimit {
			return fmt.Errorf("linked buffer %s is outside chip-0 heap island", name)
		}
	}
	return nil
}

func writeCreateOnly(path string, data []byte, mode os.FileMode) error {
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, mode)
	if err != nil {
		return fmt.Errorf("create-only write %s: %w", path, err)
	}
	if _, err := file.Write(data); err != nil {
		_ = file.Close()
		return fmt.Errorf("write %s: %w", path, err)
	}
	if err := file.Sync(); err != nil {
		_ = file.Close()
		return fmt.Errorf("sync %s: %w", path, err)
	}
	if err := file.Close(); err != nil {
		return fmt.Errorf("close %s: %w", path, err)
	}
	return nil
}
