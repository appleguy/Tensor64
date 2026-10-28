// build_rdram_ras_timing_write builds a create-only private ROM and receipt for
// the final planned Pak explicit-restore timing-write rung.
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
	privateRoot = "/Volumes/NVM/Tensor64-Private"
	heapLimit   = uint64(0x00080000)
	stackLimit  = uint64(0x00200000)
)

var sourcePaths = []string{
	"benchmarks/n64/rdram_ras_probe/Makefile",
	"benchmarks/n64/rdram_ras_probe/main.c",
	"benchmarks/n64/rdram_ras_probe/record_format.h",
	"benchmarks/n64/rdram_ras_probe/t64_stack_entry.S",
	"benchmarks/n64/gen_pi_payload.py",
	"benchmarks/n64/crash_recovery.c",
	"benchmarks/n64/crash_recovery.h",
	"benchmarks/n64/sc64aux.c",
	"benchmarks/n64/sc64aux.h",
	"scripts/build_rdram_ras_timing_write.go",
	"scripts/run_rdram_probe_physical.py",
	"scripts/sc64_live.py",
	"scripts/sc64_lock.py",
	"scripts/sc64_aux_control.py",
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "build_rdram_ras_timing_write:", err)
		os.Exit(1)
	}
}

func run() error {
	_, scriptFile, _, ok := runtime.Caller(0)
	if !ok {
		return errors.New("cannot locate build script")
	}
	repo := filepath.Dir(filepath.Dir(scriptFile))
	outputFlag := flag.String("output",
		filepath.Join(privateRoot, "working", "rdram_timing_sprint", "pak_explicit_restore_4_to_2_candidate_dwell_meta_v1"),
		"create-only private build output directory")
	n64InstDefault := os.Getenv("N64_INST")
	if n64InstDefault == "" {
		n64InstDefault = "/Users/tech/.local/share/n64-toolchain"
	}
	n64InstFlag := flag.String("n64-inst", n64InstDefault, "native libdragon toolchain prefix")
	captureFlag := flag.String("capture-output", "", "private physical capture destination")
	flag.Parse()

	output, err := privatePath(*outputFlag)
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
		capture = filepath.Join(privateRoot, "working", "rdram_timing_sprint", "captures", "pak_explicit_restore_4_to_2_candidate_dwell_meta_v1")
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

	buildID := "ras-pak-explicit-restore-4-to-2-candidate-dwell-meta-" + commit[:10]
	buildDir := filepath.Join(output, "build")
	makeLog := filepath.Join(output, "build.log")
	makeArgs := []string{
		"-f", filepath.Join(repo, "benchmarks/n64/rdram_ras_probe/Makefile"),
		"N64_INST=" + *n64InstFlag, "BUILD_DIR=" + buildDir,
		"T64_RAS_PAK=1", "T64_RAS_READ_ONLY=0", "T64_RAS_SINGLE_CANDIDATE=1",
		"T64_RAS_FIELD=3", "T64_RAS_VALUE=2", "T64_RAS_BUILD_ID=" + buildID,
	}
	buildOutput, buildErr := commandOutput(ctx, output, "make", makeArgs...)
	if err := os.WriteFile(makeLog, []byte(buildOutput), 0o644); err != nil {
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
	if !strings.Contains(string(romBytes), "t64_rdram_ras_probe_v6") || !strings.Contains(string(romBytes), buildID) {
		return errors.New("ROM is missing the RAS write identity marker or build ID")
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
		return fmt.Errorf("save nm symbols: %w", err)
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
	buildScriptHash, _, err := fileHash(filepath.Join(repo, "scripts", "build_rdram_ras_timing_write.go"))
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

	commandText := fmt.Sprintf(
		"python3 scripts/run_rdram_probe_physical.py --rom %s --expect-sha %s --done-prefix T64RAS,DONE --output %s --build-receipt %s --purpose %q --session-limit 1200 --wait-lock 300\n",
		rom, romHash, capture, filepath.Join(output, "build_receipt.json"),
		"RDRAM Pak RAS explicit-restore 4-to-2 candidate with fail-closed record framing",
	)
	if err := os.WriteFile(filepath.Join(output, "run_command.txt"), []byte(commandText), 0o644); err != nil {
		return fmt.Errorf("save exact runner command: %w", err)
	}
	config := map[string]any{
		"pak": true, "read_only": false, "single_candidate": true, "field": "explicit_restore",
		"boot_fields": []int{1, 7, 10, 4}, "stage_sense_fields": []int{1, 2, 10, 4},
		"stage_irest_fields": []int{1, 2, 2, 4}, "before_fields": []int{1, 2, 2, 4},
		"after_fields": []int{1, 2, 2, 2},
		"selectors":    []int{0, 2, 4, 6}, "stage_sense_selector": 4,
		"stage_irest_selector": 4, "candidate_selector": 4,
		"coupled_selectors": []int{4, 6}, "recovery_selector": 0,
		"count_hz": 46875000, "reps_full": 7, "retention_policy": "new_candidate_only",
		"candidate_dwell_ms":    []int{1000, 10000, 60000},
		"boot_control_dwell_ms": []int{}, "stage_dwell_ms": []int{},
	}
	result := map[string]any{
		"schema":   "t64_rdram_ras_write_build_receipt_v3",
		"build_id": buildID, "source_commit_full": commit,
		"source_paths": sourcePaths, "source_sha256": sourceHash, "dirty_sources": false,
		"configuration": config,
		"rom":           rom, "rom_bytes": romSize, "rom_sha256": romHash,
		"elf_path": elf, "elf_bytes": elfSize, "elf_sha256": elfHash,
		"map_path": linkMap, "map_bytes": mapSize, "map_sha256": mapHash,
		"symbols_path": symbolsPath, "symbols_bytes": symbolsSize, "symbols_sha256": symbolsHash,
		"physical_runner_path":   "scripts/run_rdram_probe_physical.py",
		"physical_runner_sha256": runnerHash,
		"build_script_path":      "scripts/build_rdram_ras_timing_write.go",
		"build_script_sha256":    buildScriptHash,
		"toolchain":              *n64InstFlag, "make_log": makeLog, "make_log_sha256": makeHash,
		"capture_output": capture, "console_command": strings.TrimSpace(commandText),
		"physical_run_performed": false,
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
		rom, romHash, receiptPath, commandText)
	return nil
}

func privatePath(path string) (string, error) {
	rootAlias, err := filepath.Abs(privateRoot)
	if err != nil {
		return "", fmt.Errorf("resolve private asset alias: %w", err)
	}
	root, err := filepath.EvalSymlinks(privateRoot)
	if err != nil {
		return "", fmt.Errorf("resolve private asset root: %w", err)
	}
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	abs = filepath.Clean(abs)
	within := func(base string) bool {
		rel, err := filepath.Rel(base, abs)
		return err == nil && rel != "." && rel != ".." &&
			!strings.HasPrefix(rel, ".."+string(filepath.Separator))
	}
	if !within(rootAlias) && !within(root) {
		return "", fmt.Errorf("artifact path must be below %s: %s", rootAlias, abs)
	}
	if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
		return "", fmt.Errorf("create private artifact parent: %w", err)
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(abs))
	if err != nil {
		return "", fmt.Errorf("resolve private artifact parent: %w", err)
	}
	rel, err := filepath.Rel(root, parent)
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
		"ras_restore_duts_raw", "sc64aux_init", "__text_end", "__data_end", "__bss_end", "__stack",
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
		"ras_restore_duts_raw", "sc64aux_init", "__text_end", "__data_end", "__bss_end",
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
	for name, wantSize := range map[string]uint64{
		"g_ovh_buf": 4096, "g_win": 256, "g_island_canary": 256,
	} {
		start, err := address(name)
		size, ok := symbols[name]["size"].(uint64)
		if !ok {
			if number, isNumber := symbols[name]["size"].(float64); isNumber {
				size, ok = uint64(number), true
			}
		}
		if err != nil || !ok || size != wantSize || start+wantSize > heapLimit {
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
