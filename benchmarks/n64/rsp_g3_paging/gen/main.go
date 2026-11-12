// gen adapts the pinned production paired Batch without copying its math into
// a new maintained kernel. Every mode has the SAME high-dot-loop unrolling.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

const productionSHA = "e0df57c9b67aa274966066074bf6adaccddc05bbdf3d5c183aef29d1668dbe81"

var wordLine = regexp.MustCompile(`(?m)^\s*\.word\s+(0x[0-9a-fA-F]+)[^\n]*\n`)
var gvDefine = regexp.MustCompile(`(?m)^#define GV_[^\n]+\n`)

type elision struct {
	Mode                string `json:"mode"`
	Signature           int    `json:"signature"`
	RemovedPerCommand   int    `json:"removed_scalar_instructions_per_command"`
	RemovedPerChunk     int    `json:"removed_scalar_instructions_per_32row_chunk"`
	RemovedPerGroup     int    `json:"removed_scalar_instructions_per_K64_group"`
	RemovedTakenCommand int    `json:"removed_taken_branches_per_command"`
	RemovedTakenChunk   int    `json:"removed_taken_branches_per_32row_chunk"`
	RemovedTakenGroup   int    `json:"removed_taken_branches_per_K64_group"`
	DelaySlots          string `json:"delay_slot_accounting"`
}
type evidence struct {
	SchemaVersion     int       `json:"schema_version"`
	SourceSHA         string    `json:"source_sha256"`
	GeneratedSHA      string    `json:"generated_sha256"`
	OriginalBodyWords int       `json:"original_body_words"`
	UnrolledBodyWords int       `json:"unrolled_body_words"`
	UnrollFactor      int       `json:"high_dot_unroll_factor"`
	Modes             []elision `json:"branch_elision"`
	Scope             string    `json:"scope"`
}

func sha(b []byte) string { v := sha256.Sum256(b); return hex.EncodeToString(v[:]) }
func replaceOnce(s, old, next string) (string, error) {
	if strings.Count(s, old) != 1 {
		return "", fmt.Errorf("production anchor drift: %q", old)
	}
	return strings.Replace(s, old, next, 1), nil
}
func branchTarget(index int, word uint32) int { return index + 1 + int(int16(word&65535)) }

// The only removed instructions are the high-loop counter and its backedge.
// Arithmetic, vector loads/stores, and every delay-slot instruction outside
// that loop retain their order. The outer backedge is relocated explicitly.
func unrollHigh(words []uint32) ([]uint32, error) {
	if len(words) != 257 || words[7] != 0x340a0004 || words[64] != 0x1540ffc8 || words[65] != 0 || words[255] != 0x1440ff07 || words[256] != 0xe8cb207f || branchTarget(64, words[64]) != 9 || branchTarget(255, words[255]) != 7 {
		return nil, errors.New("paired high-loop/outer-loop anchors drifted")
	}
	var loop []uint32
	removed := 0
	for _, v := range words[9:64] {
		if v == 0x254affff {
			removed++
			continue
		}
		if v>>26 == 4 || v>>26 == 5 {
			return nil, errors.New("unexpected branch inside high-dot loop")
		}
		loop = append(loop, v)
	}
	if removed != 1 {
		return nil, errors.New("high-dot decrement anchor drifted")
	}
	out := append([]uint32{}, words[:7]...)
	outer := len(out)
	out = append(out, words[8])
	for i := 0; i < 4; i++ {
		out = append(out, loop...)
	}
	out = append(out, words[66:]...)
	back := len(out) - 2
	out[back] = out[back]&0xffff0000 | uint32(uint16(int16(outer-back-1)))
	return out, nil
}

const sumMode = " beqz a3, .Lcache_sums_wide\n li s4, GV_SUMS\n li s4, GV_CACHE_SUMS\n.Lcache_sums_wide:\n"
const inputMode = " beqz a3, .Lcache_input_ready\n nop\n lw s0, 4(t4)\n li s4, GV_ACT\n lw t0, 24(t4)\n sll t0, t0, 7\n addiu t0, t0, -1\n move t1, zero\n jal DMAIn\n nop\n.Lcache_input_ready:\n"
const chunkMode = " lw a1, 4(t4)\n li k1, GV_SUMS\n beqz a3, .Lcache_chunk_ready\n li v1, GV_M0\n li a1, GV_ACT\n li k1, GV_CACHE_SUMS\n li v1, GV_CACHE_META\n.Lcache_chunk_ready:\n"
const groupMode = " bnez a3, .Lcache_group_load\n move t0, a1\n move s0, a1\n li s4, GV_ACT\n li t0, 127\n move t1, zero\n jal DMAIn\n nop\n li t0, GV_ACT\n.Lcache_group_load:\n"

func specialize(body, mode string) (string, error) {
	if mode == "generic" {
		return body, nil
	}
	if mode != "cached" && mode != "wide" {
		return "", errors.New("unknown page mode")
	}
	pairs := [][2]string{}
	if mode == "cached" {
		pairs = append(pairs, [2]string{" sltiu a3, t1, 9             # a3 is dead after saving row geometry\n", " li a3, 1                 # cached-page contract: groups <= 8\n"})
		pairs = append(pairs, [2]string{sumMode, " li s4, GV_CACHE_SUMS\n"})
		pairs = append(pairs, [2]string{inputMode, " lw s0, 4(t4)\n li s4, GV_ACT\n lw t0, 24(t4)\n sll t0, t0, 7\n addiu t0, t0, -1\n move t1, zero\n jal DMAIn\n nop\n"})
		pairs = append(pairs, [2]string{chunkMode, " li a1, GV_ACT\n li k1, GV_CACHE_SUMS\n li v1, GV_CACHE_META\n"})
		pairs = append(pairs, [2]string{groupMode, " move t0, a1\n"})
	} else {
		pairs = append(pairs, [2]string{" sltiu a3, t1, 9             # a3 is dead after saving row geometry\n", " li a3, 0                 # wide-page contract: groups > 8\n"})
		pairs = append(pairs, [2]string{sumMode, " li s4, GV_SUMS\n"})
		pairs = append(pairs, [2]string{inputMode, ""})
		pairs = append(pairs, [2]string{chunkMode, " lw a1, 4(t4)\n li k1, GV_SUMS\n li v1, GV_M0\n"})
		pairs = append(pairs, [2]string{groupMode, " move s0, a1\n li s4, GV_ACT\n li t0, 127\n move t1, zero\n jal DMAIn\n nop\n li t0, GV_ACT\n"})
	}
	var err error
	for _, p := range pairs {
		body, err = replaceOnce(body, p[0], p[1])
		if err != nil {
			return "", err
		}
	}
	return body, nil
}

const computeStart = `.Lbatch_no_prefetch:
 # Scalar-only timing preserves VCO/VCC/VCE and every live vector register.
 mfc0 t0, COP0_DP_CLOCK
 sw t0, G3_COMPUTE_START(zero)
`
const computeEnd = ` # t0..t3 are dead here; leave all production live-outs untouched.
 mfc0 t0, COP0_DP_CLOCK
 lw t1, G3_COMPUTE_START(zero)
 lw t2, G3_COMPUTE_TICKS(zero)
 li t3, 0x00ffffff
 subu t0, t0, t1
 and t0, t0, t3
 addu t2, t2, t0
 sw t2, G3_COMPUTE_TICKS(zero)
 lw t0, G3_GROUPS_SEEN(zero)
 nop
 nop
 addiu t0, t0, 1
 sw t0, G3_GROUPS_SEEN(zero)
`

func generate(source []byte) ([]byte, []byte, error) {
	if sha(source) != productionSHA {
		return nil, nil, errors.New("production source SHA changed; review the adapter anchors before rebinding")
	}
	s := string(source)
	if strings.Count(s, "ScaledGemv_Batch:\n") != 1 || strings.Count(s, "ScaledGemv_Run:\n") != 1 {
		return nil, nil, errors.New("production command anchors drifted")
	}
	body := strings.Split(s, "ScaledGemv_Batch:\n")[1]
	matches := wordLine.FindAllStringSubmatchIndex(body, -1)
	if len(matches) != 257 {
		return nil, nil, errors.New("paired instruction block length drifted")
	}
	var words []uint32
	for _, m := range matches {
		v, err := strconv.ParseUint(body[m[2]:m[3]], 0, 32)
		if err != nil {
			return nil, nil, err
		}
		words = append(words, uint32(v))
	}
	// Insist on one uninterrupted encoded block so no real instruction is lost.
	first, last := matches[0][0], matches[len(matches)-1][1]
	if strings.TrimSpace(wordLine.ReplaceAllString(body[first:last], "")) != "" {
		return nil, nil, errors.New("paired block contains unexpected non-word content")
	}
	expanded, err := unrollHigh(words)
	if err != nil {
		return nil, nil, err
	}
	var encoded strings.Builder
	for _, v := range expanded {
		fmt.Fprintf(&encoded, " .word 0x%08x\n", v)
	}
	body = body[:first] + encoded.String() + computeEnd + body[last:]
	body, err = replaceOnce(body, ".Lbatch_no_prefetch:\n", computeStart)
	if err != nil {
		return nil, nil, err
	}
	defines := gvDefine.FindAllString(s, -1)
	if len(defines) != 12 {
		return nil, nil, fmt.Errorf("GV alias count changed: %d", len(defines))
	}
	var out strings.Builder
	fmt.Fprintf(&out, "/* Generated from paired.S SHA256 %s; no Run, copied data or filler. */\n", productionSHA)
	for _, d := range defines {
		out.WriteString(d)
	}
	modes := []elision{
		{Mode: "generic", Signature: 0, DelaySlots: "Baseline retains every runtime mode branch and its original delay slot."},
		{Mode: "cached", Signature: 1, RemovedPerCommand: 4, RemovedPerChunk: 4, RemovedPerGroup: 1, RemovedTakenGroup: 1, DelaySlots: "Counts include dead delay-slot address initialization and input-branch nop; the useful group delay-slot move is retained."},
		{Mode: "wide", Signature: 2, RemovedPerCommand: 3, RemovedPerChunk: 1, RemovedPerGroup: 2, RemovedTakenCommand: 2, RemovedTakenChunk: 1, DelaySlots: "Counts include the input-branch nop and dead group delay-slot move; useful sums/chunk delay-slot setup is retained."},
	}
	for _, m := range modes {
		b, err := specialize(body, m.Mode)
		if err != nil {
			return nil, nil, err
		}
		b = strings.ReplaceAll(b, ".L", ".L"+m.Mode+"_")
		fmt.Fprintf(&out, "\n.section .page_%s,\"ax\",@progbits\n.globl page_%s_entry\npage_%s_entry:\n li t0, %d\n sw t0, G3_SIGNATURE(zero)\n", m.Mode, m.Mode, m.Mode, m.Signature)
		out.WriteString(b)
		out.WriteString("\n.balign 8\n")
	}
	result := []byte(out.String())
	report := evidence{SchemaVersion: 1, SourceSHA: sha(source), GeneratedSHA: sha(result), OriginalBodyWords: len(words), UnrolledBodyWords: len(expanded), UnrollFactor: 4, Modes: modes,
		Scope: "Source-derived transform metadata, not measured timing. Generic and specialized pages use identical unrolled math and scalar-only instrumentation. Branch counts are dynamic path differences; delay slots are included. No VU instruction, accumulator operation or numerical rounding is changed. Runtime must select cached for 1..8 K groups and wide for more than 8, with valid production DMEM bounds. Final linker/packer determines actual section bytes."}
	meta, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return nil, nil, err
	}
	return result, append(meta, '\n'), nil
}

func run(args []string) error {
	fs := flag.NewFlagSet("gen", flag.ContinueOnError)
	source := fs.String("source", "", "production paired.S")
	output := fs.String("out", "", "generated pages.inc")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *source == "" || *output == "" || fs.NArg() != 0 {
		return errors.New("usage: gen -source paired.S -out pages.inc")
	}
	input, err := os.ReadFile(*source)
	if err != nil {
		return err
	}
	generated, meta, err := generate(input)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(*output), 0755); err != nil {
		return err
	}
	if err := os.WriteFile(*output, generated, 0644); err != nil {
		return err
	}
	return os.WriteFile(*output+".manifest.json", meta, 0644)
}
func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
