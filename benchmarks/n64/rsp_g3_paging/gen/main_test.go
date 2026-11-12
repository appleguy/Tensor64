package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

func production(t *testing.T) []byte {
	t.Helper()
	b, err := os.ReadFile("../../g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S")
	if err != nil {
		t.Fatal(err)
	}
	return b
}
func wordsFrom(t *testing.T, s string) []uint32 {
	t.Helper()
	var out []uint32
	for _, m := range wordLine.FindAllStringSubmatch(s, -1) {
		v, err := strconv.ParseUint(m[1], 0, 32)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, uint32(v))
	}
	return out
}

// Execute only the known two counter/backedge pairs to compare the entire
// dynamic non-control instruction stream. This does not emulate numerical RSP
// operations or certify their timing. In particular, it retains the outer
// branch's useful store delay slot and rejects unsupported branch conditions.
func nonControlTrace(t *testing.T, w []uint32) []uint32 {
	t.Helper()
	var trace []uint32
	regs := map[int]int{2: 0, 10: 0}
	pc, steps := 0, 0
	for pc < len(w) {
		steps++
		if steps > 10000 {
			t.Fatal("control trace did not finish")
		}
		v := w[pc]
		op, rs, rt := v>>26, int(v>>21&31), int(v>>16&31)
		if op == 13 && rs == 0 && (rt == 2 || rt == 10) {
			regs[rt] = int(v & 65535)
			pc++
			continue
		}
		if op == 9 && rs == rt && (rt == 2 || rt == 10) {
			regs[rt] += int(int16(v & 65535))
			pc++
			continue
		}
		if op == 5 {
			if rt != 0 || (rs != 2 && rs != 10) || pc+1 >= len(w) {
				t.Fatal("unexpected branch in fixture")
			}
			if w[pc+1] != 0 {
				trace = append(trace, w[pc+1])
			}
			if regs[rs] != 0 {
				pc = branchTarget(pc, v)
			} else {
				pc += 2
			}
			continue
		}
		if v != 0 {
			trace = append(trace, v)
		}
		pc++
	}
	return trace
}

func TestUnrollPreservesDynamicNumericalStream(t *testing.T) {
	old := wordsFrom(t, string(production(t)))
	next, err := unrollHigh(old)
	if err != nil {
		t.Fatal(err)
	}
	if len(next) != 415 {
		t.Fatalf("wrong expanded word count %d", len(next))
	}
	if !reflect.DeepEqual(nonControlTrace(t, old), nonControlTrace(t, next)) {
		t.Fatal("unroll changed a dynamic arithmetic/load/store instruction or its order")
	}
	if branchTarget(len(next)-2, next[len(next)-2]) != 7 {
		t.Fatal("outer backedge not relocated")
	}
	for _, idx := range []int{7, 64, 65, 255, 256} {
		bad := append([]uint32{}, old...)
		bad[idx] ^= 1
		if _, err := unrollHigh(bad); err == nil {
			t.Fatalf("accepted broken anchor at %d", idx)
		}
	}
}

func TestAllModesUseIdenticalMathAndSafeInstrumentation(t *testing.T) {
	result, meta, err := generate(production(t))
	if err != nil {
		t.Fatal(err)
	}
	text := string(result)
	all := wordsFrom(t, text)
	if len(all) != 3*415 {
		t.Fatal("unexpected page math size")
	}
	for i := 1; i < 3; i++ {
		if !reflect.DeepEqual(all[:415], all[i*415:(i+1)*415]) {
			t.Fatal("baseline and specialized math differ")
		}
	}
	for _, name := range []string{"generic", "cached", "wide"} {
		if strings.Count(text, "page_"+name+"_entry:") != 1 {
			t.Fatal("missing/duplicate page entry")
		}
		if strings.Count(text, ".L"+name+"_batch_no_prefetch:") != 1 {
			t.Fatal("page-local labels collide")
		}
	}
	if strings.Contains(text, "ScaledGemv_Run") || strings.Contains(text, ".space") || strings.Contains(text, ".ds.") {
		t.Fatal("unused Run or filler escaped adapter")
	}
	if strings.Count(text, "mfc0 t0, COP0_DP_CLOCK") != 6 || strings.Count(text, "sw t0, G3_GROUPS_SEEN(zero)") != 3 {
		t.Fatal("compute timing does not surround every page's tile body")
	}
	cached := strings.Split(strings.Split(text, ".section .page_cached")[1], ".section .page_wide")[0]
	wide := strings.Split(text, ".section .page_wide")[1]
	for _, s := range []string{cached, wide} {
		if strings.Contains(s, "beqz a3") || strings.Contains(s, "bnez a3") {
			t.Fatal("runtime mode branch survived specialization")
		}
	}
	var e evidence
	if err := json.Unmarshal(meta, &e); err != nil {
		t.Fatal(err)
	}
	if e.SourceSHA != productionSHA || e.GeneratedSHA != sha(result) || len(e.Modes) != 3 {
		t.Fatal("bad provenance manifest")
	}
	if e.Modes[1].RemovedPerCommand != 4 || e.Modes[1].RemovedPerChunk != 4 || e.Modes[1].RemovedPerGroup != 1 || e.Modes[2].RemovedPerCommand != 3 || e.Modes[2].RemovedPerChunk != 1 || e.Modes[2].RemovedPerGroup != 2 {
		t.Fatal("branch pricing metadata changed")
	}
}

func TestSourceAndSpecializationDriftFailClosed(t *testing.T) {
	b := production(t)
	if _, _, err := generate(append(b, '\n')); err == nil {
		t.Fatal("changed source accepted without review")
	}
	body := strings.Split(string(b), "ScaledGemv_Batch:\n")[1]
	for _, anchor := range []string{sumMode, inputMode, chunkMode, groupMode} {
		bad := strings.Replace(body, anchor, "", 1)
		if _, err := specialize(bad, "cached"); err == nil {
			t.Fatal("missing mode anchor accepted")
		}
	}
	if _, err := specialize(body, "unknown"); err == nil {
		t.Fatal("unknown mode accepted")
	}
}

func TestGenerationIsByteDeterministic(t *testing.T) {
	source := production(t)
	root := t.TempDir()
	var first, firstMeta []byte
	for _, name := range []string{"a", "other-directory"} {
		dir := filepath.Join(root, name)
		if err := os.MkdirAll(dir, 0755); err != nil {
			t.Fatal(err)
		}
		input, output := filepath.Join(dir, "source.S"), filepath.Join(dir, "pages.inc")
		if err := os.WriteFile(input, source, 0600); err != nil {
			t.Fatal(err)
		}
		if err := run([]string{"-source", input, "-out", output}); err != nil {
			t.Fatal(err)
		}
		result, err := os.ReadFile(output)
		if err != nil {
			t.Fatal(err)
		}
		meta, err := os.ReadFile(output + ".manifest.json")
		if err != nil {
			t.Fatal(err)
		}
		if first == nil {
			first, firstMeta = result, meta
		} else if !bytes.Equal(first, result) || !bytes.Equal(firstMeta, meta) {
			t.Fatal("generation depends on file path or nondeterministic state")
		}
	}
}
