// gen_inventory.go converts the pinned VR4300 attention disassembly into the
// deterministic basic-block inventory used by WP3a. It uses only the Go stdlib.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

type instruction struct {
	Address uint64 `json:"address"`
	Opcode  string `json:"opcode"`
	Text    string `json:"text"`
}

type mix struct {
	Load   int `json:"load"`
	Store  int `json:"store"`
	Int    int `json:"int"`
	FPU    int `json:"fpu"`
	Branch int `json:"branch"`
}

type block struct {
	Start        string        `json:"start"`
	End          string        `json:"end"`
	Instruction  int           `json:"instruction_count"`
	Mix          mix           `json:"mix"`
	Successors   []string      `json:"successors"`
	TripCount    string        `json:"trip_count"`
	Dependencies []string      `json:"dependencies"`
	Instructions []instruction `json:"instructions"`
}

type output struct {
	Schema           string  `json:"schema"`
	Scope            string  `json:"scope"`
	Source           string  `json:"source"`
	Binary           string  `json:"binary"`
	Clock            string  `json:"clock"`
	LatencyReference string  `json:"latency_reference"`
	Blocks           []block `json:"blocks"`
}

var addressRE = regexp.MustCompile(`^([0-9a-fA-F]{8}):`)
var targetRE = regexp.MustCompile(`\b([0-9a-fA-F]{8})\s+<attention(?:\+0x[0-9a-fA-F]+)?>`)

func inScope(a uint64) bool {
	return (a >= 0x8001d5ac && a <= 0x8001d8bc) || (a >= 0x8001d37c && a <= 0x8001d444)
}

func isControl(op string) bool {
	return op == "j" || op == "jal" || op == "jr" || op == "jalr" || strings.HasPrefix(op, "b")
}

func isBranch(op string) bool { return isControl(op) }

func category(op string) string {
	if isBranch(op) {
		return "branch"
	}
	switch op {
	case "lw", "lwu", "ld", "lwl", "lwr", "lb", "lbu", "lh", "lhu", "lwc1", "ldc1":
		return "load"
	case "sw", "sd", "swl", "swr", "sb", "sh", "swc1", "sdc1":
		return "store"
	}
	if strings.Contains(op, ".") || strings.HasPrefix(op, "cvt") || op == "mtc1" || op == "mfc1" || op == "dmtc1" || op == "dmfc1" || op == "cfc1" || op == "ctc1" {
		return "fpu"
	}
	return "int"
}

func trip(a uint64) string {
	switch {
	case a >= 0x8001d698 && a <= 0x8001d6e4:
		return "per head; loop body/path: n = min(pos + 1, E_CTX); max/score scan"
	case a >= 0x8001d6f8 && a <= 0x8001d7e0:
		return "per head; loop body/path: n = min(pos + 1, E_CTX); exp and running-sum loop"
	case a >= 0x8001d7e4 && a <= 0x8001d824:
		return "per head; loop body/path: n = min(pos + 1, E_CTX); normalize and max-weight loop"
	case a >= 0x8001d828 && a <= 0x8001d854:
		return "once per head"
	case a >= 0x8001d868 && a <= 0x8001d8bc:
		return "per head: E_CTX = 128 output codes; valid divisions/calls for t < n"
	case a >= 0x8001d37c && a <= 0x8001d3b0:
		return "head completion; 8 heads per attention call"
	case a >= 0x8001d3b4 && a <= 0x8001d3f0:
		return "once after 8 heads; sync_out and asoft stage-end hook"
	case a >= 0x8001d3f4 && a <= 0x8001d444:
		return "once after 8 heads; TICK end clock read/tick update if clock is non-null"
	case a >= 0x8001d5ac && a < 0x8001d62c:
		return "once per attention call; asoft stage entry/setup"
	case a >= 0x8001d62c && a < 0x8001d698:
		return "once per head; scratch clear and score-loop setup"
	default:
		return "UNKNOWN path frequency; conditional or stage setup"
	}
}

func dependencies(a uint64) []string {
	switch {
	case a >= 0x8001d698 && a <= 0x8001d6e4:
		return []string{"int32 dot -> CVT.S.W -> MUL.S(qscale) -> MUL.S(key scale) -> MUL.S(0.125); score -> C.LT.S/max recurrence", "LWC1 f0/f2 have an independent load/convert between load and use; no immediate load-use pair in this loop; cache service UNKNOWN"}
	case a >= 0x8001d6f8 && a <= 0x8001d7e0:
		return []string{"score - max -> exp clamp/round -> lrintf -> range reduction -> dependent MUL.S/ADD.S Horner chain -> scale multiply -> SWC1 -> dependent running ADD.S", "LWC1 input is followed by an independent instruction before use; lrintf body/call cost and branch data path UNKNOWN"}
	case a >= 0x8001d7e4 && a <= 0x8001d824:
		return []string{"LWC1 probability -> DIV.S(sum) -> MUL.S(value) -> C.LT.S/max recurrence; next loop iteration consumes prior max", "LWC1 is followed by an independent load before the DIV.S use; cache service UNKNOWN"}
	case a >= 0x8001d828 && a <= 0x8001d854:
		return []string{"max weight -> DIV.S(32767) -> compare/clamp -> store scale"}
	case a >= 0x8001d868 && a <= 0x8001d8bc:
		return []string{"probability -> DIV.S(weight scale) -> lrintf -> integer clamp -> SH", "LWC1 argument is followed by JALR before delay-slot DIV.S; lrintf body/call cost, cache/writeback/sync_out cost UNKNOWN"}
	case a >= 0x8001d5ac && a < 0x8001d5c4:
		return []string{"LW clock pointer -> BEQZL immediately consumes load result; one-cycle LDI per VR4300 §4.6.5 p. 109; clock routine/cache-miss cost UNKNOWN"}
	case a >= 0x8001d5c4 && a < 0x8001d5e0:
		return []string{"LW stage-hook pointer -> BEQZ immediately consumes load result; one-cycle LDI per VR4300 §4.6.5 p. 109; callback/cache-miss cost UNKNOWN"}
	case a >= 0x8001d5e0 && a < 0x8001d698:
		return []string{"per-head scratch initialization and setup; memset call cost: UNKNOWN"}
	case a >= 0x8001d3e0 && a <= 0x8001d3e8:
		return []string{"LW stage-hook pointer -> BEQZ immediately consumes load result; one-cycle LDI per VR4300 §4.6.5 p. 109; callback cost UNKNOWN"}
	case a >= 0x8001d37c && a <= 0x8001d3f0:
		return []string{"head counter -> 8-head loop; sync_out and stage instrumentation costs: UNKNOWN"}
	case a >= 0x8001d3f4 && a <= 0x8001d444:
		return []string{"LW clock pointer -> BEQZL immediately consumes load result; one-cycle LDI per VR4300 §4.6.5 p. 109; end-start delta/ticks update; clock routine/cache-miss cost UNKNOWN"}
	default:
		return []string{"branch/data-dependent path: UNKNOWN"}
	}
}

func main() {
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: go run gen_inventory.go <objdump.txt>")
		os.Exit(2)
	}
	f, err := os.Open(os.Args[1])
	if err != nil {
		panic(err)
	}
	defer f.Close()
	var ins []instruction
	r := bufio.NewReader(f)
	for {
		line, readErr := r.ReadString('\n')
		m := addressRE.FindStringSubmatch(line)
		fields := strings.Fields(line)
		if m != nil && len(fields) >= 3 {
			a, e := strconv.ParseUint(m[1], 16, 64)
			if e != nil {
				panic(e)
			}
			ins = append(ins, instruction{a, fields[2], strings.Join(fields[3:], " ")})
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			panic(readErr)
		}
	}
	if len(ins) == 0 {
		panic("no instruction lines found")
	}
	sort.Slice(ins, func(i, j int) bool { return ins[i].Address < ins[j].Address })
	byAddr := make(map[uint64]instruction, len(ins))
	leaders := map[uint64]bool{}
	for _, i := range ins {
		byAddr[i.Address] = i
	}
	for n, i := range ins {
		if !isControl(i.Opcode) {
			continue
		}
		if n+2 < len(ins) && ins[n+2].Address == i.Address+8 {
			leaders[ins[n+2].Address] = true
		}
		if m := targetRE.FindStringSubmatch(i.Text); m != nil {
			t, e := strconv.ParseUint(m[1], 16, 64)
			if e != nil {
				panic(e)
			}
			if _, ok := byAddr[t]; ok {
				leaders[t] = true
			}
		}
	}
	leaders[ins[0].Address] = true
	var starts []uint64
	for a := range leaders {
		starts = append(starts, a)
	}
	sort.Slice(starts, func(i, j int) bool { return starts[i] < starts[j] })
	var blocks []block
	for n, start := range starts {
		end := uint64(0)
		if n+1 < len(starts) {
			end = starts[n+1] - 4
		} else {
			end = ins[len(ins)-1].Address
		}
		var body []instruction
		for _, i := range ins {
			if i.Address >= start && i.Address <= end {
				body = append(body, i)
			}
		}
		if len(body) == 0 || !inScope(start) {
			continue
		}
		b := block{Start: fmt.Sprintf("0x%08x", start), End: fmt.Sprintf("0x%08x", body[len(body)-1].Address), Instruction: len(body), TripCount: trip(start), Dependencies: dependencies(start), Instructions: body, Successors: []string{}}
		for _, i := range body {
			switch category(i.Opcode) {
			case "load":
				b.Mix.Load++
			case "store":
				b.Mix.Store++
			case "int":
				b.Mix.Int++
			case "fpu":
				b.Mix.FPU++
			case "branch":
				b.Mix.Branch++
			}
		}
		control := -1
		for k := len(body) - 1; k >= 0 && k >= len(body)-2; k-- {
			if isControl(body[k].Opcode) {
				control = k
				break
			}
		}
		if control >= 0 {
			branch := body[control]
			if m := targetRE.FindStringSubmatch(branch.Text); m != nil {
				if t, e := strconv.ParseUint(m[1], 16, 64); e == nil && inScope(t) {
					b.Successors = append(b.Successors, fmt.Sprintf("0x%08x", t))
				}
			}
			if branch.Opcode != "j" && branch.Opcode != "jr" {
				next := branch.Address + 8
				if _, ok := byAddr[next]; ok && inScope(next) {
					b.Successors = append(b.Successors, fmt.Sprintf("0x%08x", next))
				}
			}
		}
		blocks = append(blocks, b)
	}
	out := output{
		Schema:           "tensor64-pipe-wp3a-inventory-v1",
		Scope:            "Successful CPU asoft path in the captured attention() function: TICK start clock read, stage entry/setup, per-head score/max scan, exp and sum, normalization, probability quantization, 8-head loop, sync_out, stage-end hook, end clock read and tick update. Cold failure/empty-context paths are excluded.",
		Source:           "fv3_r1 staged e2e_core.c SHA-256 115e42fe56eabe46504d84e4a7f33f351c25f74f7abeb6ee0fa681845fe9a842; source_ref 8e73370; benchmark source lines 187-270; E_NH=8, E_CTX=128; groups=5, layers/group=2, loops/group=2 => 20 attention calls per decoded token.",
		Binary:           "fv3_r1 x5v6_g5l2.elf SHA-256 8f292f30fb516eb9de8b916a09cffdb60159645607fd356fb3dfe4f794b12b2f; ROM SHA-256 7bbe398a7add1fc35c4b02d46881226b5445a30b27447383d6d54a6b6b8c1b9e; compiled -O2 -fno-fast-math -ffp-contract=off; toolchain binutils 2.45.",
		Clock:            "ANALYTIC: nominal VR4300 CPU clock 93.75 MHz. FV3 stage anchor 82.043 ms is MEASURED-PHYS; its conversion is from the review table, not inferred from instruction counts.",
		LatencyReference: "ANALYTIC from NEC VR4300/VR4305/VR4310 User's Manual, 7th ed. (2000): §4.6.5 p. 109 one-cycle immediate load-use interlock; §7.5.6 pp. 230-233 LWC1/LDC1 one-cycle base plus optional immediate-use interlock (Table 7-13 2/1), SWC1 1, ADD.S/SUB.S 3, MUL.S 5, DIV.S 29, dependent-result latency adds one, unlisted CPU/FPU latency 1 PClock. FPU effective latency shortening and exception/data paths vary. Cache/DMA/queue costs UNKNOWN; data-cache busy behavior §4.6.6-4.6.7 pp. 110-111.",
		Blocks:           blocks,
	}
	w := json.NewEncoder(os.Stdout)
	w.SetIndent("", "  ")
	if err = w.Encode(out); err != nil {
		panic(err)
	}
}
