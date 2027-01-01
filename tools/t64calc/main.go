// t64calc: deterministic byte/bandwidth/MAC arithmetic for Tensor64 reviews.
//
// It checks arithmetic only. It never proves physical fit or speed: every
// constant it prints carries its evidence class and source locator.
//
//	t64calc pi BYTES MBPS            seconds to stream BYTES at decimal MB/s
//	t64calc rate BYTES SECONDS       decimal MB/s needed to move BYTES in SECONDS
//	t64calc ledger FILE.json         sum named allocations; compare with RDRAM tiers
//	t64calc layout FILE.json         validate a deployment_layout_v1/v2/v3 and report RDRAM margins
//	t64calc macs D VOCAB RANK APPS FFN...   per-token MACs of a looped decoder
//	t64calc rsp MACS MMACS           seconds of RSP compute at MMAC/s
//	t64calc tiles MACS               32x512 tiles (16,384 MACs each) per token
//	t64calc union EXPERTS M          expected distinct top-1 experts for M positions
//	t64calc consts                   measured/policy constants with sources
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
)

// Constant is a value with its evidence class and source.
type Constant struct {
	Name   string
	Value  float64
	Unit   string
	Class  string // PHYS, POLICY, ANALYTIC, HOST
	Source string
}

// pwd0MBps is the one cartridge bus rate, held equal to codesign/pwd0.json by TestPWD0Default.
const pwd0MBps = 50.92

// Constants are pinned to repository sources; update them only with a new source.
var Constants = []Constant{
	{"rdram_physical", 8388608, "B", "PHYS", "Expansion Pak capacity"},
	{"rdram_strict", 7597480, "B", "POLICY", "SOL5 accepted HWM, ULTRA_DECISION_LEDGER.md:38"},
	{"rdram_stretch", 8357228, "B", "POLICY", "owner +10% stretch tier, ULTRA_DECISION_LEDGER.md:231"},
	{"count_hz", 46875000, "Hz", "PHYS", "VR4300 93.75 MHz / 2 CP0 Count"},
	{"pi_default_mbps", pwd0MBps, "MB/s", "PHYS", "PWD0, codesign/pwd0.json"},
	{"pi_replay_pwd4_mbps", 19.46, "MB/s", "PHYS", "replay of old builds only: DOM1 LAT5 PWD4 PGS15, ULTRA_DECISION_LEDGER.md:381"},
	{"pi_replay_pwd5_mbps", 14.72, "MB/s", "PHYS", "replay of old builds only: 1 MiB at PWD5, ULTRA_DECISION_LEDGER.md:178"},
	{"rsp_gemv_mmacs", 120.66, "MMAC/s", "PHYS", "SOL5 body GEMV, ULTRA_DECISION_LEDGER.md:60"},
	{"rsp_small_cmd_mmacs", 61.57, "MMAC/s", "PHYS", "Q6 32x512 one-tile sample M=1 12,474 ticks, SCO-157"},
	{"q6_tile_macs", 16384, "MAC", "HOST", "q6_candidate_contract.json 32x512"},
	{"cdb3_fast_ms_per_token", 835.50, "ms", "PHYS", "CDB3 g5l2 real Engram fast PI, ULTRA_DECISION_LEDGER.md:385"},
	{"cdb3_fast_hwm", 8126704, "B", "PHYS", "same ROM, ULTRA_DECISION_LEDGER.md:385"},
	{"l110_trained_ms_per_token", 433.4, "ms", "PHYS", "trained L110+Engram, ULTRA_DECISION_LEDGER.md:47,59"},
}

// PISeconds is bytes / (mbps * 1e6).
func PISeconds(bytes, mbps float64) float64 { return bytes / (mbps * 1e6) }

// RequiredMBps is bytes / seconds / 1e6.
func RequiredMBps(bytes, seconds float64) float64 { return bytes / seconds / 1e6 }

// DecoderMACs counts projection MACs for one token of a looped decoder:
// apps applications of attention (Q,O d*d; K,V d*kv) plus gated FFNs
// (3*d*w for each listed width), plus a rank-r head (vocab*r + d*r; r=0 means tied full d).
// Attention-score MACs over the context are excluded and must be added separately.
func DecoderMACs(d, kv, vocab, rank, apps int, ffn []int) int {
	app := 2*d*d + 2*d*kv
	for _, w := range ffn {
		app += 3 * d * w
	}
	head := vocab * d
	if rank > 0 {
		head = vocab*rank + d*rank
	}
	return apps*app + head
}

// ExpectedDistinctExperts is E[k] = E * (1 - (1-1/E)^M) for uniform top-1 routing.
func ExpectedDistinctExperts(experts, m int) float64 {
	e := float64(experts)
	return e * (1 - math.Pow(1-1/e, float64(m)))
}

// Allocation is one ledger row. Phase-free rows are live for the whole token.
type Allocation struct {
	Name  string `json:"name"`
	Bytes int64  `json:"bytes"`
	Class string `json:"class"`
}

// Ledger sums rows and reports margins against the three RDRAM tiers.
type Ledger struct {
	Total   int64            `json:"total"`
	Margins map[string]int64 `json:"margin_to_tier"`
	Unknown []string         `json:"rows_without_class"`
}

func SumLedger(rows []Allocation) Ledger {
	var total int64
	l := Ledger{Margins: map[string]int64{}}
	for _, r := range rows {
		total += r.Bytes
		if r.Class == "" {
			l.Unknown = append(l.Unknown, r.Name)
		}
	}
	l.Total = total
	for _, c := range Constants[:3] {
		l.Margins[c.Name] = int64(c.Value) - total
	}
	return l
}

func num(s string) float64 {
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		fmt.Fprintf(os.Stderr, "not a number: %q\n", s)
		os.Exit(2)
	}
	return v
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: t64calc pi|rate|ledger|layout|emit-b07|macs|rsp|tiles|union|consts ... (see source header)")
	fmt.Fprintln(os.Stderr, "layout options: [--json] [--measured BYTES] [--tolerance BYTES] [--pi-rate BPS]")
	os.Exit(2)
}

func main() {
	a := os.Args[1:]
	if len(a) == 0 {
		usage()
	}
	switch a[0] {
	case "pi":
		if len(a) != 3 {
			usage()
		}
		fmt.Printf("%.6f s\n", PISeconds(num(a[1]), num(a[2])))
	case "rate":
		if len(a) != 3 {
			usage()
		}
		fmt.Printf("%.6f MB/s\n", RequiredMBps(num(a[1]), num(a[2])))
	case "rsp":
		if len(a) != 3 {
			usage()
		}
		fmt.Printf("%.6f s\n", num(a[1])/(num(a[2])*1e6))
	case "tiles":
		if len(a) != 2 {
			usage()
		}
		fmt.Printf("%.3f tiles\n", num(a[1])/16384)
	case "union":
		if len(a) != 3 {
			usage()
		}
		fmt.Printf("%.4f experts\n", ExpectedDistinctExperts(int(num(a[1])), int(num(a[2]))))
	case "macs":
		// macs D KV VOCAB RANK APPS FFN1 [FFN2...]
		if len(a) < 7 {
			usage()
		}
		var ffn []int
		for _, s := range a[6:] {
			ffn = append(ffn, int(num(s)))
		}
		fmt.Printf("%d MAC/token (projections only)\n",
			DecoderMACs(int(num(a[1])), int(num(a[2])), int(num(a[3])), int(num(a[4])), int(num(a[5])), ffn))
	case "ledger":
		if len(a) != 2 {
			usage()
		}
		b, err := os.ReadFile(a[1])
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		var rows []Allocation
		if err := json.Unmarshal(b, &rows); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		out, _ := json.MarshalIndent(SumLedger(rows), "", "  ")
		fmt.Println(string(out))
	case "layout":
		code := runLayout(a[1:], os.Stdout, os.Stderr)
		if code != 0 {
			os.Exit(code)
		}
	case "emit-b07":
		os.Exit(runEmitB07(a[1:], os.Stdout, os.Stderr))
	case "consts":
		cs := append([]Constant(nil), Constants...)
		sort.SliceStable(cs, func(i, j int) bool { return cs[i].Class < cs[j].Class })
		for _, c := range cs {
			fmt.Printf("%-28s %14.4f %-7s %-8s %s\n", c.Name, c.Value, c.Unit, c.Class, c.Source)
		}
	default:
		usage()
	}
}
