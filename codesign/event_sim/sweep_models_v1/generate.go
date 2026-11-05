package main

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

const (
	dModel             = 512
	kvWidth            = 128
	queryHeads         = 8
	headDim            = 64
	groups             = 5
	physicalLayers     = 2
	defaultContext     = 256
	trainingPositions  = 200015872
	strictRDRAMBytes   = 7597480
	physicalRDRAMBytes = 8388608
	fastPIMBps         = 19.46
	rspMMACsPerSecond  = 120.66
	e2eTieMS           = 0.650858666
)

type Candidate struct {
	ID             string
	Fixed          bool
	ArmRef         string
	Kind           string
	Groups         int
	Loops          int
	Layers         int
	Experts        int
	TopK           int
	SharedFFN      int
	ExpertFFN      int
	Engram         bool
	Vocab          int
	Rank           int
	Context        int
	Positions      int
	TotalParam     int64
	Active         int64
	MACs           int64
	PIBytes        int64
	RDRAMBytes     int64
	StrictFit      bool
	StrictRoom     int64
	PhysicalFit    bool
	TokS           float64
	BPB            float64
	QualityDensity float64
	LatencyMS      float64
	TieGroup       string
	FitReceipt     string
}

type Allocation struct {
	Name  string `json:"name"`
	Bytes int64  `json:"bytes"`
	Class string `json:"class"`
}

type Ledger struct {
	Total   int64            `json:"total"`
	Margins map[string]int64 `json:"margin_to_tier"`
	Unknown []string         `json:"rows_without_class"`
}

type Anchor struct {
	ID        string
	Bpb       float64
	Params    int64
	Active    int64
	Positions int64
	Source    string
}

type Fit struct {
	Intercept float64
	Slope     float64
}

var (
	calcPath string
	outDir   string
	tmpDir   string
	fitLines bytes.Buffer
)

func check(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
}

func intText(v int64) string { return strconv.FormatInt(v, 10) }
func boolText(v bool) string {
	if v {
		return "true"
	}
	return "false"
}
func classText() string { return "ANALYTIC" }

func runCalc(args ...string) string {
	cmd := exec.Command(calcPath, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		check(fmt.Errorf("t64calc %s failed: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(stderr.String())))
	}
	return strings.TrimSpace(string(out))
}

func leadingFloat(s string) float64 {
	fields := strings.Fields(s)
	if len(fields) == 0 {
		check(fmt.Errorf("missing numeric t64calc output: %q", s))
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	check(err)
	return v
}

func packedTileBytes(rows, cols int) int64 {
	colTiles := (cols + 63) / 64
	return int64(rows*cols/2 + (rows/8)*colTiles*2)
}

func bodyParams(c Candidate) (attn, shared, allExperts, router int64) {
	attn = int64(2*dModel*dModel + 2*dModel*kvWidth)
	shared = int64(3 * dModel * c.SharedFFN)
	allExperts = int64(c.Experts * 3 * dModel * c.ExpertFFN)
	router = int64(dModel * c.Experts)
	return
}

func parameterCounts(c Candidate) (int64, int64) {
	attn, shared, allExperts, router := bodyParams(c)
	body := int64(c.Layers) * (attn + shared + allExperts + router)
	embed := int64(c.Vocab * dModel)
	head := int64(c.Vocab*c.Rank + dModel*c.Rank)
	if c.Rank == 0 {
		head = int64(c.Vocab * dModel)
	}
	norms := int64(c.Layers * 4 * dModel)
	total := embed + head + body + norms
	activeExperts := int64(c.TopK * 3 * dModel * c.ExpertFFN)
	active := int64(c.Layers)*(attn+shared+activeExperts+router) + int64(dModel) + head + norms
	return total, active
}

func makeRows() []Candidate {
	var rows []Candidate
	add := func(c Candidate) {
		if c.ID == "" {
			c.ID = fmt.Sprintf("CH-%03d", len(rows)+1)
		}
		c.TotalParam, c.Active = parameterCounts(c)
		rows = append(rows, c)
	}
	vocabs := []int{12288, 16384, 24576}
	ranks := []int{96, 128, 192}
	for _, width := range []int{512, 768} {
		for _, vocab := range vocabs {
			for _, rank := range ranks {
				for _, engram := range []bool{false, true} {
					add(Candidate{Kind: "dense", Groups: groups, Loops: 2, Layers: physicalLayers, SharedFFN: width, Vocab: vocab, Rank: rank, Context: defaultContext, Positions: trainingPositions, Engram: engram})
				}
			}
		}
	}
	for _, loops := range []int{2, 4} {
		for _, vocab := range vocabs {
			for _, rank := range ranks {
				for _, engram := range []bool{false, true} {
					add(Candidate{Kind: "recurrent_shared_loop", Groups: groups, Loops: loops, Layers: physicalLayers, SharedFFN: 704, Vocab: vocab, Rank: rank, Context: defaultContext, Positions: trainingPositions, Engram: engram})
				}
			}
		}
	}
	moe := []struct{ experts, topk, width int }{{4, 1, 384}, {4, 2, 320}, {8, 1, 512}, {8, 2, 320}, {10, 1, 640}, {16, 2, 256}}
	for _, shape := range moe {
		for _, vocab := range vocabs {
			for _, rank := range ranks {
				for _, engram := range []bool{false, true} {
					add(Candidate{Kind: "moe", Groups: groups, Loops: 2, Layers: physicalLayers, Experts: shape.experts, TopK: shape.topk, SharedFFN: 704, ExpertFFN: shape.width, Vocab: vocab, Rank: rank, Context: defaultContext, Positions: trainingPositions, Engram: engram})
				}
			}
		}
	}
	// SCO-885 fixed arms. These are compact row specifications only; the source issue owns their write-up.
	add(Candidate{ID: "G3-A", Fixed: true, ArmRef: "SCO-885/A", Kind: "moe", Groups: groups, Loops: 2, Layers: physicalLayers, Experts: 10, TopK: 1, SharedFFN: 704, ExpertFFN: 640, Engram: true, Vocab: 16384, Rank: 128, Context: 128, Positions: trainingPositions})
	add(Candidate{ID: "G3-B", Fixed: true, ArmRef: "SCO-885/B", Kind: "moe", Groups: groups, Loops: 2, Layers: physicalLayers, Experts: 10, TopK: 1, SharedFFN: 704, ExpertFFN: 640, Engram: true, Vocab: 16384, Rank: 96, Context: 256, Positions: trainingPositions})
	add(Candidate{ID: "G3-C", Fixed: true, ArmRef: "SCO-885/C", Kind: "dense_shared_loop", Groups: groups, Loops: 2, Layers: physicalLayers, SharedFFN: 448, Engram: false, Vocab: 16384, Rank: 128, Context: 256, Positions: trainingPositions})
	return rows
}

func allocations(c Candidate) []Allocation {
	attn, shared, _, router := bodyParams(c)
	selected := int64(c.TopK * 3 * dModel * c.ExpertFFN)
	if c.Experts == 0 {
		selected = 0
		router = 0
	}
	activeLayer := attn + shared + selected + router
	streamBytes := 2 * ((activeLayer + 1) / 2) // two simultaneous INT4 layer buffers
	logicalLayers := c.Groups * c.Layers
	kv := int64(logicalLayers*2*2*c.Context*headDim*2 + logicalLayers*2*2*c.Context*4*2)
	headBytes := packedTileBytes(dModel, c.Rank) + packedTileBytes(c.Vocab, c.Rank)
	if c.Rank == 0 {
		headBytes = packedTileBytes(c.Vocab, dModel)
	}
	rows := []Allocation{
		{Name: "runtime_baseline", Bytes: 338000, Class: "ANALYTIC"},
		{Name: "kv_and_scale_cache", Bytes: kv, Class: "ANALYTIC"},
		{Name: "factorized_head_q4", Bytes: headBytes, Class: "ANALYTIC"},
		{Name: "logits_and_q6_state", Bytes: int64(2 * c.Vocab * 4), Class: "ANALYTIC"},
		{Name: "active_layer_double_buffer_q4", Bytes: streamBytes, Class: "ANALYTIC"},
		{Name: "rsp_scratch_anchor", Bytes: 65664, Class: "ANALYTIC"},
	}
	if c.Engram {
		rows = append(rows, Allocation{Name: "engram_sector_scratch", Bytes: 8192, Class: "ANALYTIC"})
	}
	return rows
}

func calculate(c *Candidate) Ledger {
	apps := c.Groups * c.Loops * c.Layers
	macArgs := []string{"macs", intText(dModel), intText(kvWidth), intText(int64(c.Vocab)), intText(int64(c.Rank)), intText(int64(apps)), intText(int64(c.SharedFFN))}
	for i := 0; i < c.TopK; i++ {
		macArgs = append(macArgs, intText(int64(c.ExpertFFN)))
	}
	macOut := runCalc(macArgs...)
	projectionMACs := int64(leadingFloat(macOut))
	attentionMACs := int64(2 * queryHeads * c.Context * headDim * apps)
	routerMACs := int64(c.Layers * c.Groups * dModel * c.Experts)
	c.MACs = projectionMACs + attentionMACs + routerMACs
	rspSeconds := leadingFloat(runCalc("rsp", intText(c.MACs), strconv.FormatFloat(rspMMACsPerSecond, 'f', 2, 64)))
	attn, shared, _, router := bodyParams(*c)
	perAppParams := attn + shared + int64(c.TopK*3*dModel*c.ExpertFFN) + router
	if c.Experts == 0 {
		perAppParams -= router
	}
	weightParams := perAppParams*int64(apps) + int64(c.Vocab*c.Rank+dModel*c.Rank)
	if c.Rank == 0 {
		weightParams = perAppParams*int64(apps) + int64(c.Vocab*dModel)
	}
	c.PIBytes = (weightParams + 1) / 2
	piSeconds := leadingFloat(runCalc("pi", intText(c.PIBytes), strconv.FormatFloat(fastPIMBps, 'f', 2, 64)))
	c.TokS = 1 / (rspSeconds + piSeconds) // serialized RSP+PI service proxy; no CPU/SD/overlap credit
	input := allocations(*c)
	encoded, err := json.Marshal(input)
	check(err)
	inputPath := filepath.Join(tmpDir, c.ID+".json")
	check(os.WriteFile(inputPath, encoded, 0600))
	out := runCalc("ledger", inputPath)
	var ledger Ledger
	check(json.Unmarshal([]byte(out), &ledger))
	if len(ledger.Unknown) != 0 {
		check(fmt.Errorf("t64calc ledger has unclassified rows for %s", c.ID))
	}
	c.RDRAMBytes = ledger.Total
	c.StrictRoom = ledger.Margins["rdram_strict"]
	c.StrictFit = c.StrictRoom >= 0
	c.PhysicalFit = ledger.Margins["rdram_physical"] >= 0
	var rec struct {
		ID            string          `json:"row_id"`
		Input         []Allocation    `json:"allocations"`
		MacCommand    []string        `json:"t64calc_macs_argv"`
		MacReceipt    string          `json:"t64calc_macs_receipt"`
		RspReceipt    string          `json:"t64calc_rsp_receipt"`
		PiReceipt     string          `json:"t64calc_pi_receipt"`
		LedgerReceipt json.RawMessage `json:"t64calc_ledger_receipt"`
		Notes         string          `json:"evidence_note"`
	}
	rec.ID = c.ID
	rec.Input = input
	rec.MacCommand = macArgs
	rec.MacReceipt = macOut
	rec.RspReceipt = fmt.Sprintf("%.6f s", rspSeconds)
	rec.PiReceipt = fmt.Sprintf("%.6f s", piSeconds)
	rec.LedgerReceipt = json.RawMessage(out)
	rec.Notes = "t64calc arithmetic receipt; all candidate allocations are ANALYTIC inputs; physical and policy tiers are comparator constants only"
	line, err := json.Marshal(rec)
	check(err)
	fitLines.Write(line)
	fitLines.WriteByte('\n')
	c.FitReceipt = "fit_checks.jsonl#" + c.ID
	return ledger
}

func feature(params, active, positions int64) float64 {
	return math.Log10(float64(params)) + math.Log10(float64(active)) + math.Log10(float64(positions))
}

func fitAnchors() ([]Anchor, Fit) {
	base := Candidate{Groups: groups, Loops: 2, Layers: physicalLayers, Experts: 10, TopK: 1, SharedFFN: 704, ExpertFFN: 640, Rank: 128}
	base.Vocab = 16384
	ceTotal, ceActive := parameterCounts(base)
	base.Vocab = 8192
	a2Total, a2Active := parameterCounts(base)
	anchors := []Anchor{
		{ID: "CE16K", Bpb: 1.551202, Params: ceTotal, Active: ceActive, Positions: 200015872, Source: "SCO339_PAIRED_CE_KD_GATE_20261101.md; CE_BPB aggregate; measured trained checkpoint"},
		{ID: "KD16K", Bpb: 1.550449, Params: ceTotal, Active: ceActive, Positions: 200015872, Source: "SCO339_PAIRED_CE_KD_GATE_20261101.md; KD_BPB aggregate; measured trained checkpoint"},
		{ID: "A2-8K", Bpb: 1.270108, Params: a2Total, Active: a2Active, Positions: 3000000000, Source: "SCO339_PAIRED_CE_KD_GATE_20261101.md; 8K A2 checkpoint BPB; 3.0B positions per T-21 measured-run anchor"},
	}
	var sx, sy float64
	for _, a := range anchors {
		sx += feature(a.Params, a.Active, a.Positions)
		sy += a.Bpb
	}
	mx, my := sx/float64(len(anchors)), sy/float64(len(anchors))
	var cov, vari float64
	for _, a := range anchors {
		dx := feature(a.Params, a.Active, a.Positions) - mx
		cov += dx * (a.Bpb - my)
		vari += dx * dx
	}
	fit := Fit{Slope: cov / vari}
	fit.Intercept = my - fit.Slope*mx
	return anchors, fit
}

func (c *Candidate) applyQuality(f Fit) {
	c.BPB = f.Intercept + f.Slope*feature(c.TotalParam, c.Active, int64(c.Positions))
	c.QualityDensity = 1 / (c.BPB * float64(c.RDRAMBytes))
	c.LatencyMS = 1000 / c.TokS
}

func assignTies(rows []Candidate) {
	ordered := append([]Candidate(nil), rows...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].LatencyMS < ordered[j].LatencyMS })
	groupID := 0
	var anchor float64
	for i := 0; i < len(ordered); {
		groupID++
		anchor = ordered[i].LatencyMS
		id := fmt.Sprintf("TIE-%03d", groupID)
		j := i
		for j < len(ordered) && ordered[j].LatencyMS-anchor <= e2eTieMS {
			for k := range rows {
				if rows[k].ID == ordered[j].ID {
					rows[k].TieGroup = id
					break
				}
			}
			j++
		}
		i = j
	}
}

func csvCell(v any) string { return fmt.Sprint(v) }

func writeCSV(rows []Candidate) {
	file, err := os.Create(filepath.Join(outDir, "challengers.csv"))
	check(err)
	defer file.Close()
	w := csv.NewWriter(file)
	header := []string{"row_id", "row_type", "coordination_ref", "architecture", "groups", "groups_class", "loops", "loops_class", "physical_layers", "physical_layers_class", "experts", "experts_class", "top_k", "top_k_class", "shared_ffn", "shared_ffn_class", "expert_ffn", "expert_ffn_class", "engram", "vocab_tokens", "vocab_class", "tokenizer_basis", "head_rank", "rank_class", "context_tokens", "context_class", "training_positions_assumed", "positions_class", "total_params", "total_params_class", "active_params", "active_params_class", "bpb_original_utf8_byte", "bpb_class", "quality_density_per_rdram_byte", "quality_density_class", "tok_s", "tok_s_class", "rsp_mac_per_token", "macs_class", "pi_stream_bytes_per_token", "pi_bytes_class", "rdram_bytes", "rdram_class", "strict_margin_bytes", "strict_margin_class", "strict_fit", "fit_class", "physical_margin_bytes", "physical_margin_class", "physical_fit", "physical_fit_class", "latency_ms", "latency_class", "latency_tie_group", "tie_class", "t64calc_fit_receipt"}
	check(w.Write(header))
	for _, c := range rows {
		physicalMargin := physicalRDRAMBytes - c.RDRAMBytes
		rec := []string{c.ID, map[bool]string{true: "fixed", false: "sweep"}[c.Fixed], c.ArmRef, c.Kind, csvCell(c.Groups), classText(), csvCell(c.Loops), classText(), csvCell(c.Layers), classText(), csvCell(c.Experts), classText(), csvCell(c.TopK), classText(), csvCell(c.SharedFFN), classText(), csvCell(c.ExpertFFN), classText(), map[bool]string{true: "on", false: "off"}[c.Engram], csvCell(c.Vocab), classText(), "plan-30d rev 5 (BPB basis)", csvCell(c.Rank), classText(), csvCell(c.Context), classText(), csvCell(c.Positions), classText(), intText(c.TotalParam), classText(), intText(c.Active), classText(), strconv.FormatFloat(c.BPB, 'f', 9, 64), "ANALYTIC (extrapolated)", strconv.FormatFloat(c.QualityDensity, 'g', 9, 64), "ANALYTIC (extrapolated)", strconv.FormatFloat(c.TokS, 'f', 6, 64), "ANALYTIC (service proxy)", intText(c.MACs), "ANALYTIC (t64calc + context/router terms)", intText(c.PIBytes), "ANALYTIC (t64calc PI arithmetic)", intText(c.RDRAMBytes), "ANALYTIC inputs; t64calc sum", intText(c.StrictRoom), "POLICY margin from t64calc", boolText(c.StrictFit), "t64calc arithmetic vs POLICY threshold", intText(physicalMargin), "PHYS margin from t64calc", boolText(c.PhysicalFit), "t64calc arithmetic vs PHYS capacity", strconv.FormatFloat(c.LatencyMS, 'f', 6, 64), "ANALYTIC (service proxy)", c.TieGroup, "ANALYTIC tie grouping; accuracy-card threshold scope limited", c.FitReceipt}
		check(w.Write(rec))
	}
	w.Flush()
	check(w.Error())
}

func writeFitResiduals(anchors []Anchor, fit Fit) {
	file, err := os.Create(filepath.Join(outDir, "fit_residuals.csv"))
	check(err)
	defer file.Close()
	w := csv.NewWriter(file)
	check(w.Write([]string{"anchor_id", "measured_bpb", "measured_bpb_class", "total_params", "params_class", "active_params", "active_class", "training_positions", "positions_class", "fitted_bpb", "fitted_class", "residual_fitted_minus_measured", "residual_class", "source"}))
	for _, a := range anchors {
		pred := fit.Intercept + fit.Slope*feature(a.Params, a.Active, a.Positions)
		check(w.Write([]string{a.ID, strconv.FormatFloat(a.Bpb, 'f', 9, 64), "MEASURED trained-run BPB", intText(a.Params), "ANALYTIC config-derived", intText(a.Active), "ANALYTIC config-derived", intText(a.Positions), "MEASURED run positions", strconv.FormatFloat(pred, 'f', 9, 64), "ANALYTIC fit", strconv.FormatFloat(pred-a.Bpb, 'f', 9, 64), "ANALYTIC residual", a.Source}))
	}
	w.Flush()
	check(w.Error())
}

func writeFrontier(rows []Candidate, anchors []Anchor, fit Fit) {
	eligible := make([]Candidate, 0, len(rows))
	for _, c := range rows {
		if c.StrictFit {
			eligible = append(eligible, c)
		}
	}
	front := make([]Candidate, 0)
	for _, c := range eligible {
		dominated := false
		for _, d := range eligible {
			if d.ID == c.ID {
				continue
			}
			latencyAdvantage := c.LatencyMS-d.LatencyMS > e2eTieMS
			qualityAdvantage := d.BPB < c.BPB
			if (latencyAdvantage && d.BPB <= c.BPB) || (qualityAdvantage && d.LatencyMS <= c.LatencyMS+e2eTieMS) {
				dominated = true
				break
			}
		}
		if !dominated {
			front = append(front, c)
		}
	}
	sort.Slice(front, func(i, j int) bool {
		if front[i].TieGroup != front[j].TieGroup {
			return front[i].TieGroup < front[j].TieGroup
		}
		if front[i].BPB != front[j].BPB {
			return front[i].BPB < front[j].BPB
		}
		return front[i].ID < front[j].ID
	})
	var b strings.Builder
	fmt.Fprintln(&b, "# T64 architecture sweep: analytical throughput/quality frontier")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "All candidate throughput and quality values below are **ANALYTIC (extrapolated)**. BPB means bits per original UTF-8 byte under the plan-30d rev 5 tokenizer convention; vocabulary comparisons do not use bits/token. RDRAM is the modeled resident footprint. This is a simulator-screening frontier, not an absolute speed or quality claim.")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "## Quality predictor and measured-only fit")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "Fit: `BPB = β₀ + β₁ × [log₁₀(P_total) + log₁₀(P_active) + log₁₀(training_positions)]`. The three BPB outcomes are measured trained-run anchors only: CE16K, KD16K and 8K A2 MoE. Parameter counts are reconstructed analytically from their saved architecture geometry; candidate predictions use the same geometry formula. OLS has two coefficients and three observations. CE/KD share the same feature vector, so their difference appears as opposite residuals; the 8K point supplies the second unique feature vector. There is no independent validation point.")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "Fit coefficients (ANALYTIC): β₀ = %.9f; β₁ = %.9f.\n", fit.Intercept, fit.Slope)
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "| Anchor | Measured BPB (MEASURED) | Fit BPB (ANALYTIC) | Residual fit − measured (ANALYTIC) | Positions | Source |")
	fmt.Fprintln(&b, "|---|---:|---:|---:|---:|---|")
	for _, a := range anchors {
		pred := fit.Intercept + fit.Slope*feature(a.Params, a.Active, a.Positions)
		fmt.Fprintf(&b, "| %s | %.6f | %.9f | %+.9f | %d (MEASURED) | `%s` |\n", a.ID, a.Bpb, pred, pred-a.Bpb, a.Positions, a.Source)
	}
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "The predictor is deliberately small and under-supported: two unique feature vectors, three measured outcomes, and a tokenizer mismatch between 8K/16K historical checkpoints. All extrapolated candidate BPB should be treated as a screening hypothesis only. Rank-smoke r128/r192 and G2-B design evidence were excluded because they are not measured trained-run quality results.")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "## Frontier points")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "The skyline is limited to rows whose `t64calc ledger` arithmetic is within the strict RDRAM policy tier (%d B, POLICY). `quality density` is defined as `(1 / predicted BPB) / resident RDRAM bytes`; higher is better under this explicit normalization. The plotted axes are tok/s up and BPB down; RDRAM bytes are shown as the third resource dimension.\n", strictRDRAMBytes)
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "| Row | Architecture | Vocab | Rank | Engram | Context | Tok/s (ANALYTIC) | BPB / UTF-8 byte (ANALYTIC) | Quality density (ANALYTIC, 1/(BPB·RDRAM B)) | RDRAM B (t64calc sum) | Latency tie group |")
	fmt.Fprintln(&b, "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|")
	for _, c := range front {
		fmt.Fprintf(&b, "| %s | %s | %d | %d | %s | %d | %.6f | %.9f | %.9g | %d | %s |\n", c.ID, c.Kind, c.Vocab, c.Rank, map[bool]string{true: "on", false: "off"}[c.Engram], c.Context, c.TokS, c.BPB, c.QualityDensity, c.RDRAMBytes, c.TieGroup)
	}
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "Latency tie groups prevent over-ranking candidates within the conservative pairwise threshold of 0.650858666 ms/token, obtained as twice the accuracy card's held-out paired-delta maximum absolute error. The card explicitly says this does not calibrate absolute end-to-end token latency; these groups are only a ranking guard. Engram timing is uncalibrated and Engram on/off therefore gets no timing uplift in this model. The speed proxy serializes t64calc RSP service and fast-PI service, omits CPU/tokenizer/SD costs and grants no overlap, so it is not a physical throughput forecast.")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "Sweep coverage: %d generated sweep rows plus %d fixed SCO-885 arms. `fit_checks.jsonl` contains per-row t64calc MAC, RSP, PI and RDRAM ledger receipts. `fit_residuals.csv` records the measured-only quality fit residuals.\n", len(rows)-3, 3)
	check(os.WriteFile(filepath.Join(outDir, "frontier.md"), []byte(b.String()), 0644))
}

func find(rows []Candidate, pred func(Candidate) bool) (Candidate, bool) {
	for _, c := range rows {
		if pred(c) {
			return c, true
		}
	}
	return Candidate{}, false
}

func writeShortlist(rows []Candidate) {
	type Pick struct {
		Label     string
		Predicate func(Candidate) bool
		Why       string
	}
	picks := []Pick{
		{"Dense control", func(c Candidate) bool {
			return c.Kind == "dense" && c.SharedFFN == 512 && c.Vocab == 16384 && c.Rank == 128 && !c.Engram
		}, "Clean dense control at the standard vocabulary/head point; establishes the shared-loop/MoE comparisons."},
		{"Shared-loop recurrence", func(c Candidate) bool {
			return c.Kind == "recurrent_shared_loop" && c.Loops == 4 && c.Vocab == 16384 && c.Rank == 128 && !c.Engram
		}, "Tests whether extra shared-loop depth buys useful quality at a similar parameter footprint; the predictor cannot resolve this effect."},
		{"A2 MoE reproduction", func(c Candidate) bool {
			return c.Kind == "moe" && c.Experts == 10 && c.TopK == 1 && c.ExpertFFN == 640 && c.Vocab == 16384 && c.Rank == 128 && !c.Engram
		}, "Closest architecture control to the measured A2 family and the best bridge to compare its measured 8K anchor with a matched 16K run."},
		{"Matched top-2 MoE", func(c Candidate) bool {
			return c.Kind == "moe" && c.Experts == 8 && c.TopK == 2 && c.ExpertFFN == 320 && c.Vocab == 16384 && c.Rank == 128 && !c.Engram
		}, "Keeps selected expert FFN width matched to A2 while changing expert count and top-k; isolates routing/coverage value."},
		{"Engram matched ablation", func(c Candidate) bool {
			return c.Kind == "moe" && c.Experts == 10 && c.TopK == 1 && c.ExpertFFN == 640 && c.Vocab == 16384 && c.Rank == 128 && c.Engram
		}, "Pairs directly with the A2 MoE reproduction to measure Engram's quality contribution; the current fit cannot assign an Engram benefit."},
	}
	var b strings.Builder
	fmt.Fprintln(&b, "# Shortlist for real training before Nov 30")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "Planning only: launch nothing. Recommended budget is **200,015,872 positions/seed (ANALYTIC plan)** with **seeds 1996 and 1997 (ANALYTIC paired plan)**, one leased RTX 4090, sequential runs. This is the historical CE/KD exposure used for a controlled first comparison; it is not a claim that this budget is sufficient. The prior measured Arch A rate was 29,443 positions/s (MEASURED); that rate implies about 1.89 GPU-hours/seed (ANALYTIC estimate) on that architecture. Other shapes are extrapolations and must be re-estimated after a fresh lease and runtime admission.")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "All displayed candidate BPB and tok/s are ANALYTIC (extrapolated), not quality claims. These picks are based on coverage and strict-tier ledger fit, not on uncalibrated absolute latency ranking. Use the same evaluation documents; retain plan-30d rev 5 as tokenizer of record, hash any vocabulary variant, and compare BPB per original UTF-8 byte.")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "| Pick | Row | Positions/seed (ANALYTIC plan) | Seeds (ANALYTIC paired plan) | BPB (ANALYTIC) | Tok/s (ANALYTIC) | RDRAM bytes (t64calc arithmetic) | Reason |")
	fmt.Fprintln(&b, "|---|---|---:|---|---:|---:|---:|---|")
	for _, p := range picks {
		c, ok := find(rows, p.Predicate)
		if !ok {
			check(fmt.Errorf("shortlist predicate failed: %s", p.Label))
		}
		if !c.StrictFit {
			check(fmt.Errorf("shortlist row %s misses strict tier", c.ID))
		}
		fmt.Fprintf(&b, "| %s | %s | %d | 1996, 1997 | %.9f | %.6f | %d | %s |\n", p.Label, c.ID, c.Positions, c.BPB, c.TokS, c.RDRAMBytes, p.Why)
	}
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "All five comparisons share seeds and positions; the single leased RTX 4090 runs them one at a time. There is no training launch in this work. At the prior measured baseline rate, ten seed runs project to about 18.9 GPU-hours (ANALYTIC estimate), before architecture-specific throughput changes. G3-A/B/C remain fixed rows in the sweep and retain SCO-885 as their write-up owner.")
	check(os.WriteFile(filepath.Join(outDir, "shortlist.md"), []byte(b.String()), 0644))
}

func writeReadme(rows []Candidate) {
	var b strings.Builder
	fmt.Fprintln(&b, "# Sweep artifact notes")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "Deterministic generator: `generate.go`; generated rows: **%d sweep challengers plus three fixed SCO-885 rows**. The generator invokes the local native `t64calc` executable for every row's projection MAC count, RSP service arithmetic, PI service arithmetic and strict/physical/stretch RDRAM ledger.\n", len(rows)-3)
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "Reproduce on the canonical Tensor64 checkout by building the generator for the host CPU, then pass the local t64calc binary and this directory as arguments. For this run the build target was the detected Apple M2 Ultra (arm64, GOARM64=v8.6); the calculator binary and Go cache stayed under `/Volumes/NVM/AI_Agent_Runtime/tmp/`. `fit_checks.jsonl` is the durable per-row command/receipt stream.")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "Evidence boundaries: BPB outcomes are measured trained-run anchors from the CE/KD paired selection report and the 8K A2 score; parameter counts are analytical reconstructions from saved model geometry. No rank-smoke or G2-B design evidence was used as trained quality. Candidate BPB is always ANALYTIC (extrapolated) in bits per original UTF-8 byte, with plan-30d rev 5 as the tokenizer basis. The historical 8K anchor used a different tokenizer and remains explicitly mismatched. Candidate latency is an ANALYTIC serialized RSP+PI service proxy; no training, GPU, console, cartridge or WRX80 action was performed.")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "Every architecture RDRAM fit check is executed through `t64calc ledger`. The calculator has no BPB regression command; the deterministic Go generator fits the stated two-coefficient OLS to the measured-only anchor data and records each residual in `fit_residuals.csv`.")
	fmt.Fprintln(&b)
	fmt.Fprintln(&b, "RDRAM ledger allocations are all ANALYTIC and compared by t64calc with its PHYS capacity and POLICY strict/stretch tiers. A ledger pass is arithmetic screening, not proof of a physical build fit. The `frontier.md` note records the accuracy-card tie handling and the absolute-latency limitation.")
	check(os.WriteFile(filepath.Join(outDir, "README.md"), []byte(b.String()), 0644))
}

func main() {
	if len(os.Args) != 3 {
		check(fmt.Errorf("usage: generate <t64calc-path> <output-directory>"))
	}
	calcPath = os.Args[1]
	outDir = os.Args[2]
	if _, err := os.Stat(calcPath); err != nil {
		check(err)
	}
	if err := os.MkdirAll(outDir, 0755); err != nil {
		check(err)
	}
	tmpBase := "/Volumes/NVM/AI_Agent_Runtime/tmp/T21-sweep-ledger-work"
	if err := os.MkdirAll(tmpBase, 0700); err != nil {
		check(err)
	}
	var err error
	tmpDir, err = os.MkdirTemp(tmpBase, "run-")
	check(err)
	defer os.RemoveAll(tmpDir)
	rows := makeRows()
	anchors, fit := fitAnchors()
	for i := range rows {
		calculate(&rows[i])
		rows[i].applyQuality(fit)
	}
	assignTies(rows)
	check(os.WriteFile(filepath.Join(outDir, "fit_checks.jsonl"), fitLines.Bytes(), 0644))
	writeCSV(rows)
	writeFitResiduals(anchors, fit)
	writeFrontier(rows, anchors, fit)
	writeShortlist(rows)
	writeReadme(rows)
	fmt.Printf("generated %d rows; fixed=%d; strict-fit=%d; physical-fit=%d\n", len(rows), 3, count(rows, func(c Candidate) bool { return c.StrictFit }), count(rows, func(c Candidate) bool { return c.PhysicalFit }))
}

func count(rows []Candidate, pred func(Candidate) bool) int {
	n := 0
	for _, c := range rows {
		if pred(c) {
			n++
		}
	}
	return n
}
