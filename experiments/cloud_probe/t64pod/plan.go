package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

const cutoff = "2026-12-01T08:00:00Z" // End of November 30, Pacific.
const trainer = "experiments.t64_quality.train_t64cs"

var safeName = regexp.MustCompile(`^[a-z][a-z0-9-]{0,47}$`)
var sourceSHA = regexp.MustCompile(`^[0-9a-f]{40}$`)
var digest = regexp.MustCompile(`^[0-9a-f]{64}$`)

type asset struct {
	Path        string `json:"path"`
	Destination string `json:"destination"`
	SHA256      string `json:"sha256"`
	Role        string `json:"role"`
}
type plan struct {
	Name            string   `json:"name"`
	Label           string   `json:"label"`
	Residuals       []string `json:"residuals"`
	Positions       int64    `json:"training_positions"`
	TrainSeconds    int64    `json:"train_seconds"`
	SetupSeconds    int64    `json:"setup_seconds"`
	TransferSeconds int64    `json:"transfer_seconds"`
	TeardownSeconds int64    `json:"teardown_seconds"`
	DiskGB          int64    `json:"disk_gb"`
	VolumeGB        int64    `json:"volume_gb"`
	DiskRate        USD      `json:"disk_usd_per_gb_month"`
	VolumeRate      USD      `json:"volume_usd_per_gb_month"`
	Egress          USD      `json:"egress_allowance_usd"`
	Fees            USD      `json:"fees_allowance_usd"`
	CostTerms       string   `json:"cost_terms_evidence"`
	TermsVerified   bool     `json:"cost_terms_verified"`
	Repo            string   `json:"repo"`
	Source          string   `json:"source_sha"`
	Image           string   `json:"image"`
	Assets          []asset  `json:"assets"`
	Args            []string `json:"trainer_args"`
	Kind            string   `json:"kind,omitempty"`
	GPUs            []string `json:"gpu_preferences,omitempty"`
	GPUCount        int      `json:"gpu_count,omitempty"` // GPUs on the one pod (default 1, max 8); rates and the reservation scale with it
	Command         []string `json:"command,omitempty"`
	ServeEngine     string   `json:"serve_engine,omitempty"`
	Model           string   `json:"hf_model,omitempty"`
	GGUFQuant       string   `json:"gguf_quant,omitempty"`
	MaxJob          USD      `json:"max_job_usd,omitempty"`
}

func loadPlan(file string) (p plan, err error) {
	f, err := os.Open(file)
	if err != nil {
		return p, err
	}
	defer func() { _ = f.Close() }()
	d := json.NewDecoder(io.LimitReader(f, 1<<20))
	d.DisallowUnknownFields()
	if err = d.Decode(&p); err != nil {
		return p, err
	}
	var extra any
	if d.Decode(&extra) != io.EOF {
		return p, errors.New("extra plan JSON")
	}
	return p, p.validate(false)
}
func (p plan) seconds() int64 {
	return p.TrainSeconds + p.SetupSeconds + p.TransferSeconds + p.TeardownSeconds
}
func (p plan) gpuN() int64 {
	if p.GPUCount <= 0 {
		return 1
	}
	return int64(p.GPUCount)
}

func (p plan) jobKind() string {
	if p.Kind == "" {
		return "train"
	}
	return p.Kind
}

var hfID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$`)

func (p plan) validate(pins bool) error {
	kind := p.jobKind()
	if p.GPUCount < 0 || p.GPUCount > 8 {
		return errors.New("gpu_count must be 1..8")
	}
	if kind != "train" && kind != "experiment" && kind != "serve" {
		return errors.New("kind must be train, experiment or serve")
	}
	if !safeName.MatchString(p.Name) || p.Label == "" || (kind == "train" && (p.Label != "UNCLEAN" || len(p.Residuals) == 0)) {
		return errors.New("invalid plan name/label/residual provenance")
	}
	if (kind == "train" && (p.Positions <= 0 || p.Positions > 100_000_000_000)) ||
		p.TrainSeconds < 1 || p.SetupSeconds < 1 || p.TransferSeconds < 1 ||
		p.TeardownSeconds < 60 || p.TeardownSeconds > 3600 ||
		p.seconds() > 24*3600 || p.TrainSeconds > 24*3600 ||
		p.SetupSeconds > 24*3600 || p.TransferSeconds > 24*3600 {
		return errors.New("invalid position/time envelope (24h maximum)")
	}
	if p.DiskGB < 10 || p.DiskGB > 4096 || p.VolumeGB < 0 || p.VolumeGB > 4096 ||
		(kind != "serve" && p.VolumeGB < 10) || (kind == "serve" && p.VolumeGB != 0) ||
		p.DiskRate <= 0 || p.DiskRate > 1_000_000 ||
		(p.VolumeGB > 0 && (p.VolumeRate <= 0 || p.VolumeRate > 1_000_000)) ||
		p.Egress < 0 || p.Egress > capUSD || p.Fees < 0 || p.Fees > capUSD ||
		p.MaxJob < 0 || p.MaxJob > capUSD || p.CostTerms == "" {
		return errors.New("invalid/missing all-in cost bounds or evidence")
	}
	if len(p.GPUs) > 32 {
		return errors.New("too many GPU preferences")
	}
	seenGPUs := map[string]bool{}
	for _, id := range p.GPUs {
		if id == "" || len(id) > 128 || seenGPUs[id] {
			return errors.New("empty/duplicate/oversize GPU id")
		}
		seenGPUs[id] = true
	}
	if len(p.Args) > 256 || len(p.Command) > 256 {
		return errors.New("too many command arguments")
	}
	for _, arg := range append(append([]string{}, p.Args...), p.Command...) {
		if strings.ContainsRune(arg, 0) || len(arg) > 8192 {
			return errors.New("NUL/oversized argument")
		}
	}
	if kind == "train" {
		if len(p.Command) != 0 || p.ServeEngine != "" || p.Model != "" {
			return errors.New("train cannot use experiment/serve options")
		}
		for _, arg := range p.Args {
			for _, key := range []string{"--data-dir", "--tokenizer", "--save-dir"} {
				if arg == key || strings.HasPrefix(arg, key+"=") {
					return fmt.Errorf("%s is pinned by t64pod", key)
				}
			}
		}
	} else if kind == "experiment" {
		if len(p.Command) == 0 || p.Command[0] == "" || len(p.Args) != 0 || p.ServeEngine != "" || p.Model != "" {
			return errors.New("experiment requires literal command argv, not trainer_args")
		}
	} else {
		if len(p.Command) != 0 || len(p.Args) != 0 || !hfID.MatchString(p.Model) {
			return errors.New("serve requires Hugging Face namespace/model and no trainer command")
		}
		upper := strings.ToUpper(p.Model)
		if p.ServeEngine == "vllm" {
			if !strings.Contains(upper, "AWQ") && !strings.Contains(upper, "GPTQ") {
				return errors.New("vLLM requires a published AWQ/GPTQ quant model id, never default BF16")
			}
		} else if p.ServeEngine == "llama" {
			if !strings.Contains(upper, "GGUF") || (p.GGUFQuant != "Q4_K_M" && p.GGUFQuant != "Q4_0" && p.GGUFQuant != "Q5_K_M" && p.GGUFQuant != "Q8_0") {
				return errors.New("llama server requires published GGUF repo and explicit quant (never default BF16)")
			}
		} else {
			return errors.New("serve_engine must be vllm or llama")
		}
	}
	if !pins {
		return nil
	}
	if kind == "serve" {
		if len(p.Assets) != 0 || p.Source != "" || p.Repo != "" {
			return errors.New("serve pulls published quant only, no source/assets")
		}
		if p.ServeEngine == "vllm" && !strings.HasPrefix(p.Image, "vllm/vllm-openai:v") {
			return errors.New("serve needs pinned official vLLM stock image")
		}
		if p.ServeEngine == "llama" && !strings.HasPrefix(p.Image, "ghcr.io/ggml-org/llama.cpp:server-cuda") {
			return errors.New("serve needs official CUDA llama.cpp server image")
		}
		return nil
	}
	if !sourceSHA.MatchString(p.Source) || !filepath.IsAbs(p.Repo) || !strings.HasPrefix(p.Image, "runpod/pytorch:") {
		return errors.New("launch requires full source SHA, absolute repo and stock PyTorch image")
	}
	seen := map[string]bool{}
	hasTokenizer, hasTrain := false, false
	for _, a := range p.Assets {
		d := a.Destination
		if path.Clean(d) != d || strings.HasPrefix(d, "/") || strings.ContainsAny(d, "\r\n\\") ||
			strings.HasPrefix(d, "../") || (!strings.HasPrefix(d, "data/") && !strings.HasPrefix(d, "tokenizer/")) ||
			seen[d] || !filepath.IsAbs(a.Path) || !digest.MatchString(a.SHA256) {
			return errors.New("invalid/duplicate asset path or missing SHA-256")
		}
		if a.Role != "train" && a.Role != "validation" && a.Role != "metadata" && a.Role != "tokenizer" {
			return errors.New("asset role must not be lockbox")
		}
		if a.Role == "train" {
			hasTrain = true
		}
		if d == "tokenizer/tokenizer.json" && a.Role == "tokenizer" {
			hasTokenizer = true
		}
		seen[d] = true
	}
	if kind == "train" && (!hasTrain || !hasTokenizer) {
		return errors.New("train missing training bins or tokenizer")
	}
	return nil
}
func hashFile(file string) (string, error) {
	f, err := os.Open(file)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
	h := sha256.New()
	if _, err = io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
func (p plan) verifyAssets() error {
	if err := p.validate(true); err != nil {
		return err
	}
	for _, a := range p.Assets {
		sha, err := hashFile(a.Path)
		if err != nil {
			return err
		}
		if sha != a.SHA256 {
			return fmt.Errorf("asset hash mismatch: %s", a.Destination)
		}
	}
	return nil
}
func pinPlan(p *plan) error {
	if p.jobKind() == "serve" {
		return p.validate(true)
	}
	if p.Source != "HEAD" && !sourceSHA.MatchString(p.Source) {
		return errors.New("pin source must be HEAD or a full commit SHA")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", "-C", p.Repo, "rev-parse", "--verify", p.Source+"^{commit}")
	b, err := cmd.Output()
	if err != nil {
		return errors.New("source commit unavailable")
	}
	p.Source = strings.TrimSpace(string(b))
	for i := range p.Assets {
		sha, err := hashFile(p.Assets[i].Path)
		if err != nil {
			return err
		}
		p.Assets[i].SHA256 = sha
	}
	return p.verifyAssets()
}

type measurement struct {
	GPU                string `json:"gpu"`
	PositionsPerSecond int64  `json:"training_positions_per_second"`
	Measured           bool   `json:"measured"`
	Evidence           string `json:"evidence"`
	Workload           string `json:"workload"`
}
type quote struct {
	Job                   string   `json:"arm"`
	GPU                   string   `json:"gpu"`
	DataCenter            string   `json:"data_center"`
	Hourly                USD      `json:"gpu_usd_per_hour"`
	PositionsPerSecond    int64    `json:"measured_training_positions_per_second"`
	Evidence              string   `json:"measurement_evidence"`
	DollarsPerBillion     USD      `json:"gpu_usd_per_billion_training_positions"`
	EstimatedTrainSeconds int64    `json:"estimated_train_seconds"`
	WallSeconds           int64    `json:"maximum_billed_seconds"`
	GPUCost               USD      `json:"gpu_max_usd"`
	StorageCost           USD      `json:"storage_max_usd"`
	Other                 USD      `json:"egress_fees_max_usd"`
	Maximum               USD      `json:"quoted_worst_case_usd"`
	Spent                 USD      `json:"historical_and_protected_spend_usd"`
	Remaining             USD      `json:"remaining_before_quote_usd"`
	Alarm                 bool     `json:"alarm_at_80"`
	Launchable            bool     `json:"pins_verified"`
	Notes                 []string `json:"notes"`
	measurements          []measurement
}

func withinCampaign(now time.Time, seconds int64) error {
	end, _ := time.Parse(time.RFC3339, cutoff)
	if !now.Add(time.Duration(seconds) * time.Second).Before(end) {
		return errors.New("job would run beyond the November 30 campaign cutoff")
	}
	return nil
}
