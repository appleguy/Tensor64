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
	"sort"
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
func (p plan) validate(pins bool) error {
	if !safeName.MatchString(p.Name) || p.Label != "UNCLEAN" || len(p.Residuals) == 0 {
		return errors.New("plan requires a short name, UNCLEAN label and residual list")
	}
	if p.Positions <= 0 || p.Positions > 100_000_000_000 || p.TrainSeconds < 1 || p.SetupSeconds < 1 || p.TransferSeconds < 1 || p.TeardownSeconds < 60 || p.seconds() > 24*3600 || p.TrainSeconds > 24*3600 || p.SetupSeconds > 24*3600 || p.TransferSeconds > 24*3600 || p.TeardownSeconds > 3600 {
		return errors.New("invalid positions/time envelope (maximum 24h total)")
	}
	if p.DiskGB < 10 || p.DiskGB > 4096 || p.VolumeGB < 10 || p.VolumeGB > 4096 || p.DiskRate <= 0 || p.VolumeRate <= 0 || p.DiskRate > 1_000_000 || p.VolumeRate > 1_000_000 || p.Egress > capUSD || p.Fees > capUSD || p.CostTerms == "" {
		return errors.New("invalid/missing all-in cost bounds and evidence")
	}
	if len(p.Args) > 256 {
		return errors.New("too many trainer arguments")
	}
	for _, arg := range p.Args {
		if strings.ContainsRune(arg, 0) {
			return errors.New("NUL in trainer argument")
		}
		for _, key := range []string{"--data-dir", "--tokenizer", "--save-dir"} {
			if arg == key || strings.HasPrefix(arg, key+"=") {
				return fmt.Errorf("%s is pinned by t64pod", key)
			}
		}
	}
	if !pins {
		return nil
	}
	if !sourceSHA.MatchString(p.Source) || !filepath.IsAbs(p.Repo) || !strings.HasPrefix(p.Image, "runpod/pytorch:") {
		return errors.New("launch requires a full source SHA, absolute repo and stock Runpod PyTorch image")
	}
	if len(p.Assets) == 0 {
		return errors.New("launch requires pinned tokenizer and data assets")
	}
	seen := map[string]bool{}
	hasTokenizer, hasTrain := false, false
	for _, a := range p.Assets {
		d := a.Destination
		if path.Clean(d) != d || strings.HasPrefix(d, "/") || strings.ContainsAny(d, "\r\n\\") || strings.HasPrefix(d, "../") || (!strings.HasPrefix(d, "data/") && !strings.HasPrefix(d, "tokenizer/")) || seen[d] || !filepath.IsAbs(a.Path) || !digest.MatchString(a.SHA256) {
			return errors.New("invalid/duplicate asset path or missing SHA-256")
		}
		if a.Role != "train" && a.Role != "validation" && a.Role != "metadata" && a.Role != "tokenizer" {
			return errors.New("asset role must be train, validation, metadata or tokenizer; lockbox is forbidden")
		}
		if a.Role == "train" {
			hasTrain = true
		}
		if d == "tokenizer/tokenizer.json" && a.Role == "tokenizer" {
			hasTokenizer = true
		}
		seen[d] = true
	}
	if !hasTrain || !hasTokenizer {
		return errors.New("missing training bins or tokenizer/tokenizer.json")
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
}

func makeQuote(p plan, catalog []gpu, measurements []measurement, spent USD) (quote, error) {
	q := quote{Job: p.Name, WallSeconds: p.seconds() + 60, Spent: spent, Remaining: capUSD - spent}
	var best *measurement
	var chosen *gpu
	dc := ""
	for i := range measurements {
		m := &measurements[i]
		if !m.Measured || m.PositionsPerSecond <= 0 || m.PositionsPerSecond > 100_000_000 || m.Evidence == "" || m.Workload == "" || (m.GPU != "NVIDIA GeForce RTX 4090" && !strings.HasPrefix(m.GPU, "NVIDIA H100")) {
			continue
		}
		for j := range catalog {
			g := &catalog[j]
			if g.ID != m.GPU || g.Price.Secure <= 0 || g.Price.Secure > 100_000_000 || g.Availability == "NONE" || g.Availability == "" {
				continue
			}
			dcs := []string{}
			for _, d := range g.DataCenters {
				if d.Availability != "NONE" && d.Availability != "" {
					dcs = append(dcs, d.ID)
				}
			}
			sort.Strings(dcs)
			if len(dcs) == 0 {
				continue
			}
			if best == nil || int64(g.Price.Secure)*best.PositionsPerSecond < int64(chosen.Price.Secure)*m.PositionsPerSecond {
				best = m
				chosen = g
				dc = dcs[0]
			}
		}
	}
	if best == nil {
		return q, errors.New("no available 4090/H100 with measured ladder throughput; projections cannot select a GPU")
	}
	q.GPU = chosen.ID
	q.DataCenter = dc
	q.Hourly = chosen.Price.Secure
	q.PositionsPerSecond = best.PositionsPerSecond
	q.Evidence = best.Evidence
	q.EstimatedTrainSeconds = (p.Positions + best.PositionsPerSecond - 1) / best.PositionsPerSecond
	if q.EstimatedTrainSeconds > p.TrainSeconds {
		return q, errors.New("measured training estimate exceeds train_seconds cap")
	}
	q.DollarsPerBillion = prorate(q.Hourly, 1, 1_000_000_000, 3600*best.PositionsPerSecond)
	q.GPUCost = prorate(q.Hourly, 1, q.WallSeconds, 3600)
	// Bill storage in whole hours, plus one rounding hour. No stopped resources are retained.
	hours := (q.WallSeconds+3599)/3600 + 1
	q.StorageCost = prorate(p.DiskRate, p.DiskGB, hours, 720) + prorate(p.VolumeRate, p.VolumeGB, hours, 720)
	q.Other = p.Egress + p.Fees
	q.Maximum = q.GPUCost + q.StorageCost + q.Other
	q.Alarm = spent+q.Maximum >= alarmUSD
	q.Notes = []string{"Catalog quote is not a capacity reservation or provider-enforced lifetime.", "L255 ladder throughput is a cost proxy, not a measured G2-B throughput result.", "Storage rates, egress and fees are declared bounds; verify account terms before a paid run.", "No pod or volume created by quote."}
	return q, nil
}
func withinCampaign(now time.Time, seconds int64) error {
	end, _ := time.Parse(time.RFC3339, cutoff)
	if !now.Add(time.Duration(seconds) * time.Second).Before(end) {
		return errors.New("job would run beyond the November 30 campaign cutoff")
	}
	return nil
}
