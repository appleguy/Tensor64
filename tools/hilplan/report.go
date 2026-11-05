package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
)

type contrast struct {
	Block     int     `json:"block"`
	Positions []int   `json:"positions"`
	Delta     float64 `json:"b_minus_a"`
}
type verdict struct {
	Status      string         `json:"status"`
	Residuals   []string       `json:"residuals"`
	Contrasts   []contrast     `json:"contrasts,omitempty"`
	BlockDeltas []float64      `json:"block_deltas,omitempty"`
	Excluded    []int          `json:"excluded_blocks,omitempty"`
	Mean        *float64       `json:"mean_delta,omitempty"`
	CI          []float64      `json:"ci95,omitempty"`
	Method      string         `json:"confidence_method,omitempty"`
	Nightly     map[string]any `json:"nightly,omitempty"`
}

func report(dir string, post bool, out io.Writer) (int, error) {
	dir, err := filepath.Abs(dir)
	if err != nil {
		return 2, err
	}
	b, err := os.ReadFile(filepath.Join(dir, "run.json"))
	if err != nil {
		return 2, err
	}
	var r result
	if err = json.Unmarshal(b, &r); err != nil {
		return 2, err
	}
	if r.Schema != "t64.hilplan-run.v1" || r.Transport != "mock" {
		return 2, errors.New("unknown run bundle")
	}
	v := verdict{Status: r.State, Residuals: r.Residuals}
	code := 0
	if r.State == "complete" {
		for _, o := range r.Observations {
			b, e := os.ReadFile(filepath.Join(dir, o.Capture))
			if e != nil {
				v.Status = "partial"
				break
			}
			h := sha256.Sum256(b)
			if fmt.Sprintf("%x", h) != o.SHA {
				v.Status = "partial"
				break
			}
		}
		for _, stage := range []string{"pre", "post"} {
			if _, e := os.Stat(filepath.Join(dir, "sim_"+stage+".json")); e != nil {
				v.Status = "partial"
			}
		}
		if v.Status == "complete" && len(r.Observations) != sumSequence(r.Sequence) {
			v.Status = "partial"
		}
		if v.Status == "complete" && r.Nightly != nil {
			v.Status, v.Nightly = nightlyVerdict(r.Nightly)
		} else if v.Status == "complete" && len(r.Manifest.Arms) == 2 {
			scorePairs(&v, r)
		} else if v.Status == "complete" {
			v.Status = "unscored"
		}
	}
	switch v.Status {
	case "partial":
		code = 7
	case "skipped":
		code = 3
	case "failed", "drift":
		code = 1
	case "insufficient_baseline", "unscored":
		code = 9
	}
	verdictBytes, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return 2, err
	}
	if err = os.WriteFile(filepath.Join(dir, "verdict.json"), append(verdictBytes, '\n'), 0600); err != nil {
		return 2, err
	}
	files := []string{"manifest.json", "run.json", "sim_pre.json", "sim_post.json", "verdict.json"}
	for _, o := range r.Observations {
		files = append(files, o.Capture)
	}
	var index strings.Builder
	fmt.Fprintf(&index, "# HIL result %s\n\nStatus: %s; transport: MOCK; UNCLEAN.\n\nPrivate bundle: `%s`\n\n", r.RunID, v.Status, dir)
	for _, res := range v.Residuals {
		fmt.Fprintf(&index, "- %s\n", res)
	}
	index.WriteString("\n## Bundle SHA-256\n\n")
	for _, name := range files {
		path := filepath.Join(dir, name)
		f, e := os.Open(path)
		if e != nil {
			fmt.Fprintf(&index, "- `%s`: missing\n", name)
			continue
		}
		h := sha256.New()
		_, e = io.Copy(h, f)
		ce := f.Close()
		if e != nil {
			return 2, e
		}
		if ce != nil {
			return 2, ce
		}
		fmt.Fprintf(&index, "- `%s`: `%x`\n", name, h.Sum(nil))
	}
	indexPath := filepath.Join(dir, "index.md")
	if err = os.WriteFile(indexPath, []byte(index.String()), 0600); err != nil {
		return 2, err
	}
	exception := r.Nightly != nil && (v.Status == "drift" || v.Status == "failed" || v.Status == "partial")
	if r.Nightly != nil && !exception {
		return code, nil
	}
	if r.Issue == "" {
		if post {
			return 8, errors.New("attachment pending: run has no --issue")
		}
		fmt.Fprintln(out, "attachment pending: run has no --issue")
		return code, nil
	}
	key := "hil-result-" + r.RunID
	args := []string{"issue", "document:put", r.Issue, key, "--title", "HIL result", "--body-file", indexPath}
	cmd := []string{"pc"}
	cmd = append(cmd, args...)
	// Healthy and unscored nightlies are silent; failures produce one exception comment.
	fmt.Fprintln(out, shellCommand(cmd))
	if post {
		marker := filepath.Join(dir, ".exception-posted")
		if exception {
			if _, e := os.Stat(marker); e == nil {
				return code, nil
			} else if !errors.Is(e, os.ErrNotExist) {
				return 8, e
			}
		}
		c := exec.Command("pc", args...)
		c.Stdout = out
		c.Stderr = out
		if err = c.Run(); err != nil {
			return 8, fmt.Errorf("attachment pending (original status %s): %w", v.Status, err)
		}
		if exception {
			c = exec.Command("pc", "issue", "comment", r.Issue, "--body", fmt.Sprintf("HIL nightly exception: %s %s; see %s.", r.RunID, v.Status, key))
			c.Stdout = out
			c.Stderr = out
			if err = c.Run(); err != nil {
				return 8, fmt.Errorf("exception comment pending: %w", err)
			}
			if err = os.WriteFile(marker, []byte(v.Status+"\n"), 0600); err != nil {
				return 8, fmt.Errorf("recording exception receipt: %w", err)
			}
		}
	}
	return code, nil
}
func shellCommand(args []string) string {
	q := make([]string, len(args))
	for i, a := range args {
		q[i] = "'" + strings.ReplaceAll(a, "'", "'\\''") + "'"
	}
	return strings.Join(q, " ")
}
func sumSequence(seq [][]string) int {
	n := 0
	for _, s := range seq {
		n += len(s)
	}
	return n
}
func scorePairs(v *verdict, r result) {
	a, b := r.Manifest.Arms[0].ID, r.Manifest.Arms[1].ID
	v.Method = "two-sided 95% Student-t on independent block mean contrasts"
	for i, order := range r.Sequence {
		obs := map[int]observation{}
		for _, o := range r.Observations {
			if o.Block == i+1 {
				obs[o.Position] = o
			}
		}
		var ds []float64
		complete := true
		for p := 0; p < len(order)-1; p++ {
			if order[p] == order[p+1] {
				continue
			}
			x, okx := obs[p+1]
			y, oky := obs[p+2]
			if !okx || !oky || x.Warmup || y.Warmup {
				complete = false
				continue
			}
			d := 0.0
			if x.Arm == a && y.Arm == b {
				d = y.Value - x.Value
			} else if x.Arm == b && y.Arm == a {
				d = x.Value - y.Value
			} else {
				complete = false
				continue
			}
			ds = append(ds, d)
			v.Contrasts = append(v.Contrasts, contrast{Block: i + 1, Positions: []int{p + 1, p + 2}, Delta: d})
		}
		if !complete || len(ds) == 0 {
			v.Excluded = append(v.Excluded, i+1)
			continue
		}
		var s float64
		for _, d := range ds {
			s += d
		}
		v.BlockDeltas = append(v.BlockDeltas, s/float64(len(ds)))
	}
	n := len(v.BlockDeltas)
	if n == 0 {
		v.Status = "unscored"
		return
	}
	var mean float64
	for _, d := range v.BlockDeltas {
		mean += d
	}
	mean /= float64(n)
	v.Mean = &mean
	if n < 2 {
		v.Status = "unscored"
		return
	}
	var ss float64
	for _, d := range v.BlockDeltas {
		ss += (d - mean) * (d - mean)
	}
	margin := studentCritical(n-1) * math.Sqrt(ss/float64(n-1)) / math.Sqrt(float64(n))
	v.CI = []float64{mean - margin, mean + margin}
	v.Status = "unscored"
}

// Invert the Student-t CDF using the regularized incomplete beta function.
func studentCritical(df int) float64 {
	lo, hi := 0.0, 1000.0
	for i := 0; i < 80; i++ {
		m := (lo + hi) / 2
		x := float64(df) / (float64(df) + m*m)
		tail := 0.5 * betaRegularized(x, float64(df)/2, 0.5)
		if tail > 0.025 {
			lo = m
		} else {
			hi = m
		}
	}
	return (lo + hi) / 2
}
func betaRegularized(x, a, b float64) float64 {
	if x <= 0 {
		return 0
	}
	if x >= 1 {
		return 1
	}
	la, _ := math.Lgamma(a)
	lb, _ := math.Lgamma(b)
	lab, _ := math.Lgamma(a + b)
	front := math.Exp(lab - la - lb + a*math.Log(x) + b*math.Log1p(-x))
	if x < (a+1)/(a+b+2) {
		return front * betaCF(x, a, b) / a
	}
	return 1 - front*betaCF(1-x, b, a)/b
}
func betaCF(x, a, b float64) float64 {
	const tiny = 1e-300
	qab := a + b
	qap := a + 1
	qam := a - 1
	c := 1.0
	d := 1 - qab*x/qap
	if math.Abs(d) < tiny {
		d = tiny
	}
	d = 1 / d
	h := d
	for m := 1; m <= 200; m++ {
		mf := float64(m)
		aa := mf * (b - mf) * x / ((qam + 2*mf) * (a + 2*mf))
		d = 1 + aa*d
		if math.Abs(d) < tiny {
			d = tiny
		}
		c = 1 + aa/c
		if math.Abs(c) < tiny {
			c = tiny
		}
		d = 1 / d
		h *= d * c
		aa = -(a + mf) * (qab + mf) * x / ((a + 2*mf) * (qap + 2*mf))
		d = 1 + aa*d
		if math.Abs(d) < tiny {
			d = tiny
		}
		c = 1 + aa/c
		if math.Abs(c) < tiny {
			c = tiny
		}
		d = 1 / d
		delta := d * c
		h *= delta
		if math.Abs(delta-1) < 3e-14 {
			break
		}
	}
	return h
}
func median(v []float64) float64 {
	c := append([]float64(nil), v...)
	sort.Float64s(c)
	n := len(c)
	if n%2 == 1 {
		return c[n/2]
	}
	return (c[n/2-1] + c[n/2]) / 2
}
func nightlyVerdict(n *nightlyInput) (string, map[string]any) {
	d := map[string]any{"kind": "synthetic_mock", "token_baseline_count": len(n.BaselineToken), "pi_baseline_count": len(n.BaselinePI)}
	for _, v := range [][]float64{n.TokenMS, n.PIRate, n.BaselineToken, n.BaselinePI} {
		for _, x := range v {
			if x <= 0 || math.IsNaN(x) || math.IsInf(x, 0) {
				d["reason"] = "invalid metric"
				return "failed", d
			}
		}
	}
	if len(n.TokenMS) != 3 || len(n.PIRate) != 3 {
		d["reason"] = "three samples required"
		return "failed", d
	}
	if len(n.BaselineToken) < 7 || len(n.BaselinePI) < 7 {
		return "insufficient_baseline", d
	}
	if len(n.BaselineToken) > 14 || len(n.BaselinePI) > 14 {
		d["reason"] = "at most 14 preceding nights"
		return "failed", d
	}
	t, p := median(n.TokenMS), median(n.PIRate)
	bt, bp := median(n.BaselineToken), median(n.BaselinePI)
	dt, dp := t/bt-1, p/bp-1
	d["token_median"] = t
	d["pi_median"] = p
	d["token_baseline"] = bt
	d["pi_baseline"] = bp
	d["token_deviation"] = dt
	d["pi_deviation"] = dp
	if dt > 0.05 || dp < -0.05 {
		return "drift", d
	}
	return "healthy", d
}
