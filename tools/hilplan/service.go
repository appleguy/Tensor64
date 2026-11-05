package main

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

//go:embed schema_v1.json
var schemaV1 []byte

type arm struct {
	ID          string   `json:"id"`
	ROM         artifact `json:"rom"`
	Layout      artifact `json:"layout"`
	Config      artifact `json:"config"`
	Repetitions int      `json:"repetitions"`
	Warmup      int      `json:"warmup_discards"`
}
type serviceManifest struct {
	Schema   string `json:"schema"`
	RunID    string `json:"run_id"`
	Ticket   string `json:"admission_ticket_id"`
	Arms     []arm  `json:"arms"`
	Sequence struct {
		Kind   string   `json:"kind"`
		Blocks int      `json:"blocks"`
		Order  []string `json:"order"`
		Seed   int64    `json:"seed"`
	} `json:"sequence"`
	Metric struct {
		Name      string `json:"name"`
		Unit      string `json:"unit"`
		Direction string `json:"direction"`
	} `json:"primary_metric"`
	Capture struct {
		Regions []json.RawMessage `json:"sram_regions"`
		Pre     bool              `json:"sim_pre"`
		Post    bool              `json:"sim_post"`
	} `json:"capture_plan"`
}
type mockInput struct {
	Values  []float64     `json:"values"`
	FailAt  int           `json:"fail_at"`
	Nightly *nightlyInput `json:"nightly"`
}
type nightlyInput struct {
	TokenMS       []float64 `json:"ms_per_token"`
	PIRate        []float64 `json:"pi_bytes_per_second"`
	BaselineToken []float64 `json:"baseline_ms_per_token"`
	BaselinePI    []float64 `json:"baseline_pi_bytes_per_second"`
}
type observation struct {
	Block    int       `json:"block"`
	Position int       `json:"position"`
	Arm      string    `json:"arm"`
	Warmup   bool      `json:"warmup"`
	Value    float64   `json:"value"`
	Start    time.Time `json:"host_start"`
	End      time.Time `json:"host_end"`
	Capture  string    `json:"capture"`
	SHA      string    `json:"capture_sha256"`
}
type result struct {
	Schema         string          `json:"schema"`
	RunID          string          `json:"run_id"`
	State          string          `json:"state"`
	Error          string          `json:"error,omitempty"`
	Issue          string          `json:"issue,omitempty"`
	Transport      string          `json:"transport"`
	SourceRevision string          `json:"source_revision"`
	Residuals      []string        `json:"residuals"`
	Sequence       [][]string      `json:"expanded_sequence"`
	Permutation    string          `json:"permutation"`
	Manifest       serviceManifest `json:"manifest"`
	Observations   []observation   `json:"observations"`
	Acquired       time.Time       `json:"acquired_at,omitempty"`
	Released       time.Time       `json:"released_at,omitempty"`
	LockPath       string          `json:"lock_path,omitempty"`
	Host           string          `json:"host,omitempty"`
	PID            int             `json:"pid,omitempty"`
	Reservation    *reservation    `json:"reservation,omitempty"`
	Nightly        *nightlyInput   `json:"nightly,omitempty"`
}

type transport interface {
	Sim(string, string) error
	Execute(int, string, string) (float64, error)
}
type mockTransport struct{ input mockInput }

func (m mockTransport) Sim(stage, dir string) error {
	return os.WriteFile(filepath.Join(dir, "sim_"+stage+".json"), []byte(`{"kind":"SIM","transport":"mock"}`+"\n"), 0600)
}
func (m mockTransport) Execute(n int, id, path string) (float64, error) {
	if m.input.FailAt == n {
		return 0, fmt.Errorf("mock failure at execution %d", n)
	}
	if n > len(m.input.Values) {
		return 0, fmt.Errorf("mock value missing at execution %d", n)
	}
	v := m.input.Values[n-1]
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return 0, errors.New("non-finite mock metric")
	}
	b, _ := json.Marshal(map[string]any{"kind": "MOCK", "arm": id, "value": v})
	return v, os.WriteFile(path, append(b, '\n'), 0600)
}

func serviceCLI(args []string, out, errout io.Writer) int {
	fail := func(code int, err error) int { fmt.Fprintf(errout, "hilplan: %v\n", err); return code }
	if len(args) < 2 {
		return fail(exitUsage, errors.New("usage: hilplan run MANIFEST --mock FIXTURE [--out DIR] [--issue ID] | report RUN_DIR [--post]"))
	}
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	fs.SetOutput(errout)
	if args[0] == "report" {
		post := fs.Bool("post", false, "execute pc attachment")
		if err := fs.Parse(args[2:]); err != nil || len(fs.Args()) != 0 {
			return exitUsage
		}
		code, err := report(args[1], *post, out)
		if err != nil {
			return fail(code, err)
		}
		return code
	}
	mock := fs.String("mock", "", "mock fixture JSON (required)")
	dest := fs.String("out", "", "new run directory")
	issue := fs.String("issue", "", "Paperclip issue ID")
	if err := fs.Parse(args[2:]); err != nil || len(fs.Args()) != 0 {
		return exitUsage
	}
	if *mock == "" {
		return fail(exitUsage, errors.New("live transport disabled; --mock fixture is required"))
	}
	code, err := execute(args[1], *mock, *dest, *issue, out)
	if err != nil {
		return fail(code, err)
	}
	return code
}

func validateV1(data []byte, base string) (serviceManifest, [][]string, int, error) {
	var m serviceManifest
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
	if err != nil {
		return m, nil, 2, err
	}
	c := jsonschema.NewCompiler()
	c.AssertFormat()
	for url, b := range map[string][]byte{"https://tensor64.local/schemas/hil_manifest_v1.schema.json": schemaV1, "https://tensor64.local/schemas/hil_manifest_v0.schema.json": schemaBytes} {
		d, e := jsonschema.UnmarshalJSON(bytes.NewReader(b))
		if e != nil {
			return m, nil, 2, e
		}
		if e = c.AddResource(url, d); e != nil {
			return m, nil, 2, e
		}
	}
	s, err := c.Compile("https://tensor64.local/schemas/hil_manifest_v1.schema.json")
	if err != nil {
		return m, nil, 2, err
	}
	if err = s.Validate(doc); err != nil {
		return m, nil, 2, fmt.Errorf("manifest schema: %w", err)
	}
	if err = json.Unmarshal(data, &m); err != nil || m.Schema != "t64.hilplan-manifest.v1" {
		return m, nil, 2, errors.New("run requires a v1 manifest")
	}
	if m.RunID != m.Ticket {
		return m, nil, 4, errors.New("ticket does not identify run")
	}
	ids := map[string]arm{}
	counts := map[string]int{}
	for _, a := range m.Arms {
		if _, ok := ids[a.ID]; ok || a.Warmup >= a.Repetitions {
			return m, nil, 2, errors.New("duplicate arm or exhausted warmup")
		}
		ids[a.ID] = a
		for _, input := range []artifact{a.ROM, a.Layout, a.Config} {
			p := input.Path
			if !filepath.IsAbs(p) {
				p = filepath.Join(base, p)
			}
			f, e := os.Open(p)
			if e != nil {
				if errors.Is(e, os.ErrNotExist) {
					return m, nil, 5, e
				}
				return m, nil, 2, e
			}
			info, e := f.Stat()
			if e != nil || !info.Mode().IsRegular() {
				f.Close()
				return m, nil, 2, fmt.Errorf("not a regular file: %s", p)
			}
			h := sha256.New()
			_, e = io.Copy(h, f)
			ce := f.Close()
			if e != nil {
				return m, nil, 2, e
			}
			if ce != nil {
				return m, nil, 2, ce
			}
			if !strings.EqualFold(fmt.Sprintf("%x", h.Sum(nil)), input.SHA256) {
				return m, nil, 6, fmt.Errorf("SHA-256 mismatch: %s", p)
			}
		}
	}
	o := m.Sequence.Order
	switch m.Sequence.Kind {
	case "ABA":
		if len(ids) != 2 || len(o) != 3 || o[0] != o[2] || o[0] == o[1] {
			return m, nil, 2, errors.New("invalid ABA order")
		}
	case "ABBA":
		if len(ids) != 2 || len(o) != 4 || o[0] != o[3] || o[1] != o[2] || o[0] == o[1] {
			return m, nil, 2, errors.New("invalid ABBA order")
		}
	case "single":
		if len(ids) != 1 || len(o) != 1 {
			return m, nil, 2, errors.New("invalid single order")
		}
	case "interleaved":
		if len(ids) != 2 {
			return m, nil, 2, errors.New("interleaved supports two arms; reference for n-way is not in v1 schema")
		}
	}
	for _, id := range o {
		if _, ok := ids[id]; !ok {
			return m, nil, 2, fmt.Errorf("unknown arm %s", id)
		}
		counts[id] += m.Sequence.Blocks
	}
	for id, a := range ids {
		if counts[id] != a.Repetitions {
			return m, nil, 2, fmt.Errorf("arm %s repetition count mismatch", id)
		}
	}
	rng := rand.New(rand.NewSource(m.Sequence.Seed))
	seq := make([][]string, m.Sequence.Blocks)
	for i := range seq {
		seq[i] = append([]string(nil), o...)
		if m.Sequence.Kind == "interleaved" {
			rng.Shuffle(len(o), func(a, b int) { seq[i][a], seq[i][b] = seq[i][b], seq[i][a] })
		}
	}
	return m, seq, 0, nil
}

func execute(manifestPath, fixturePath, dest, issue string, out io.Writer) (int, error) {
	data, err := os.ReadFile(manifestPath)
	if err != nil {
		return 2, err
	}
	base, err := filepath.Abs(filepath.Dir(manifestPath))
	if err != nil {
		return 2, err
	}
	m, seq, code, err := validateV1(data, base)
	if err != nil {
		return code, err
	}
	b, err := os.ReadFile(fixturePath)
	if err != nil {
		return 2, err
	}
	var fi mockInput
	if err = json.Unmarshal(b, &fi); err != nil {
		return 2, err
	}
	if issue != "" && !regexp.MustCompile(`^[A-Za-z0-9._-]+$`).MatchString(issue) {
		return 2, errors.New("invalid issue ID")
	}
	if dest == "" {
		dest = filepath.Join("/Volumes/NVM/Tensor64-Private/working/hil", m.RunID)
	}
	dest, err = filepath.Abs(dest)
	if err != nil {
		return 2, err
	}
	if err = os.MkdirAll(filepath.Dir(dest), 0700); err != nil {
		return 2, err
	}
	if err = os.Mkdir(dest, 0700); err != nil {
		return 2, err
	}
	rev := "unavailable"
	if v, e := exec.Command("git", "rev-parse", "HEAD").Output(); e == nil {
		rev = strings.TrimSpace(string(v))
	}
	r := result{Schema: "t64.hilplan-run.v1", RunID: m.RunID, State: "partial", Issue: issue, Transport: "mock", SourceRevision: rev, Residuals: []string{"UNCLEAN: synthetic mock only; no physical measurements or ROM readback", "No G1 result", "Statistical CI is nominal; block independence is assumed"}, Sequence: seq, Permutation: "fixed", Manifest: m, Nightly: fi.Nightly}
	if m.Sequence.Kind == "interleaved" {
		r.Permutation = "Go math/rand NewSource Shuffle; frozen sequence authoritative"
	}
	if err = os.WriteFile(filepath.Join(dest, "manifest.json"), data, 0600); err != nil {
		return 2, err
	}
	if err = saveResult(dest, &r); err != nil {
		return 2, err
	}
	lock := os.Getenv("T64_SC64_LOCK_PATH")
	reserve := os.Getenv("T64_SC64_RESERVATION_DIR")
	if lock == "" || reserve == "" || lock == "/tmp/tensor64-sc64-supervisor.lock" {
		r.Error = "mock execution requires explicit fixture lock and reservation paths"
		_ = saveResult(dest, &r)
		return 2, errors.New(r.Error)
	}
	if err = checkLock(lock); err != nil {
		r.State = "skipped"
		r.Error = err.Error()
		_ = saveResult(dest, &r)
		return 3, err
	}
	code, err = checkReservations(reserve, m.Ticket, time.Now())
	if err != nil {
		r.State = "skipped"
		r.Error = err.Error()
		_ = saveResult(dest, &r)
		return code, err
	}
	t := mockTransport{fi}
	if err = t.Sim("pre", dest); err != nil {
		r.Error = err.Error()
		_ = saveResult(dest, &r)
		return 7, err
	}
	f, err := os.OpenFile(lock, os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		r.State = "skipped"
		r.Error = err.Error()
		_ = saveResult(dest, &r)
		return 3, err
	}
	defer f.Close()
	if err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		r.State = "skipped"
		r.Error = err.Error()
		_ = saveResult(dest, &r)
		return 3, fmt.Errorf("console busy: %w", err)
	}
	r.Acquired = time.Now().UTC()
	r.LockPath = lock
	r.Host, _ = os.Hostname()
	r.PID = os.Getpid()
	if b, e := os.ReadFile(filepath.Join(reserve, m.Ticket+".json")); e == nil {
		var receipt reservation
		if json.Unmarshal(b, &receipt) == nil {
			r.Reservation = &receipt
		}
	}
	defer func() {
		if !r.Released.IsZero() {
			return
		}
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		r.Released = time.Now().UTC()
		_ = saveResult(dest, &r)
	}()
	if info, e := f.Stat(); e == nil && info.Size() > 0 {
		fmt.Fprintln(out, "hilplan: stale lock metadata detected; kernel lock was free; metadata left untouched")
	}
	if code, err = checkReservations(reserve, m.Ticket, time.Now()); err != nil {
		r.State = "skipped"
		r.Error = err.Error()
		return code, err
	}
	seen := map[string]int{}
	n := 0
	for bi, block := range seq {
		for pos, id := range block {
			if code, err = checkReservations(reserve, m.Ticket, time.Now()); err != nil {
				r.Error = err.Error()
				return 7, err
			}
			n++
			seen[id]++
			warm := false
			for _, a := range m.Arms {
				if a.ID == id {
					warm = seen[id] <= a.Warmup
				}
			}
			name := fmt.Sprintf("capture-%03d.json", n)
			start := time.Now().UTC()
			value, e := t.Execute(n, id, filepath.Join(dest, name))
			end := time.Now().UTC()
			if e != nil {
				r.Error = e.Error()
				return 7, e
			}
			capture, e := os.ReadFile(filepath.Join(dest, name))
			if e != nil {
				r.Error = e.Error()
				return 7, e
			}
			hash := sha256.Sum256(capture)
			r.Observations = append(r.Observations, observation{Block: bi + 1, Position: pos + 1, Arm: id, Warmup: warm, Value: value, Start: start, End: end, Capture: name, SHA: fmt.Sprintf("%x", hash)})
			if e = saveResult(dest, &r); e != nil {
				return 7, e
			}
		}
	}
	if err = syscall.Flock(int(f.Fd()), syscall.LOCK_UN); err != nil {
		r.Error = err.Error()
		return 7, err
	}
	r.Released = time.Now().UTC()
	if err = t.Sim("post", dest); err != nil {
		r.Error = err.Error()
		_ = saveResult(dest, &r)
		return 7, err
	}
	r.State = "complete"
	if err = saveResult(dest, &r); err != nil {
		return 7, err
	}
	fmt.Fprintln(out, dest)
	return 0, nil
}
func saveResult(dir string, r *result) error {
	b, e := json.MarshalIndent(r, "", "  ")
	if e != nil {
		return e
	}
	tmp := filepath.Join(dir, ".run.json.tmp")
	if e = os.WriteFile(tmp, append(b, '\n'), 0600); e != nil {
		return e
	}
	return os.Rename(tmp, filepath.Join(dir, "run.json"))
}
