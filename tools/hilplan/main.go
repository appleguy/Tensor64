package main

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

//go:embed schema.json
var schemaBytes []byte

const (
	exitUsage     = 2
	exitBusy      = 3
	exitAdmission = 4
	exitMissing   = 5
	exitHash      = 6
)

type artifact struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}
type timingRecord struct {
	Repetition int       `json:"repetition"`
	HostStart  time.Time `json:"host_start"`
	HostEnd    time.Time `json:"host_end"`
}
type manifest struct {
	RunID       string     `json:"run_id"`
	Ticket      string     `json:"admission_ticket_id"`
	ROM         artifact   `json:"rom"`
	Layout      artifact   `json:"layout"`
	Artifacts   []artifact `json:"artifacts"`
	Repetitions int        `json:"repetitions"`
	Timing      struct {
		Records []timingRecord `json:"records"`
	} `json:"timing"`
	Receipt *struct {
		Who        string    `json:"reservation_who"`
		AcquiredAt time.Time `json:"acquired_at"`
		ReleasedAt time.Time `json:"released_at"`
		Created    float64   `json:"reservation_created"`
		Expires    float64   `json:"reservation_expires"`
	} `json:"admission_receipt"`
}
type reservation struct {
	Who     string  `json:"who"`
	Created float64 `json:"created"`
	Expires float64 `json:"expires"`
}

func main() { os.Exit(run(os.Args[1:], os.Stdout, os.Stderr)) }

func run(args []string, out, errout io.Writer) int {
	fail := func(code int, err error) int { fmt.Fprintf(errout, "hilplan: %v\n", err); return code }
	if len(args) > 0 && (args[0] == "run" || args[0] == "report") {
		return serviceCLI(args, out, errout)
	}
	if len(args) != 2 || args[0] != "dry-run" {
		return fail(exitUsage, errors.New("usage: hilplan dry-run MANIFEST.json"))
	}
	data, err := os.ReadFile(args[1])
	if err != nil {
		return fail(exitUsage, err)
	}
	doc, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
	if err != nil {
		return fail(exitUsage, err)
	}
	schDoc, err := jsonschema.UnmarshalJSON(bytes.NewReader(schemaBytes))
	if err != nil {
		return fail(exitUsage, err)
	}
	c := jsonschema.NewCompiler()
	c.AssertFormat()
	const schemaURL = "https://tensor64.local/schemas/hil_manifest_v0.schema.json"
	if err = c.AddResource(schemaURL, schDoc); err != nil {
		return fail(exitUsage, err)
	}
	sch, err := c.Compile(schemaURL)
	if err != nil {
		return fail(exitUsage, err)
	}
	if err = sch.Validate(doc); err != nil {
		return fail(exitUsage, fmt.Errorf("manifest schema: %w", err))
	}
	var m manifest
	if err = json.Unmarshal(data, &m); err != nil {
		return fail(exitUsage, err)
	}
	seen := map[int]bool{}
	for _, rec := range m.Timing.Records {
		if rec.Repetition > m.Repetitions || seen[rec.Repetition] || !rec.HostEnd.After(rec.HostStart) {
			return fail(exitUsage, errors.New("timing records must have distinct in-range repetitions and increasing host times"))
		}
		seen[rec.Repetition] = true
	}
	if r := m.Receipt; r != nil && (r.Who != m.RunID || !r.ReleasedAt.After(r.AcquiredAt) || r.Expires <= r.Created) {
		return fail(exitUsage, errors.New("admission receipt must identify the run and have ordered lock and reservation times"))
	}
	lock := os.Getenv("T64_SC64_LOCK_PATH")
	if lock == "" {
		lock = "/tmp/tensor64-sc64-supervisor.lock"
	}
	reserve := os.Getenv("T64_SC64_RESERVATION_DIR")
	if reserve == "" {
		reserve = lock + ".reservations"
	}
	if err = checkLock(lock); err != nil {
		return fail(exitBusy, err)
	}
	if m.Ticket != m.RunID {
		return fail(exitAdmission, errors.New("ticket does not identify this run"))
	}
	code, err := checkReservations(reserve, m.Ticket, time.Now())
	if err != nil {
		return fail(code, err)
	}
	base, err := filepath.Abs(filepath.Dir(args[1]))
	if err != nil {
		return fail(exitUsage, err)
	}
	all := append([]artifact{m.ROM, m.Layout}, m.Artifacts...)
	for _, a := range all {
		path := a.Path
		if !filepath.IsAbs(path) {
			path = filepath.Join(base, path)
		}
		f, err := os.Open(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				return fail(exitMissing, fmt.Errorf("artifact %s: %w", path, err))
			}
			return fail(exitUsage, fmt.Errorf("artifact %s: %w", path, err))
		}
		info, err := f.Stat()
		if err != nil || !info.Mode().IsRegular() {
			f.Close()
			return fail(exitUsage, fmt.Errorf("artifact %s is not a readable regular file", path))
		}
		h := sha256.New()
		_, err = io.Copy(h, f)
		closeErr := f.Close()
		if err != nil {
			return fail(exitUsage, err)
		}
		if closeErr != nil {
			return fail(exitUsage, closeErr)
		}
		if !strings.EqualFold(fmt.Sprintf("%x", h.Sum(nil)), a.SHA256) {
			return fail(exitHash, fmt.Errorf("SHA-256 mismatch: %s", path))
		}
	}
	fmt.Fprintln(out, "hilplan: checks passed; console state is a point-in-time observation")
	return 0
}

// Never create, truncate or write the lock. A shared non-blocking flock detects
// the exclusive flock used by sc64_lock.py, even when metadata is stale or empty.
func checkLock(path string) error {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("cannot inspect console lock: %w", err)
	}
	defer f.Close()
	if err = syscall.Flock(int(f.Fd()), syscall.LOCK_SH|syscall.LOCK_NB); err != nil {
		return fmt.Errorf("console locked or lock cannot be inspected: %w", err)
	}
	return syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
}

func checkReservations(dir, ticket string, now time.Time) (int, error) {
	entries, err := os.ReadDir(dir)
	if errors.Is(err, os.ErrNotExist) {
		return exitAdmission, errors.New("no reservation admission")
	}
	if err != nil {
		return exitBusy, fmt.Errorf("cannot inspect reservations: %w", err)
	}
	var own *reservation
	var live []reservation
	for _, entry := range entries {
		if !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			return exitBusy, fmt.Errorf("cannot inspect reservation: %w", err)
		}
		var r reservation
		if json.Unmarshal(b, &r) != nil || r.Who == "" || r.Created <= 0 || r.Expires <= r.Created || entry.Name() != r.Who+".json" {
			return exitBusy, fmt.Errorf("invalid reservation %s", entry.Name())
		}
		if r.Expires <= float64(now.UnixNano())/1e9 {
			continue
		}
		live = append(live, r)
		if r.Who == ticket {
			copy := r
			own = &copy
		}
	}
	if own == nil {
		return exitAdmission, errors.New("no live reservation for this run")
	}
	for _, r := range live {
		if r.Who != own.Who && r.Created < own.Created {
			return exitBusy, fmt.Errorf("console reserved earlier by %s", r.Who)
		}
	}
	return 0, nil
}
