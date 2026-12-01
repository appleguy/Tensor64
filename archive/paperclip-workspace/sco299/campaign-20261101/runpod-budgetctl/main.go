// Tensor64 Runpod spend reservation gate. No provider API, credentials, or autonomous pod actions.
// Caller must verify actual Runpod quotes, commitments, cleanup and provider-receipt hashes.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const schema = "tensor64-runpod-incremental-budget-v1"
const campaignCutoff = "2026-12-01T08:00:00Z" // Nov 30, 2026 23:59:59 PST
const maxSnapshotAge = 10 * time.Minute

type Snapshot struct {
	AtUTC               string `json:"at_utc"`
	ProviderProofSHA256 string `json:"provider_proof_sha256"`
	BalanceMicroUSD     int64  `json:"balance_micro_usd"`
	PendingMicroUSD     int64  `json:"unreconciled_obligations_micro_usd"`
}
type Reservation struct {
	JobID           string `json:"job_id"`
	MaximumMicroUSD int64  `json:"maximum_micro_usd"`
	DeadlineUTC     string `json:"deadline_utc"`
	EvidenceSHA256  string `json:"experiment_manifest_sha256"`
	PodID           string `json:"pod_id,omitempty"`
	State           string `json:"state"`
}
type Ledger struct {
	Schema                  string                 `json:"schema"`
	Revision                uint64                 `json:"revision"`
	LimitMicroUSD           int64                  `json:"incremental_authorization_micro_usd"`
	InitialProbeCapMicroUSD int64                  `json:"initial_probe_ceiling_micro_usd"`
	PilotAccepted           bool                   `json:"initial_pilot_scientifically_accepted"`
	PilotProofSHA256        string                 `json:"initial_pilot_acceptance_receipt_sha256,omitempty"`
	SettledMicroUSD         int64                  `json:"settled_new_consumption_micro_usd"`
	NeedsProviderRefresh    bool                   `json:"fresh_provider_read_required"`
	Snapshot                Snapshot               `json:"provider_snapshot"`
	Reservations            map[string]Reservation `json:"reservations"`
	UpdatedUTC              string                 `json:"updated_utc"`
}

func parseUSD(s string) (int64, error) {
	if len(s) == 0 || strings.HasPrefix(s, "+") || strings.HasPrefix(s, "-") {
		return 0, fmt.Errorf("invalid nonnegative USD: %q", s)
	}
	bits := strings.Split(s, ".")
	if len(bits) > 2 || len(bits[0]) == 0 || len(bits[0]) > 12 {
		return 0, fmt.Errorf("invalid USD: %q", s)
	}
	for _, c := range bits[0] {
		if c < '0' || c > '9' {
			return 0, fmt.Errorf("invalid USD: %q", s)
		}
	}
	whole, err := strconv.ParseInt(bits[0], 10, 64)
	if err != nil || whole > 1000000 {
		return 0, fmt.Errorf("invalid USD: %q", s)
	}
	part := "000000"
	if len(bits) == 2 {
		if len(bits[1]) == 0 || len(bits[1]) > 6 {
			return 0, fmt.Errorf("invalid precision: %q", s)
		}
		for _, c := range bits[1] {
			if c < '0' || c > '9' {
				return 0, fmt.Errorf("invalid USD: %q", s)
			}
		}
		part = bits[1] + strings.Repeat("0", 6-len(bits[1]))
	}
	decimal, _ := strconv.ParseInt(part, 10, 64)
	return whole*1000000 + decimal, nil
}
func dollarString(n int64) string {
	if n < 0 {
		return "-" + dollarString(-n)
	}
	return fmt.Sprintf("%d.%06d", n/1000000, n%1000000)
}
func validSHA(s string) bool {
	if len(s) != 64 {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}
func goodSnapshot(s Snapshot, now time.Time) error {
	if !validSHA(s.ProviderProofSHA256) {
		return errors.New("missing verified provider receipt SHA-256")
	}
	t, err := time.Parse(time.RFC3339, s.AtUTC)
	if err != nil {
		return fmt.Errorf("snapshot timestamp: %w", err)
	}
	if t.After(now.Add(time.Minute)) || now.Sub(t) > maxSnapshotAge {
		return errors.New("provider snapshot stale/future; fresh authenticated read needed")
	}
	if s.BalanceMicroUSD < 0 || s.PendingMicroUSD < 0 {
		return errors.New("invalid negative provider balance/obligations")
	}
	return nil
}
func activeReserved(l *Ledger) int64 {
	var total int64
	for _, r := range l.Reservations {
		if r.State == "reserved" || r.State == "running" {
			total += r.MaximumMicroUSD
		}
	}
	return total
}
func capacity(l *Ledger) int64 {
	if l.NeedsProviderRefresh {
		return 0
	} // provider may already have debited settled costs; no double-counted balance
	r := activeReserved(l)
	capRemain := l.LimitMicroUSD - l.SettledMicroUSD - l.Snapshot.PendingMicroUSD - r
	creditRemain := l.Snapshot.BalanceMicroUSD - l.Snapshot.PendingMicroUSD - r
	if creditRemain < capRemain {
		return creditRemain
	}
	return capRemain
}
func validate(l *Ledger) error {
	if l.Schema != schema || l.LimitMicroUSD != 100*1000000 {
		return errors.New("unsupported ledger schema/cap; do not silently widen authorization")
	}
	if l.SettledMicroUSD < 0 || l.Snapshot.PendingMicroUSD < 0 || activeReserved(l) < 0 {
		return errors.New("invalid ledger amounts")
	}
	if l.Reservations == nil {
		return errors.New("missing reservations map")
	}
	if l.PilotAccepted && !validSHA(l.PilotProofSHA256) {
		return errors.New("pilot claimed accepted without receipt hash")
	}
	for name, r := range l.Reservations {
		if name != r.JobID || len(name) == 0 || r.MaximumMicroUSD <= 0 || !validSHA(r.EvidenceSHA256) {
			return errors.New("invalid reservation")
		}
		if r.State != "reserved" && r.State != "running" && r.State != "closed" && r.State != "cancelled" {
			return errors.New("unknown reservation state")
		}
		if r.State == "running" && len(r.PodID) == 0 {
			return errors.New("running reservation lacks pod ID")
		}
	}
	if l.SettledMicroUSD+l.Snapshot.PendingMicroUSD+activeReserved(l) > l.LimitMicroUSD {
		return errors.New("cap exceeded; no further operations except reconciliation")
	}
	return nil
}
func readLedger(path string) (*Ledger, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return nil, e
	}
	var v Ledger
	if e = json.Unmarshal(b, &v); e != nil {
		return nil, e
	}
	if e = validate(&v); e != nil {
		return nil, e
	}
	return &v, nil
}
func saveLedger(path string, l *Ledger) error {
	if e := validate(l); e != nil {
		return e
	}
	dir := filepath.Dir(path)
	if e := os.MkdirAll(dir, 0700); e != nil {
		return e
	}
	data, e := json.MarshalIndent(l, "", "  ")
	if e != nil {
		return e
	}
	data = append(data, '\n')
	f, e := os.CreateTemp(dir, ".runpod-ledger-new-*")
	if e != nil {
		return e
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if e = f.Chmod(0600); e != nil {
		f.Close()
		return e
	}
	if _, e = f.Write(data); e != nil {
		f.Close()
		return e
	}
	if e = f.Sync(); e != nil {
		f.Close()
		return e
	}
	if e = f.Close(); e != nil {
		return e
	}
	if e = os.Rename(tmp, path); e != nil {
		return e
	}
	folder, e := os.Open(dir)
	if e != nil {
		return e
	}
	defer folder.Close()
	return folder.Sync()
}
func transaction(path string, create bool, fn func(*Ledger) error) (*Ledger, error) {
	if path == "" || filepath.Ext(path) != ".json" {
		return nil, errors.New("must supply private JSON ledger file path")
	}
	dir := filepath.Dir(path)
	if e := os.MkdirAll(dir, 0700); e != nil {
		return nil, e
	}
	lf, e := os.OpenFile(path+".lock", os.O_CREATE|os.O_RDWR, 0600)
	if e != nil {
		return nil, e
	}
	defer lf.Close()
	if e = syscall.Flock(int(lf.Fd()), syscall.LOCK_EX); e != nil {
		return nil, e
	}
	defer syscall.Flock(int(lf.Fd()), syscall.LOCK_UN)
	_, statErr := os.Stat(path)
	if create {
		if statErr == nil {
			return nil, errors.New("ledger exists; refusing to overwrite or reset spending")
		}
		if !os.IsNotExist(statErr) {
			return nil, statErr
		}
	}
	var l *Ledger
	if create {
		l = &Ledger{Schema: schema, LimitMicroUSD: 100000000, InitialProbeCapMicroUSD: 10000000, Reservations: map[string]Reservation{}}
	} else {
		if statErr != nil {
			return nil, statErr
		}
		l, e = readLedger(path)
		if e != nil {
			return nil, e
		}
	}
	if e = fn(l); e != nil {
		return nil, e
	}
	l.Revision++
	l.UpdatedUTC = time.Now().UTC().Format(time.RFC3339Nano)
	if e = saveLedger(path, l); e != nil {
		return nil, e
	}
	return l, nil
}
func flagArgs(cmd string, args []string) (*flag.FlagSet, *string, *string, *string, *string, *string, *string, *string, *string, *bool) {
	fs := flag.NewFlagSet(cmd, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	path := fs.String("ledger", "", "private mutable JSON budget ledger")
	balance := fs.String("balance", "", "fresh provider prepaid balance USD")
	pending := fs.String("pending", "", "fresh unsettled/provider obligations USD")
	proof := fs.String("proof", "", "fresh provider/experiment receipt sha256")
	at := fs.String("at", "", "verified provider snapshot time RFC3339")
	job := fs.String("job", "", "unique experiment identifier")
	amount := fs.String("max-usd", "", "worst-case all-in reservation USD")
	deadline := fs.String("deadline", "", "hard pod deadline RFC3339")
	deleted := fs.Bool("verified-absent", false, "provider-verified pod absent and no paid storage remains")
	return fs, path, balance, pending, proof, at, job, amount, deadline, deleted
}
func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "commands: init refresh reserve attach close cancel status")
		os.Exit(2)
	}
	cmd := os.Args[1]
	fs, path, balance, pending, proof, at, job, amount, deadline, absent := flagArgs(cmd, os.Args[2:])
	pod := fs.String("pod", "", "exact provider pod id")
	actual := fs.String("actual-usd", "", "provider-billed all-in USD")
	manifest := fs.String("manifest-sha", "", "experiment manifest SHA-256")
	if err := fs.Parse(os.Args[2:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	now := time.Now().UTC()
	var output *Ledger
	var err error
	switch cmd {
	case "init", "refresh":
		bal, e1 := parseUSD(*balance)
		pend, e2 := parseUSD(*pending)
		if e1 != nil || e2 != nil {
			err = errors.New("provider balance/pending must be explicit valid USD values")
			break
		}
		snap := Snapshot{AtUTC: *at, ProviderProofSHA256: *proof, BalanceMicroUSD: bal, PendingMicroUSD: pend}
		if err = goodSnapshot(snap, now); err != nil {
			break
		}
		output, err = transaction(*path, cmd == "init", func(l *Ledger) error {
			if cmd == "refresh" && l.SettledMicroUSD+l.Snapshot.PendingMicroUSD+activeReserved(l) > l.LimitMicroUSD {
				return errors.New("overspend incident; settle separately")
			}
			l.Snapshot = snap
			l.NeedsProviderRefresh = false
			return nil
		})
	case "reserve":
		max, e := parseUSD(*amount)
		if e != nil || max <= 0 {
			err = errors.New("invalid positive max-usd")
			break
		}
		until, e := time.Parse(time.RFC3339, *deadline)
		cutoff, _ := time.Parse(time.RFC3339, campaignCutoff)
		if e != nil || !until.After(now) || until.After(cutoff) {
			err = errors.New("deadline must be in future and no later than November 30 Pacific")
			break
		}
		if *job == "" || !validSHA(*manifest) {
			err = errors.New("job and manifest-sha required")
			break
		}
		output, err = transaction(*path, false, func(l *Ledger) error {
			if e := goodSnapshot(l.Snapshot, now); e != nil {
				return e
			}
			if _, ok := l.Reservations[*job]; ok {
				return errors.New("job already present; refusing duplicate reservation")
			}
			for _, r := range l.Reservations {
				if r.State == "running" || r.State == "reserved" {
					t, _ := time.Parse(time.RFC3339, r.DeadlineUTC)
					if now.After(t) {
						return fmt.Errorf("expired unresolved job %s; reconcile/teardown first", r.JobID)
					}
				}
			}
			if max > capacity(l) {
				return fmt.Errorf("not enough authorized-and-funded capacity; requested %s USD, available %s", dollarString(max), dollarString(capacity(l)))
			}
			if !l.PilotAccepted && max+l.SettledMicroUSD+l.Snapshot.PendingMicroUSD+activeReserved(l) > l.InitialProbeCapMicroUSD {
				return errors.New("pilot stage $10 all-in subtotal exceeded; publish accepted pilot before scaling")
			}
			l.Reservations[*job] = Reservation{JobID: *job, MaximumMicroUSD: max, DeadlineUTC: until.UTC().Format(time.RFC3339), EvidenceSHA256: *manifest, State: "reserved"}
			return nil
		})
	case "attach":
		if *job == "" || *pod == "" {
			err = errors.New("job and pod required")
			break
		}
		output, err = transaction(*path, false, func(l *Ledger) error {
			r, ok := l.Reservations[*job]
			if !ok || r.State != "reserved" {
				return errors.New("job is not reserved")
			}
			r.PodID = *pod
			r.State = "running"
			l.Reservations[*job] = r
			return nil
		})
	case "close", "cancel":
		val := int64(0)
		if cmd == "close" {
			var e error
			val, e = parseUSD(*actual)
			if e != nil {
				err = errors.New("actual-usd required")
				break
			}
		}
		if *job == "" || !*absent || !validSHA(*proof) {
			err = errors.New("job, verified-absent and final proof SHA256 required; never release unverified pod")
			break
		}
		output, err = transaction(*path, false, func(l *Ledger) error {
			r, ok := l.Reservations[*job]
			if !ok || r.State == "closed" || r.State == "cancelled" {
				return errors.New("unknown/settled job")
			}
			if cmd == "close" && r.State != "running" {
				return errors.New("close requires attached pod and final billing")
			}
			if cmd == "cancel" && r.State != "reserved" {
				return errors.New("cancel only for provider-confirmed no-create")
			}
			if cmd == "close" {
				if val > r.MaximumMicroUSD {
					return errors.New("actual exceeds reservation; keep guard and escalate for reconciliation")
				}
				l.SettledMicroUSD += val
				r.State = "closed"
			} else {
				r.State = "cancelled"
			}
			l.Reservations[*job] = r
			l.NeedsProviderRefresh = true // never reuse stale balance after settlement/deletion
			return nil
		})
	case "promote":
		if *job == "" || !validSHA(*proof) {
			err = errors.New("accepted pilot job and independent receipt SHA256 required")
			break
		}
		output, err = transaction(*path, false, func(l *Ledger) error {
			r, ok := l.Reservations[*job]
			if !ok || r.State != "closed" || l.SettledMicroUSD <= 0 {
				return errors.New("pilot must have verified pod deletion, final billed cost and a closed receipt")
			}
			l.PilotAccepted = true
			l.PilotProofSHA256 = *proof
			return nil
		})
	case "status":
		output, err = readLedger(*path)
	default:
		err = fmt.Errorf("unknown command %q", cmd)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "DENIED:", err)
		os.Exit(2)
	}
	if e := validate(output); e != nil {
		fmt.Fprintln(os.Stderr, "invalid ledger:", e)
		os.Exit(2)
	}
	b, _ := json.MarshalIndent(struct {
		Schema           string `json:"schema"`
		Revision         uint64 `json:"revision"`
		CapUSD           string `json:"limit_usd"`
		SettledUSD       string `json:"settled_usd"`
		PilotAccepted    bool   `json:"pilot_accepted_for_scaleup"`
		FreshReadNeeded  bool   `json:"fresh_provider_read_required"`
		PendingUSD       string `json:"unreconciled_usd"`
		ReservedUSD      string `json:"active_reserved_usd"`
		AvailableUSD     string `json:"available_funded_and_authorized_usd"`
		SnapshotAtUTC    string `json:"provider_snapshot_at_utc"`
		SnapshotProofSHA string `json:"provider_proof_sha256"`
		JobCount         int    `json:"all_job_count"`
		CheckSHA         string `json:"internal_state_sha256"`
	}{output.Schema, output.Revision, dollarString(output.LimitMicroUSD), dollarString(output.SettledMicroUSD), output.PilotAccepted, output.NeedsProviderRefresh,
		dollarString(output.Snapshot.PendingMicroUSD), dollarString(activeReserved(output)), dollarString(capacity(output)),
		output.Snapshot.AtUTC, output.Snapshot.ProviderProofSHA256, len(output.Reservations),
		func() string { b, _ := json.Marshal(output); h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }()}, "", "  ")
	fmt.Println(string(b))
}
