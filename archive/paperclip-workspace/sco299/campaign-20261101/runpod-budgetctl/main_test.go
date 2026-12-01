package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

var sha = func() string {
	b := sha256.Sum256([]byte("source-pinned test fixture"))
	return hex.EncodeToString(b[:])
}()

func fixture(t *testing.T, balance string) string {
	t.Helper()
	v, e := parseUSD(balance)
	if e != nil {
		t.Fatal(e)
	}
	path := filepath.Join(t.TempDir(), "live.json")
	_, e = transaction(path, true, func(l *Ledger) error {
		l.Snapshot = Snapshot{AtUTC: time.Now().UTC().Format(time.RFC3339), ProviderProofSHA256: sha, BalanceMicroUSD: v}
		return nil
	})
	if e != nil {
		t.Fatal(e)
	}
	return path
}
func reserveTest(path, job, amount string) error {
	v, e := parseUSD(amount)
	if e != nil {
		return e
	}
	_, e = transaction(path, false, func(l *Ledger) error {
		if e := goodSnapshot(l.Snapshot, time.Now()); e != nil {
			return e
		}
		if _, ok := l.Reservations[job]; ok {
			return fmt.Errorf("duplicate")
		}
		if v > capacity(l) {
			return fmt.Errorf("insufficient capacity")
		}
		if !l.PilotAccepted && v+l.SettledMicroUSD+l.Snapshot.PendingMicroUSD+activeReserved(l) > l.InitialProbeCapMicroUSD {
			return fmt.Errorf("pilot stage ceiling")
		}
		l.Reservations[job] = Reservation{JobID: job, MaximumMicroUSD: v, DeadlineUTC: time.Now().Add(time.Hour).UTC().Format(time.RFC3339), EvidenceSHA256: sha, State: "reserved"}
		return nil
	})
	return e
}
func TestDecimalMoney(t *testing.T) {
	cases := map[string]string{"0": "0.000000", "0.89": "0.890000", "52.139362": "52.139362", "100": "100.000000"}
	for input, want := range cases {
		got, e := parseUSD(input)
		if e != nil || dollarString(got) != want {
			t.Errorf("%s: %v %v", input, got, e)
		}
	}
	for _, s := range []string{"-1", "1e3", "1.1234567", "1.", "", " 1", "$2"} {
		if _, e := parseUSD(s); e == nil {
			t.Errorf("accepted invalid %q", s)
		}
	}
}
func TestReservePilotLimitAndSettle(t *testing.T) {
	p := fixture(t, "52.139362")
	if e := reserveTest(p, "a", "8.0"); e != nil {
		t.Fatal(e)
	}
	if e := reserveTest(p, "b", "3.0"); e == nil {
		t.Fatal("pilot ceiling exceeded")
	}
	_, e := transaction(p, false, func(l *Ledger) error {
		r := l.Reservations["a"]
		r.PodID = "pod-a"
		r.State = "running"
		l.Reservations["a"] = r
		return nil
	})
	if e != nil {
		t.Fatal(e)
	}
	_, e = transaction(p, false, func(l *Ledger) error {
		r := l.Reservations["a"]
		r.State = "closed"
		l.Reservations["a"] = r
		bill, _ := parseUSD("2.01")
		l.SettledMicroUSD += bill
		l.NeedsProviderRefresh = true
		return nil
	})
	if e != nil {
		t.Fatal(e)
	}
	l, e := readLedger(p)
	if e != nil {
		t.Fatal(e)
	}
	if l.SettledMicroUSD != 2010000 || !l.NeedsProviderRefresh || capacity(l) != 0 {
		t.Fatalf("settlement must block until provider balance reread %+v", l)
	}
	if e := reserveTest(p, "c", "9.0"); e == nil {
		t.Fatal("stale balance accepted; should reject")
	}
	_, e = transaction(p, false, func(l *Ledger) error {
		l.Snapshot.BalanceMicroUSD = 50129362 // verified provider debit of $2.01
		l.Snapshot.AtUTC = time.Now().UTC().Format(time.RFC3339)
		l.NeedsProviderRefresh = false
		return nil
	})
	if e != nil {
		t.Fatal(e)
	}
	l, e = readLedger(p)
	if e != nil || capacity(l) != 50129362 {
		t.Fatalf("bad post-refresh balance %+v %v", l, e)
	}
	if e := reserveTest(p, "c", "9.0"); e == nil {
		t.Fatal("pilot still not accepted; should reject")
	}
	_, e = transaction(p, false, func(l *Ledger) error { l.PilotAccepted = true; l.PilotProofSHA256 = sha; return nil })
	if e != nil {
		t.Fatal(e)
	}
	if e := reserveTest(p, "c", "9.0"); e != nil {
		t.Fatal(e)
	}
}
func TestConcurrentTenDollarReservations(t *testing.T) {
	p := fixture(t, "100")
	_, e := transaction(p, false, func(l *Ledger) error { l.PilotAccepted = true; l.PilotProofSHA256 = sha; return nil })
	if e != nil {
		t.Fatal(e)
	}
	var successes atomic.Int32
	var wg sync.WaitGroup
	for i := 0; i < 15; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			if reserveTest(p, fmt.Sprintf("job-%02d", i), "10.0") == nil {
				successes.Add(1)
			}
		}(i)
	}
	wg.Wait()
	if got := successes.Load(); got != 10 {
		t.Fatalf("expected ten reservations, got %d", got)
	}
	l, e := readLedger(p)
	if e != nil {
		t.Fatal(e)
	}
	if capacity(l) != 0 || activeReserved(l) != 100000000 {
		t.Fatalf("unexpected balance remaining %+v", l)
	}
}
func TestStaleSnapshotDenied(t *testing.T) {
	p := fixture(t, "100")
	_, e := transaction(p, false, func(l *Ledger) error {
		l.Snapshot.AtUTC = time.Now().Add(-11 * time.Minute).UTC().Format(time.RFC3339)
		return nil
	})
	if e != nil {
		t.Fatal(e)
	}
	if e := reserveTest(p, "bad", "2"); e == nil {
		t.Fatal("accepted stale provider snapshot")
	}
}
func TestDuplicateAndWrongSchema(t *testing.T) {
	p := fixture(t, "100")
	if e := reserveTest(p, "a", "5"); e != nil {
		t.Fatal(e)
	}
	if e := reserveTest(p, "a", "5"); e == nil {
		t.Fatal("accepted duplicate")
	}
	_, e := transaction(p, false, func(l *Ledger) error { l.LimitMicroUSD = 200000000; return nil })
	if e == nil {
		t.Fatal("silently broadened cap")
	}
	if _, e := readLedger(p); e != nil {
		t.Fatal("original ledger corrupted")
	}
}
