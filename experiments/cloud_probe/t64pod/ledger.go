package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"
)

type event struct {
	Version  int       `json:"version"`
	At       time.Time `json:"at"`
	Kind     string    `json:"kind"`
	Job      string    `json:"job,omitempty"`
	Amount   USD       `json:"amount_usd"`
	Pod      string    `json:"pod,omitempty"`
	Volume   string    `json:"volume,omitempty"`
	Deadline time.Time `json:"deadline,omitempty"`
}
type reservation struct {
	Amount, Base USD
	Pod, Volume  string
	Deadline     time.Time
	Closed       bool
	Billed       bool
	Actual       USD
}
type ledger struct {
	f            *os.File
	Spent, Floor USD
	Jobs         map[string]reservation
	Events       int
}

func openLedger(state string) (*ledger, error) {
	if err := os.MkdirAll(state, 0700); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(filepath.Join(state, "t64pod-ledger.jsonl"), os.O_CREATE|os.O_RDWR|os.O_APPEND, 0600)
	if err != nil {
		return nil, err
	}
	if err = lockLedger(f); err != nil {
		_ = f.Close()
		return nil, errors.New("t64pod ledger busy; another command owns account admission")
	}
	l := &ledger{f: f, Jobs: map[string]reservation{}}
	r := bufio.NewReader(f)
	for {
		b, e := r.ReadBytes('\n')
		if len(b) > 0 {
			if b[len(b)-1] != '\n' {
				l.Close()
				return nil, errors.New("torn ledger tail; preserve file and reconcile manually")
			}
			var v event
			if err = json.Unmarshal(b, &v); err != nil {
				l.Close()
				return nil, errors.New("invalid ledger event")
			}
			if err = l.apply(v); err != nil {
				l.Close()
				return nil, err
			}
		}
		if e == io.EOF {
			break
		}
		if e != nil {
			l.Close()
			return nil, e
		}
	}
	return l, nil
}
func (l *ledger) Close() { _ = unlockLedger(l.f); _ = l.f.Close() }
func (l *ledger) apply(e event) error {
	if e.Version != 1 || e.Amount < 0 {
		return errors.New("unsupported/invalid ledger event")
	}
	r, exists := l.Jobs[e.Job]
	switch e.Kind {
	case "reconcile":
		if l.Events == 0 {
			l.Floor = e.Amount
		}
		l.Spent = max(l.Spent, l.Floor, e.Amount)
	case "reserve":
		if e.Job == "" || exists || e.Amount <= 0 || e.Deadline.IsZero() {
			return errors.New("invalid/duplicate reservation")
		}
		l.Jobs[e.Job] = reservation{Amount: e.Amount, Base: l.Spent, Deadline: e.Deadline}
	case "attach":
		if !exists || r.Closed {
			return errors.New("attach without active reservation")
		}
		if e.Pod != "" {
			r.Pod = e.Pod
		}
		if e.Volume != "" {
			r.Volume = e.Volume
		}
		l.Jobs[e.Job] = r
	case "close":
		if !exists || r.Closed {
			return errors.New("close without active reservation")
		}
		// Charge the full envelope locally: delayed provider billing cannot free the same dollars twice.
		l.Floor = max(l.Floor, r.Base+r.Amount)
		l.Spent = max(l.Spent, l.Floor)
		r.Closed = true
		l.Jobs[e.Job] = r
	case "billed":
		if !exists || !r.Closed || r.Pod == "" || r.Pod != e.Pod ||
			e.Amount <= 0 || (r.Billed && e.Amount < r.Actual) {
			return errors.New("invalid per-pod billed event")
		}
		r.Actual, r.Billed = e.Amount, true
		// Keep conservative envelope even once exact billing becomes known.
		// If the provider charges more, reserve that additional amount.
		l.Floor = max(l.Floor, r.Base+r.Amount, r.Base+e.Amount)
		l.Spent = max(l.Spent, l.Floor)
		l.Jobs[e.Job] = r
	default:
		return fmt.Errorf("unknown ledger event %q", e.Kind)
	}
	l.Events++
	return nil
}
func (l *ledger) append(e event) error {
	e.Version = 1
	e.At = time.Now().UTC()
	// Validate on a copy before writing; preserve append-only history on every failure.
	c := *l
	c.Jobs = map[string]reservation{}
	for k, v := range l.Jobs {
		c.Jobs[k] = v
	}
	if err := c.apply(e); err != nil {
		return err
	}
	b, err := json.Marshal(e)
	if err != nil {
		return err
	}
	b = append(b, '\n')
	if _, err = l.f.Write(b); err != nil {
		return err
	}
	if err = l.f.Sync(); err != nil {
		return err
	}
	l.Spent = c.Spent
	l.Floor = c.Floor
	l.Jobs = c.Jobs
	l.Events = c.Events
	return nil
}
func (l *ledger) active() USD {
	var n USD
	for _, r := range l.Jobs {
		if !r.Closed {
			n += r.Amount
		}
	}
	return n
}
func (l *ledger) admit(q USD) error {
	if l.Events == 0 {
		return errors.New("spend ledger has not been reconciled")
	}
	if l.active() > 0 {
		return errors.New("unresolved reservation/orphan blocks further launches; reap the recorded job first")
	}
	if q <= 0 || l.Spent+q > capUSD {
		return fmt.Errorf("$100 hard stop: spent/reserved $%s + quote $%s exceeds cap", l.Spent, q)
	}
	return nil
}
