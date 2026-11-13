// Package w680notify provides finite, at-least-once event delivery. It is not
// an admission gate, job owner, read acknowledgment, or running notifier.
package w680notify

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

var validID = regexp.MustCompile(`^[a-z0-9]{8,24}$`)
var runs = map[string]string{
	"sqqwen": "t19v2.sqqwen.seed19.sqqwen19.gpu0.ztO9ZnoS",
	"sqnemo": "t19v2.sqnemo.seed19.sqnemo19.gpu1.EHZKycWr",
}

type Sender func(context.Context, string) error

// PeerMail sends to the integrator route. Caller must pin the executable and
// independently establish actual read acknowledgment before admission.
func PeerMail(executable string) Sender {
	return func(ctx context.Context, body string) error {
		if !filepath.IsAbs(executable) {
			return errors.New("mail path must be absolute")
		}
		cmd := exec.CommandContext(ctx, executable, "send", "--role", "tensor64-lead", "--sender", "t64-teacher19-w6803090")
		cmd.Stdin = strings.NewReader(body + "\n")
		return cmd.Run()
	}
}

type Delivery struct {
	mu   sync.Mutex
	path string
	sent map[string]bool
}

// Open assumes the external finite owner exclusively owns this state path.
func Open(path string) (*Delivery, error) {
	if !filepath.IsAbs(path) {
		return nil, errors.New("state path must be absolute")
	}
	d := &Delivery{path: path, sent: map[string]bool{}}
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return d, nil
	}
	if err != nil {
		return nil, err
	}
	if json.Unmarshal(b, &d.sent) != nil || d.sent == nil {
		return nil, errors.New("invalid state")
	}
	return d, nil
}

func (d *Delivery) persist() error {
	b, err := json.Marshal(d.sent)
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(d.path), ".t19-notify-*")
	if err != nil {
		return err
	}
	if _, err = f.Write(b); err != nil {
		f.Close()
		return err
	}
	if err = f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), d.path)
}

// Deliver does not pre-mark: after transport success it persists a dedup key.
// A crash or persistence failure after transport success may duplicate mail.
func (d *Delivery) Deliver(ctx context.Context, id, arm, event string, sender Sender, perTry time.Duration) error {
	run, ok := runs[arm]
	if !validID.MatchString(id) || !ok || (event != "END SUCCESS" && event != "ERROR") || sender == nil || perTry <= 0 {
		return errors.New("invalid delivery")
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	key := id + ":" + arm + ":" + run + ":" + event
	if d.sent[key] {
		return nil
	}
	body := fmt.Sprintf("teacher19 continuation=%s arm=%s original_run=%s event=%s", id, arm, run, event)
	var err error
	for i := 0; i < 3; i++ {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		c, cancel := context.WithTimeout(ctx, perTry)
		err = sender(c, body)
		cancel()
		if err == nil {
			d.sent[key] = true
			if err = d.persist(); err != nil {
				delete(d.sent, key)
				return err
			}
			return nil
		}
	}
	return err
}
