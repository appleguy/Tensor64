// Finite single-owner notifier for the two teacher19 tmux jobs.
// Delivery is at least once: a crash after send and before saving may duplicate an alert.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

type arm struct {
	Name, Run, Status string
	Live              bool
}
type state struct {
	Sent     map[string]string `json:"sent"`
	Deadline time.Time         `json:"deadline"`
	Started  time.Time         `json:"started"`
}

const mail = "/Volumes/NVM/AI_Coding_Projects/zagent/bin/peer-mail"
const paneFn = `pane_live() {
 local panes pid dead extra
 panes=$(tmux list-panes -t "=$1" -F '#{pane_pid} #{pane_dead}' 2>/dev/null) || return 1
 [[ $(printf '%s\n' "$panes" | wc -l) -eq 1 ]] || return 1
 read -r pid dead extra <<< "$panes"
 [[ $pid =~ ^[0-9]+$ && $dead == 0 && -z $extra ]] || return 1
 kill -0 "$pid" 2>/dev/null
}
`
const pollScript = `set -eu
` + paneFn + `
Q=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume/seeds/quality-queue-19-v2
for a in sqqwen sqnemo; do
 set -- "$Q"/attempts/${a}19.gpu*.????????
 if [ ! -d "$1" ]; then printf '%s\t-\tWAITING\t0\n' "$a"; continue; fi
 if [ "$#" != 1 ]; then printf '%s\tAMBIGUOUS\tERROR multiple-attempts\t0\n' "$a"; continue; fi
 status=$(head -c 100 "$1/status")
 run=$(sed -n 's/^run_id=\([^ ]*\).*/\1/p' "$1/receipt.log" | tail -1)
 [ -n "$run" ] || run="t19v2.$a.seed19.$(basename "$1")"
 live=0; pane_live "t64-teacher19-${a#sq}" && live=1
 printf '%s\t%s\t%s\t%s\n' "$a" "$run" "$status" "$live"
done`

func command(timeout time.Duration, input string, name string, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	c := exec.CommandContext(ctx, name, args...)
	c.Stdin = strings.NewReader(input)
	b, e := c.Output()
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	return b, e
}
func observe() ([]arm, error) {
	b, e := command(20*time.Second, pollScript, "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2", "WRX80", "bash -s")
	if e != nil {
		return nil, e
	}
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 2 {
		return nil, errors.New("invalid remote arm count")
	}
	result := make([]arm, 0, 2)
	for i, line := range lines {
		x := strings.Split(line, "\t")
		if len(x) != 4 || x[0] != []string{"sqqwen", "sqnemo"}[i] || (x[3] != "0" && x[3] != "1") {
			return nil, errors.New("invalid remote state")
		}
		result = append(result, arm{x[0], x[1], x[2], x[3] == "1"})
	}
	return result, nil
}
func event(a arm, expired bool) string {
	if expired {
		return "ERROR deadline"
	}
	if a.Status == "WAITING" {
		return ""
	}
	if a.Status == "SUCCESS" {
		return "END SUCCESS"
	}
	if strings.HasPrefix(a.Status, "ERROR") {
		return "ERROR exit"
	}
	if a.Status == "RUNNING" && !a.Live {
		return "ERROR dead process"
	}
	if a.Status != "RUNNING" {
		return "ERROR invalid status"
	}
	return ""
}
func send(a arm, msg string) error {
	body := fmt.Sprintf("teacher19 %s %s\nevent=%s run=%s arm=%s status=%s\n", a.Name, msg, msg, a.Run, a.Name, a.Status)
	return retry(3, 2*time.Second, func() error {
		_, e := command(20*time.Second, body, mail, "send", "--role", "tensor64-lead", "--sender", "t64-teacher19-admit")
		return e
	})
}
func retry(n int, delay time.Duration, f func() error) error {
	var err error
	for i := 0; i < n; i++ {
		if i > 0 {
			time.Sleep(delay)
		}
		err = f()
		if err == nil {
			return nil
		}
	}
	return err
}
func notify(s *state, a arm, msg string, sender func(arm, string) error) error {
	key := a.Name + ":" + a.Run + ":" + msg
	if s.Sent[key] == "sent" {
		return nil
	}
	if e := sender(a, msg); e != nil {
		return e
	}
	s.Sent[key] = "sent"
	return nil
}
func save(path string, s state) error {
	b, e := json.Marshal(s)
	if e != nil {
		return e
	}
	tmp := path + ".tmp"
	if e = os.WriteFile(tmp, b, 0600); e != nil {
		return e
	}
	return os.Rename(tmp, path)
}
func main() {
	if len(os.Args) == 2 && os.Args[1] == "--check" {
		a, err := observe()
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		b, _ := json.Marshal(a)
		fmt.Println(string(b))
		return
	}
	if len(os.Args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: watch STATE_DIR")
		os.Exit(2)
	}
	dir := os.Args[1]
	if e := os.MkdirAll(dir, 0700); e != nil {
		panic(e)
	}
	lock := filepath.Join(dir, "owner.lock")
	if e := os.Mkdir(lock, 0700); e != nil {
		panic(e)
	}
	defer os.Remove(lock)
	path := filepath.Join(dir, "state.json")
	s := state{Sent: map[string]string{}}
	if b, e := os.ReadFile(path); e == nil {
		if json.Unmarshal(b, &s) != nil || s.Sent == nil {
			panic("invalid state")
		}
	} else if !os.IsNotExist(e) {
		panic(e)
	}
	if s.Deadline.IsZero() {
		s.Started = time.Now()
		s.Deadline = s.Started.Add(12 * time.Hour)
		if err := save(path, s); err != nil {
			panic(err)
		}
	}
	deadline := s.Deadline
	last := []arm{{Name: "sqqwen", Run: "pending", Status: "UNKNOWN"}, {Name: "sqnemo", Run: "pending", Status: "UNKNOWN"}}
	for {
		expired := !time.Now().Before(deadline)
		observed, e := observe()
		if e == nil {
			last = observed
			ready := fmt.Sprintf("pid=%d deadline=%s\n", os.Getpid(), deadline.UTC().Format(time.RFC3339))
			if err := os.WriteFile(filepath.Join(dir, "ready"), []byte(ready), 0600); err != nil {
				panic(err)
			}
		}
		if e != nil {
			for _, a := range last {
				a.Status = "REMOTE_ERROR"
				if err := notify(&s, a, "ERROR remote observation", send); err != nil {
					fmt.Fprintln(os.Stderr, err)
				}
			}
			if err := save(path, s); err != nil {
				panic(err)
			}
		}
		for _, a := range last {
			if e != nil && !expired {
				continue
			}
			if terminal(s, a) {
				continue
			}
			msg := event(a, expired)
			if a.Status == "WAITING" && !s.Started.IsZero() && time.Since(s.Started) >= 5*time.Minute {
				msg = "ERROR missing attempt"
				a.Status = "NO_ATTEMPT"
			}
			if msg != "" {
				if err := notify(&s, a, msg, send); err != nil {
					fmt.Fprintln(os.Stderr, err)
				} else if err = save(path, s); err != nil {
					panic(err)
				}
			}
		}
		if expired {
			return
		}
		if terminal(s, last[0]) && terminal(s, last[1]) {
			return
		}
		time.Sleep(30 * time.Second)
	}
}

func terminal(s state, a arm) bool {
	for _, e := range []string{"END SUCCESS", "ERROR exit", "ERROR dead process", "ERROR invalid status", "ERROR missing attempt"} {
		if s.Sent[a.Name+":"+a.Run+":"+e] == "sent" {
			return true
		}
	}
	return false
}
