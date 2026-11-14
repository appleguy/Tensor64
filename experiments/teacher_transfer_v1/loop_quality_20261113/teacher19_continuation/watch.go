// Finite teacher19 continuation owner. Mail is at-least-once: a crash after
// transport accepts a message and before state is saved may duplicate it.
package main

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
	"time"
)

type arm struct {
	Name, Run, Status string
	Live              bool
}
type state struct {
	ID                string          `json:"id"`
	Sent              map[string]bool `json:"sent"`
	Started, Deadline time.Time
}

var names = []string{"sqqwen", "sqnemo"}
var runs = []string{"t19v2.sqqwen.seed19.sqqwen19.gpu0.ztO9ZnoS", "t19v2.sqnemo.seed19.sqnemo19.gpu1.EHZKycWr"}
var validID = regexp.MustCompile(`^[a-z0-9]{8,24}$`)

const mail = "/Volumes/NVM/AI_Coding_Projects/zagent/bin/peer-mail"

func command(timeout time.Duration, input, name string, args ...string) ([]byte, error) {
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
func observe(id string) ([]arm, error) {
	if !validID.MatchString(id) {
		return nil, errors.New("invalid continuation id")
	}
	script := `set -eu
id=$1
D=/srv/wrx-windows/T/Tensor64/b-vi34-sqresume/teacher19-continuations/$id
for arm in sqqwen sqnemo; do
 status=MISSING
 [ ! -f "$D/$arm/status" ] || status=$(head -c 100 "$D/$arm/status")
 live=0
 panes=$(tmux list-panes -t "=t19c-$id-$arm" -F '#{pane_pid} #{pane_dead}' 2>/dev/null || :)
 if [[ $(printf '%s\n' "$panes" | wc -l) -eq 1 ]]; then
   read -r pid dead extra <<< "$panes"
   if [[ $pid =~ ^[0-9]+$ && $dead == 0 && -z ${extra:-} ]] && kill -0 "$pid" 2>/dev/null; then live=1; fi
 fi
 printf '%s\t%s\t%s\n' "$arm" "$status" "$live"
done`
	b, e := command(20*time.Second, script, "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2", "WRX80", "bash", "-s", "--", id)
	if e != nil {
		return nil, e
	}
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 2 {
		return nil, errors.New("invalid arm count")
	}
	out := make([]arm, 0, 2)
	for i, l := range lines {
		x := strings.Split(l, "\t")
		if len(x) != 3 || x[0] != names[i] || (x[2] != "0" && x[2] != "1") {
			return nil, errors.New("invalid remote status")
		}
		out = append(out, arm{x[0], runs[i], x[1], x[2] == "1"})
	}
	return out, nil
}
func event(a arm, elapsed time.Duration, expired bool) string {
	if expired {
		return "ERROR deadline"
	}
	if a.Status == "SUCCESS" {
		return "END SUCCESS"
	}
	if strings.HasPrefix(a.Status, "ERROR") {
		return "ERROR exit"
	}
	if a.Status == "PREPARED" || a.Status == "MISSING" {
		if elapsed >= 5*time.Minute {
			return "ERROR missing attempt"
		}
		return ""
	}
	if a.Status == "RUNNING" && !a.Live {
		return "ERROR dead process"
	}
	if a.Status != "RUNNING" {
		return "ERROR invalid status"
	}
	return ""
}
func key(id string, a arm, event string) string { return id + ":" + a.Name + ":" + a.Run + ":" + event }
func notify(s *state, a arm, msg string, sender func(arm, string) error) error {
	k := key(s.ID, a, msg)
	if s.Sent[k] {
		return nil
	}
	if e := sender(a, msg); e != nil {
		return e
	}
	s.Sent[k] = true
	return nil
}
func send(id string, a arm, msg string) error {
	body := fmt.Sprintf("teacher19 continuation=%s arm=%s original_run=%s event=%s status=%s\n", id, a.Name, a.Run, msg, a.Status)
	var e error
	for i := 0; i < 3; i++ {
		if i > 0 {
			time.Sleep(2 * time.Second)
		}
		_, e = command(20*time.Second, body, mail, "send", "--role", "tensor64-lead", "--sender", "t64-teacher19-resume")
		if e == nil {
			return nil
		}
	}
	return e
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
func terminal(s state, a arm) bool {
	for _, e := range []string{"END SUCCESS", "ERROR exit", "ERROR dead process", "ERROR invalid status", "ERROR missing attempt", "ERROR deadline"} {
		if s.Sent[key(s.ID, a, e)] {
			return true
		}
	}
	return false
}
func main() {
	if len(os.Args) != 3 || !validID.MatchString(os.Args[2]) {
		fmt.Fprintln(os.Stderr, "usage: watch STATE_DIR CONTINUATION_ID")
		os.Exit(2)
	}
	dir, id := os.Args[1], os.Args[2]
	if e := os.MkdirAll(dir, 0700); e != nil {
		panic(e)
	}
	lock := filepath.Join(dir, "owner.lock")
	if e := os.Mkdir(lock, 0700); e != nil {
		panic(e)
	}
	defer os.Remove(lock)
	path := filepath.Join(dir, "state.json")
	s := state{ID: id, Sent: map[string]bool{}}
	if b, e := os.ReadFile(path); e == nil {
		if json.Unmarshal(b, &s) != nil || s.ID != id || s.Sent == nil || s.Deadline.IsZero() {
			panic("invalid state")
		}
	} else if !os.IsNotExist(e) {
		panic(e)
	} else {
		s.Started = time.Now()
		s.Deadline = s.Started.Add(12 * time.Hour)
		if e = save(path, s); e != nil {
			panic(e)
		}
	}
	last := []arm{{Name: names[0], Run: runs[0], Status: "MISSING"}, {Name: names[1], Run: runs[1], Status: "MISSING"}}
	for {
		now := time.Now()
		expired := !now.Before(s.Deadline)
		observed, e := observe(id)
		if e == nil {
			last = observed
			ready := fmt.Sprintf("pid=%d continuation=%s deadline=%s\n", os.Getpid(), id, s.Deadline.UTC().Format(time.RFC3339))
			if err := os.WriteFile(filepath.Join(dir, "ready"), []byte(ready), 0600); err != nil {
				panic(err)
			}
		} else {
			for _, a := range last {
				if terminal(s, a) {
					continue
				}
				if err := notify(&s, a, "ERROR remote observation", func(a arm, m string) error { return send(id, a, m) }); err != nil {
					fmt.Fprintln(os.Stderr, err)
				} else if err = save(path, s); err != nil {
					panic(err)
				}
			}
		}
		for _, a := range last {
			if terminal(s, a) || (e != nil && !expired) {
				continue
			}
			msg := event(a, now.Sub(s.Started), expired)
			if msg != "" {
				if err := notify(&s, a, msg, func(a arm, m string) error { return send(id, a, m) }); err != nil {
					fmt.Fprintln(os.Stderr, err)
				} else if err = save(path, s); err != nil {
					panic(err)
				}
			}
		}
		if expired || (terminal(s, last[0]) && terminal(s, last[1])) {
			return
		}
		time.Sleep(30 * time.Second)
	}
}
