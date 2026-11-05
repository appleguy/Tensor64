package main

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/appleguy/zkit/go/atomicfile"
)

type watchReceipt struct {
	Job            string    `json:"job"`
	Host           string    `json:"host"`
	At             time.Time `json:"at"`
	Deadline       time.Time `json:"deadline"`
	CleanupSeconds int64     `json:"cleanup_seconds"`
	Done           bool      `json:"verified_absent"`
}

func watchPath(state, job string) string { return filepath.Join(state, "t64pod-watch-"+job+".json") }
func readWatch(state, job string, seconds, cleanupSeconds int64) (watchReceipt, error) {
	var w watchReceipt
	b, err := os.ReadFile(watchPath(state, job))
	if err != nil {
		return w, errors.New("independent watchdog receipt missing; start watch on another host first")
	}
	if err = json.Unmarshal(b, &w); err != nil {
		return w, err
	}
	host, err := os.Hostname()
	if err != nil {
		return w, err
	}
	now := time.Now()
	if w.Job != job || w.Host == "" || w.Host == host || w.Done || w.CleanupSeconds != cleanupSeconds || now.Sub(w.At) > 15*time.Second || w.At.After(now.Add(2*time.Second)) || w.Deadline.Before(now.Add(time.Duration(seconds-60)*time.Second)) || w.Deadline.After(now.Add(time.Duration(seconds)*time.Second)) {
		return w, errors.New("watchdog must be fresh, on another host, and cover the job within 60s startup allowance")
	}
	return w, nil
}
func (p *provider) cleanup(ctx context.Context, job string) error {
	name := "t64pod-" + job
	// Only exact campaign-owned names. List before AND after deletion handles ambiguous create responses.
	for _, collection := range []struct{ path, field string }{{"/pods", "pods"}, {"/network-volumes", "networkVolumes"}} {
		for {
			items, err := p.resources(ctx, collection.path, collection.field)
			if err != nil {
				return err
			}
			found := false
			for _, r := range items {
				if r.Name != name {
					continue
				}
				found = true
				err = p.call(ctx, "DELETE", collection.path+"/"+r.ID, nil, nil)
				var ae *apiError
				if err != nil && (!errors.As(err, &ae) || ae.status != 404) {
					return err
				}
			}
			if !found {
				break
			}
			select {
			case <-ctx.Done():
				return errors.New("cleanup deadline expired; reservation retained, further launch blocked")
			case <-time.After(time.Second):
			}
		}
	}
	return nil
}
func watch(ctx context.Context, p *provider, state, job string, deadline time.Time, cleanupSeconds int64) error {
	if !safeName.MatchString(job) {
		return errors.New("invalid job name")
	}
	if cleanupSeconds < 60 || cleanupSeconds > 3600 || deadline.Add(-time.Duration(cleanupSeconds)*time.Second).Before(time.Now()) || deadline.After(time.Now().Add(25*time.Hour)) {
		return errors.New("watch deadline must be within 25h")
	}
	if err := withinCampaign(deadline, 0); err != nil {
		return err
	}
	host, err := os.Hostname()
	if err != nil {
		return err
	}
	publish := func(done bool) error {
		b, e := json.Marshal(watchReceipt{Job: job, Host: host, At: time.Now().UTC(), Deadline: deadline, CleanupSeconds: cleanupSeconds, Done: done})
		if e != nil {
			return e
		}
		return atomicfile.Write(watchPath(state, job), append(b, '\n'), 0600)
	}
	deleteAt := deadline.Add(-time.Duration(cleanupSeconds) * time.Second)
	for time.Now().Before(deleteAt) {
		if err = publish(false); err != nil {
			return err
		}
		d := min(5*time.Second, time.Until(deleteAt))
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(d):
		}
	}
	// Watcher is independently authenticated; no launcher heartbeat is needed for expiration.
	cleanupCtx, cancel := context.WithDeadline(context.Background(), deadline)
	defer cancel()
	// Continue name-scoped sweeps through the deadline, including late creates whose
	// HTTP response was lost. A single empty list is not proof such a create failed.
	for time.Now().Before(deadline) {
		if err = p.cleanup(cleanupCtx, job); err != nil {
			return err
		}
		if err = publish(false); err != nil {
			return err
		}
		remaining := time.Until(deadline)
		if remaining <= time.Second {
			break
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(min(5*time.Second, remaining-time.Second)):
		}
	}
	if err = p.cleanup(cleanupCtx, job); err != nil {
		return err
	}
	return publish(true)
}

// quoteArg is POSIX shell syntax for one literal argv item. It is used only to generate
// the on-pod script; SSH receives fixed commands, never operator-supplied shell source.
func quoteArg(s string) string { return "'" + strings.ReplaceAll(s, "'", "'\"'\"'") + "'" }
func command(ctx context.Context, stdout, stderr io.Writer, name string, args ...string) error {
	c := exec.CommandContext(ctx, name, args...)
	c.Stdout = stdout
	c.Stderr = stderr
	c.WaitDelay = 5 * time.Second
	return c.Run()
}
func sshArgs(state string, e endpoint) ([]string, error) {
	if e.Username != "root" || e.Port < 1 || e.Port > 65535 || net.ParseIP(e.Host) == nil {
		return nil, errors.New("pod must expose direct root SSH at a literal IP")
	}
	key := filepath.Join(state, "probe_ed25519")
	if _, err := os.Stat(key); err != nil {
		return nil, err
	}
	return []string{"-i", key, "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=" + filepath.Join(state, "known_hosts"), "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2"}, nil
}
func ssh(ctx context.Context, state string, e endpoint, out, errout io.Writer, cmd string) error {
	args, err := sshArgs(state, e)
	if err != nil {
		return err
	}
	args = append(args, "-p", strconv.Itoa(e.Port), "root@"+e.Host, cmd)
	return command(ctx, out, errout, "ssh", args...)
}
func scp(ctx context.Context, state string, e endpoint, local, remote string, download bool) error {
	args, err := sshArgs(state, e)
	if err != nil {
		return err
	}
	args = append(args, "-P", strconv.Itoa(e.Port))
	peer := "root@" + e.Host + ":" + remote
	if download {
		args = append(args, peer, local)
	} else {
		args = append(args, local, peer)
	}
	return command(ctx, os.Stderr, os.Stderr, "scp", args...)
}
func workerScript(p plan) string {
	args := []string{"python", "-u", "-m", trainer, "--data-dir", "/workspace/t64/data", "--tokenizer", "/workspace/t64/tokenizer", "--save-dir", "/workspace/t64/results"}
	args = append(args, p.Args...)
	quoted := []string{}
	for _, arg := range args {
		quoted = append(quoted, quoteArg(arg))
	}
	return `#!/bin/bash
set -euo pipefail
cd /workspace/t64
mkdir -p results repo
trap 'rc=$?; cd /workspace/t64; printf "%s\n" "$rc" > results/exit-code; tar -czf results.tgz results; exit "$rc"' EXIT
sha256sum -c inputs.sha256 > results/input-verification.log
tar -xf repo.tar -C repo
nvidia-smi > results/nvidia-smi.txt
python -m venv --system-site-packages venv
venv/bin/python -m pip install --no-cache-dir numpy==2.2.6 tokenizers==0.22.1 > results/setup.log 2>&1
source venv/bin/activate
python -c 'import torch; assert torch.__version__.startswith("2.9.1"), torch.__version__; assert torch.version.cuda == "12.8", torch.version.cuda; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))' > results/stack.txt
cd repo
timeout --signal=TERM --kill-after=30s ` + strconv.FormatInt(p.TrainSeconds, 10) + ` ` + strings.Join(quoted, " ") + ` 2>&1 | tee /workspace/t64/results/trainer.log
`
}
func stage(ctx context.Context, state, dir string, e endpoint, p plan) error {
	if err := p.verifyAssets(); err != nil {
		return err
	}
	repoTar := filepath.Join(dir, "repo.tar")
	if err := command(ctx, io.Discard, os.Stderr, "git", "-C", p.Repo, "archive", "--format=tar", "--output="+repoTar, p.Source); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "worker.sh"), []byte(workerScript(p)), 0600); err != nil {
		return err
	}
	paths := map[string]string{"repo.tar": repoTar, "worker.sh": filepath.Join(dir, "worker.sh")}
	for _, a := range p.Assets {
		paths[a.Destination] = a.Path
	}
	var checks strings.Builder
	for dest, file := range paths {
		sha, err := hashFile(file)
		if err != nil {
			return err
		}
		// Re-check assets after transfer remotely against their original pins, not a new digest.
		for _, a := range p.Assets {
			if dest == a.Destination && sha != a.SHA256 {
				return fmt.Errorf("asset changed before staging: %s", dest)
			}
		}
		fmt.Fprintf(&checks, "%s  %s\n", sha, dest)
		dirCmd := "mkdir -p " + quoteArg("/workspace/t64/"+filepath.ToSlash(filepath.Dir(dest)))
		if err = ssh(ctx, state, e, io.Discard, os.Stderr, dirCmd); err != nil {
			return err
		}
		if err = scp(ctx, state, e, file, "/workspace/t64/"+dest, false); err != nil {
			return err
		}
	}
	checkPath := filepath.Join(dir, "inputs.sha256")
	if err := os.WriteFile(checkPath, []byte(checks.String()), 0600); err != nil {
		return err
	}
	return scp(ctx, state, e, checkPath, "/workspace/t64/inputs.sha256", false)
}
func unpackResults(archive, dir string) (map[string]string, error) {
	f, err := os.Open(archive)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return nil, err
	}
	defer func() { _ = gz.Close() }()
	t := tar.NewReader(gz)
	hashes := map[string]string{}
	for {
		h, e := t.Next()
		if e == io.EOF {
			break
		}
		if e != nil {
			return nil, e
		}
		name := strings.TrimSuffix(h.Name, "/")
		if name != "results" && (!strings.HasPrefix(name, "results/") || filepath.Clean(name) != name) {
			return nil, errors.New("unsafe result archive path")
		}
		file := filepath.Join(dir, name)
		if h.Typeflag == tar.TypeDir {
			if err = os.MkdirAll(file, 0700); err != nil {
				return nil, err
			}
			continue
		}
		if h.Typeflag != tar.TypeReg || h.Size < 0 || h.Size > 100<<30 {
			return nil, errors.New("unsafe result archive entry")
		}
		if err = os.MkdirAll(filepath.Dir(file), 0700); err != nil {
			return nil, err
		}
		out, e := os.OpenFile(file, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		if e != nil {
			return nil, e
		}
		_, copyErr := io.Copy(out, t)
		closeErr := out.Close()
		if copyErr != nil {
			return nil, copyErr
		}
		if closeErr != nil {
			return nil, closeErr
		}
		sha, e := hashFile(file)
		if e != nil {
			return nil, e
		}
		hashes[name] = sha
	}
	return hashes, nil
}
func execute(ctx context.Context, p *provider, l *ledger, state, resultRoot, job string, arm plan, q quote) (retErr error) {
	if !safeName.MatchString(job) {
		return errors.New("invalid job")
	}
	if err := arm.verifyAssets(); err != nil {
		return err
	}
	preflightCtx, preflightCancel := context.WithTimeout(ctx, 30*time.Second)
	sourceErr := command(preflightCtx, io.Discard, os.Stderr, "git", "-C", arm.Repo, "cat-file", "-e", arm.Source+"^{commit}")
	preflightCancel()
	if sourceErr != nil {
		return errors.New("pinned source commit unavailable locally")
	}
	if _, err := os.Stat(filepath.Join(state, "probe_ed25519")); err != nil {
		return errors.New("existing probe SSH private key missing")
	}
	pub, err := os.ReadFile(filepath.Join(state, "probe_ed25519.pub"))
	if err != nil || !strings.HasPrefix(string(pub), "ssh-ed25519 ") {
		return errors.New("existing probe SSH public key missing/invalid")
	}
	if err := withinCampaign(time.Now(), q.WallSeconds+60); err != nil {
		return err
	}
	if !arm.TermsVerified {
		return errors.New("paid run requires verified account cost bounds in cost_terms_evidence; quote templates are not launch recipes")
	}
	w, err := readWatch(state, job, q.WallSeconds, arm.TeardownSeconds)
	if err != nil {
		return err
	}
	if _, ok := l.Jobs[job]; ok {
		return errors.New("job name already used; never reuse reservation IDs")
	}
	if err = l.admit(q.Maximum); err != nil {
		return err
	}
	dir := filepath.Join(resultRoot, job)
	if err = os.Mkdir(dir, 0700); err != nil {
		return err
	}
	if err = writeJSON(filepath.Join(dir, "arm.json"), arm); err != nil {
		return err
	}
	if err = writeJSON(filepath.Join(dir, "quote.json"), q); err != nil {
		return err
	}
	if err = l.append(event{Kind: "reserve", Job: job, Amount: q.Maximum, Deadline: w.Deadline}); err != nil {
		return err
	}
	uncertainCreate := false
	// Cancel work if the independent watcher disappears. Always join the monitor on return.
	monitoredCtx, stopMonitor := context.WithCancel(ctx)
	monitorDone := make(chan struct{})
	go func() {
		defer close(monitorDone)
		ticker := time.NewTicker(5 * time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-monitoredCtx.Done():
				return
			case <-ticker.C:
				b, e := os.ReadFile(watchPath(state, job))
				var current watchReceipt
				if e != nil || json.Unmarshal(b, &current) != nil || current.Job != w.Job || current.Host != w.Host || !current.Deadline.Equal(w.Deadline) || current.Done || time.Since(current.At) > 15*time.Second {
					stopMonitor()
					return
				}
			}
		}
	}()
	defer func() { stopMonitor(); <-monitorDone }()
	defer func() {
		cleanupCtx, cancel := context.WithTimeout(context.Background(), time.Duration(arm.TeardownSeconds)*time.Second)
		defer cancel()
		cleanupErr := p.cleanup(cleanupCtx, job)
		if cleanupErr == nil && uncertainCreate {
			cleanupErr = errors.New("ambiguous create: reservation retained until watchdog deadline; run reap afterward")
		}
		if cleanupErr == nil {
			cleanupErr = l.append(event{Kind: "close", Job: job})
		}
		receipt := map[string]any{"job": job, "label": arm.Label, "residuals": arm.Residuals, "teardown_api_verified": cleanupErr == nil, "reserved_usd": q.Maximum, "source_sha": arm.Source, "result": "complete"}
		if cleanupErr != nil {
			receipt["cleanup_error"] = cleanupErr.Error()
		}
		if retErr != nil {
			receipt["result"] = "failed"
			receipt["error"] = retErr.Error()
		}
		retErr = errors.Join(retErr, cleanupErr, writeJSON(filepath.Join(dir, "receipt.json"), receipt))
	}()
	name := "t64pod-" + job
	workCtx, cancel := context.WithDeadline(monitoredCtx, w.Deadline.Add(-time.Duration(arm.TransferSeconds+arm.TeardownSeconds)*time.Second))
	defer cancel()
	var vol resource
	if err = p.call(workCtx, "POST", "/network-volumes", map[string]any{"name": name, "dataCenter": q.DataCenter, "size": arm.VolumeGB, "type": "STANDARD"}, &vol); err != nil {
		uncertainCreate = true
		return err
	}
	if vol.ID == "" {
		uncertainCreate = true
		return errors.New("create volume returned no ID; cleanup by journaled name")
	}
	if err = l.append(event{Kind: "attach", Job: job, Volume: vol.ID}); err != nil {
		return err
	}
	var created pod
	body := map[string]any{"name": name, "image": arm.Image, "disk": arm.DiskGB, "cloud": "SECURE", "dataCenterIds": []string{q.DataCenter}, "gpu": map[string]any{"id": q.GPU, "count": 1, "minCudaVersion": "12.8"}, "startSsh": true, "ports": []string{"22/tcp"}, "env": map[string]string{"PUBLIC_KEY": strings.TrimSpace(string(pub))}, "mounts": map[string]any{"network": []map[string]string{{"volumeId": vol.ID, "path": "/workspace/t64"}}}}
	// Never retry a create, including transport errors. Deferred name-scoped cleanup resolves ambiguity.
	if err = p.call(workCtx, "POST", "/pods", body, &created); err != nil {
		uncertainCreate = true
		return err
	}
	if created.ID == "" {
		uncertainCreate = true
		return errors.New("create pod returned no ID; cleanup by journaled name")
	}
	if err = l.append(event{Kind: "attach", Job: job, Pod: created.ID}); err != nil {
		return err
	}
	var e endpoint
	setupEnd := time.Now().Add(time.Duration(arm.SetupSeconds) * time.Second)
	for {
		var current pod
		if err = p.call(workCtx, "GET", "/pods/"+created.ID, nil, &current); err != nil {
			return err
		}
		if current.Cost > q.Hourly {
			return errors.New("pod hourly price exceeds quote; terminating immediately")
		}
		if current.Status == "RUNNING" && current.SSH.Direct != nil {
			if current.Cost <= 0 {
				return errors.New("pod price missing")
			}
			e = *current.SSH.Direct
			break
		}
		if time.Now().After(setupEnd) {
			return errors.New("pod direct SSH setup timed out")
		}
		select {
		case <-workCtx.Done():
			return workCtx.Err()
		case <-time.After(5 * time.Second):
		}
	}
	if err = stage(workCtx, state, dir, e, arm); err != nil {
		return err
	}
	log, err := os.OpenFile(filepath.Join(dir, "stream.log"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	trainErr := ssh(workCtx, state, e, io.MultiWriter(os.Stdout, log), io.MultiWriter(os.Stderr, log), "bash /workspace/t64/worker.sh")
	closeErr := log.Close()
	pullCtx, pullCancel := context.WithDeadline(ctx, w.Deadline.Add(-time.Duration(arm.TeardownSeconds)*time.Second))
	defer pullCancel()
	pullErr := scp(pullCtx, state, e, filepath.Join(dir, "results.tgz"), "/workspace/t64/results.tgz", true)
	if pullErr == nil {
		hashes, e := unpackResults(filepath.Join(dir, "results.tgz"), dir)
		if e != nil {
			pullErr = e
		} else {
			pullErr = writeJSON(filepath.Join(dir, "result-sha256.json"), hashes)
		}
	}
	return errors.Join(trainErr, closeErr, pullErr)
}
func writeJSON(file string, v any) error {
	if err := os.MkdirAll(filepath.Dir(file), 0700); err != nil {
		return err
	}
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return atomicfile.Write(file, append(b, '\n'), 0600)
}
