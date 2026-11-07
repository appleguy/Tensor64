package main

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
func reply(t *testing.T, w io.Writer, body string) {
	t.Helper()
	_, err := io.WriteString(w, body)
	must(t, err)
}

func usd(t *testing.T, s string) USD {
	t.Helper()
	u, err := money(s)
	if err != nil {
		t.Fatal(err)
	}
	return u
}
func fixturePlan(t *testing.T) plan {
	t.Helper()
	p, err := loadPlan("g2b-quote.json")
	if err != nil {
		t.Fatal(err)
	}
	return p
}
func fixtureGPU(id, rate string, available bool) gpu {
	g := gpu{ID: id, Availability: "NONE"}
	g.Price.Secure, _ = money(rate)
	if available {
		g.Availability = "LOW"
		g.DataCenters = append(g.DataCenters, struct {
			ID           string `json:"id"`
			Availability string `json:"availability"`
		}{"EU-RO-1", "LOW"})
	}
	return g
}
func fixtureMeasurements() []measurement {
	return []measurement{{GPU: "NVIDIA GeForce RTX 4090", PositionsPerSecond: 327900, Measured: true, Evidence: "ladder:30", Workload: "L255"}}
}
func fakeProvider(t *testing.T, h http.HandlerFunc, writes bool) *provider {
	t.Helper()
	server := httptest.NewServer(h)
	t.Cleanup(server.Close)
	return &provider{base: server.URL, key: "secret-test-key", client: server.Client(), writes: writes}
}
func TestMoneyFixtures(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want USD
	}{{"0", 0}, {"7.860637132078409", 7860638}, {"0.0000000001", 1}, {"92.139362", 92139362}, {"1e-6", 1}} {
		got, err := money(tc.in)
		if err != nil || got != tc.want {
			t.Fatalf("%s: %v %v", tc.in, got, err)
		}
	}
	for _, s := range []string{"", "-1", "NaN", "1000001"} {
		if _, err := money(s); err == nil {
			t.Fatalf("accepted %q", s)
		}
	}
}
func TestHardStopFixtures(t *testing.T) {
	l := &ledger{Spent: usd(t, "7.860638"), Jobs: map[string]reservation{}, Events: 1}
	if err := l.admit(usd(t, "92.139362")); err != nil {
		t.Fatal(err)
	}
	if err := l.admit(usd(t, "92.139363")); err == nil {
		t.Fatal("one microdollar over cap admitted")
	}
	if err := l.admit(0); err == nil {
		t.Fatal("zero quote admitted")
	}
	l.Spent = capUSD
	if err := l.admit(1); err == nil {
		t.Fatal("exhausted cap admitted")
	}
	l.Spent = 0
	l.Jobs["crashed"] = reservation{Amount: 1}
	if err := l.admit(1); err == nil {
		t.Fatal("unresolved reservation admitted")
	}
}
func TestAppendOnlyLedgerArithmetic(t *testing.T) {
	state := t.TempDir()
	l, err := openLedger(state)
	if err != nil {
		t.Fatal(err)
	}
	if _, err = openLedger(state); err == nil {
		t.Fatal("concurrent writer admitted")
	}
	add := func(e event) {
		t.Helper()
		if err := l.append(e); err != nil {
			t.Fatal(err)
		}
	}
	add(event{Kind: "reconcile", Amount: usd(t, "7.860638")})
	add(event{Kind: "reserve", Job: "first", Amount: usd(t, "5"), Deadline: time.Now().Add(time.Hour)})
	before, _ := os.ReadFile(filepath.Join(state, "t64pod-ledger.jsonl"))
	if err = l.append(event{Kind: "reserve", Job: "first", Amount: 1, Deadline: time.Now()}); err == nil {
		t.Fatal("duplicate reservation accepted")
	}
	after, _ := os.ReadFile(filepath.Join(state, "t64pod-ledger.jsonl"))
	if string(before) != string(after) {
		t.Fatal("failed operation changed ledger")
	}
	// Provider already billed $3 while active; closing protects the $5 envelope, without adding it twice.
	add(event{Kind: "reconcile", Amount: usd(t, "10.860638")})
	add(event{Kind: "close", Job: "first"})
	if l.Spent != usd(t, "12.860638") || l.active() != 0 {
		t.Fatalf("bad close arithmetic %v", l.Spent)
	}
	add(event{Kind: "reconcile", Amount: usd(t, "11")})
	if l.Spent != usd(t, "12.860638") {
		t.Fatal("delayed billing freed protected funds")
	}
	l.Close()
	l, err = openLedger(state)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if l.Spent != usd(t, "12.860638") || !l.Jobs["first"].Closed {
		t.Fatal("replay changed state")
	}
}
func TestTornLedgerRefused(t *testing.T) {
	state := t.TempDir()
	if err := os.WriteFile(filepath.Join(state, "t64pod-ledger.jsonl"), []byte(`{"version":1`), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := openLedger(state); err == nil {
		t.Fatal("torn append accepted")
	}
}
func TestOrphanFixtures(t *testing.T) {
	if err := (inventory{}).empty(); err != nil {
		t.Fatal(err)
	}
	for _, v := range []inventory{{Pods: []resource{{ID: "old"}}}, {Volumes: []resource{{ID: "disk"}}}, {Globals: []resource{{ID: "global"}}}} {
		if v.empty() == nil {
			t.Fatal("orphan accepted")
		}
	}
}
func TestMeasuredGPUSelection(t *testing.T) {
	p := fixturePlan(t)
	ms := fixtureMeasurements()
	ms = append(ms, measurement{GPU: "NVIDIA H100 PCIe", PositionsPerSecond: 900000, Measured: false, Evidence: "projection", Workload: "L255"})
	cat := []gpu{fixtureGPU("NVIDIA GeForce RTX 4090", "0.89", true), fixtureGPU("NVIDIA H100 PCIe", "0.10", true)}
	q, err := makeQuote(p, cat, ms, usd(t, "7.860638"))
	if err != nil {
		t.Fatal(err)
	}
	if q.GPU != "NVIDIA GeForce RTX 4090" {
		t.Fatal("selected unmeasured H100")
	}
	if q.Maximum != usd(t, "5.895667") {
		t.Fatalf("quote arithmetic changed: %s", q.Maximum)
	}
	ms[1].Measured = true
	q, err = makeQuote(p, cat, ms, 0)
	if err != nil || q.GPU != "NVIDIA H100 PCIe" {
		t.Fatalf("did not select measured better value: %+v %v", q, err)
	}
	cat[1].Availability = "NONE"
	q, err = makeQuote(p, cat, ms, 0)
	if err != nil || q.GPU != "NVIDIA GeForce RTX 4090" {
		t.Fatal("selected unavailable H100")
	}
	cat[0].Availability = "NONE"
	if _, err = makeQuote(p, cat, ms, 0); err == nil {
		t.Fatal("no stock admitted")
	}
}
func TestAlarmAndCampaignCutoff(t *testing.T) {
	p := fixturePlan(t)
	cat := []gpu{fixtureGPU("NVIDIA GeForce RTX 4090", "0.89", true)}
	q, err := makeQuote(p, cat, fixtureMeasurements(), usd(t, "79"))
	if err != nil || !q.Alarm {
		t.Fatal("$80 alarm missing")
	}
	end, _ := time.Parse(time.RFC3339, cutoff)
	if withinCampaign(end.Add(-time.Hour), 3600) == nil {
		t.Fatal("campaign cutoff admitted")
	}
}
func TestProviderBillingShapeAndAuth(t *testing.T) {
	p := fakeProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer secret-test-key" {
			t.Error("missing auth")
		}
		if r.URL.Query().Get("lastN") != "100" || r.URL.Query().Get("bucketSize") != "year" {
			t.Error("not lifetime billing")
		}
		reply(t, w, `{"records":[{"totalAmount":7.860637132078409}],"metadata":{"query":{"startTime":"1927-01-01T00:00:00Z","endTime":"2027-01-01T00:00:00Z"},"recordCount":1,"totals":{"totalAmount":7.860637132078409}}}`)
	}, false)
	got, err := p.billing(context.Background())
	if err != nil || got != usd(t, "7.860638") {
		t.Fatalf("billing: %s %v", got, err)
	}
	if err = p.call(context.Background(), "POST", "/pods", nil, nil); err == nil {
		t.Fatal("read-only provider allowed mutation")
	}
}
func TestBadBillingFailsClosed(t *testing.T) {
	for _, body := range []string{`{}`, `{"records":[],"metadata":{"query":{"startTime":"2026-10-01T00:00:00Z","endTime":"2027-01-01T00:00:00Z"},"recordCount":0,"totals":{"totalAmount":0}}}`, `{"records":[{"totalAmount":1}],"metadata":{"query":{"startTime":"1927-01-01T00:00:00Z","endTime":"2027-01-01T00:00:00Z"},"recordCount":1,"totals":{"totalAmount":2}}}`} {
		p := fakeProvider(t, func(w http.ResponseWriter, _ *http.Request) { reply(t, w, body) }, false)
		if _, err := p.billing(context.Background()); err == nil {
			t.Fatalf("accepted bad billing: %s", body)
		}
	}
}
func TestPaginationAndRedaction(t *testing.T) {
	p := fakeProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/secret" {
			w.WriteHeader(403)
			reply(t, w, "secret-test-key")
			return
		}
		if r.URL.Query().Get("cursor") == "next" {
			reply(t, w, `{"pods":[{"id":"orphan"}],"pagination":{"hasNextPage":false,"nextCursor":null}}`)
			return
		}
		reply(t, w, `{"pods":[],"pagination":{"hasNextPage":true,"nextCursor":"next"}}`)
	}, false)
	items, err := p.resources(context.Background(), "/pods", "pods")
	if err != nil || len(items) != 1 {
		t.Fatalf("missed second-page orphan: %v %v", items, err)
	}
	err = p.call(context.Background(), "GET", "/secret", nil, nil)
	if err == nil || strings.Contains(err.Error(), "secret-test-key") {
		t.Fatal("provider error exposed secret")
	}
}
func TestCleanupOnlyOwnedAndVerifiesAbsence(t *testing.T) {
	owned := true
	deletes := 0
	lists := 0
	p := fakeProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Method == "DELETE" {
			if r.URL.Path != "/pods/ours" {
				t.Errorf("deleted unrelated resource: %s", r.URL.Path)
			}
			deletes++
			owned = false
			w.WriteHeader(204)
			return
		}
		if r.URL.Path == "/network-volumes" {
			reply(t, w, `{"networkVolumes":[{"id":"other-volume","name":"keep"}],"pagination":{"hasNextPage":false}}`)
			return
		}
		lists++
		items := []resource{{ID: "theirs", Name: "keep"}}
		if owned {
			items = append(items, resource{ID: "ours", Name: "t64pod-fixture"})
		}
		must(t, json.NewEncoder(w).Encode(map[string]any{"pods": items, "pagination": map[string]any{"hasNextPage": false}}))
	}, true)
	if err := p.cleanup(context.Background(), "fixture"); err != nil {
		t.Fatal(err)
	}
	if deletes != 1 || lists < 2 {
		t.Fatalf("cleanup not verified: %d deletes %d lists", deletes, lists)
	}
}
func TestWatchdogGate(t *testing.T) {
	state := t.TempDir()
	host, _ := os.Hostname()
	now := time.Now().UTC()
	w := watchReceipt{Job: "fixture", Host: host, At: now, Deadline: now.Add(time.Hour), CleanupSeconds: 300}
	if err := writeJSON(watchPath(state, "fixture"), w); err != nil {
		t.Fatal(err)
	}
	if _, err := readWatch(state, "fixture", 3600, 300); err == nil {
		t.Fatal("same-host watcher accepted")
	}
	w.Host = "independent-host"
	w.Deadline = now.Add(3590 * time.Second)
	must(t, writeJSON(watchPath(state, "fixture"), w))
	if _, err := readWatch(state, "fixture", 3600, 300); err != nil {
		t.Fatal(err)
	}
	w.At = now.Add(-time.Minute)
	must(t, writeJSON(watchPath(state, "fixture"), w))
	if _, err := readWatch(state, "fixture", 3600, 300); err == nil {
		t.Fatal("stale watcher accepted")
	}
}
func TestAssetAndShellSafety(t *testing.T) {
	p := fixturePlan(t)
	p.Source = strings.Repeat("a", 40)
	tok := filepath.Join(t.TempDir(), "tokenizer.json")
	must(t, os.WriteFile(tok, []byte("tokenizer"), 0600))
	sha, _ := hashFile(tok)
	p.Assets = []asset{{Path: tok, Destination: "tokenizer/tokenizer.json", SHA256: sha, Role: "tokenizer"}, {Path: tok, Destination: "data/train.bin", SHA256: sha, Role: "train"}}
	if err := p.verifyAssets(); err != nil {
		t.Fatal(err)
	}
	p.Assets[1].Role = "lockbox"
	if p.verifyAssets() == nil {
		t.Fatal("lockbox asset accepted")
	}
	p.Assets[1].Role = "train"
	p.Assets[1].Destination = "../escape"
	if p.verifyAssets() == nil {
		t.Fatal("path traversal accepted")
	}
	payload := "a b ' \" $HOME $(touch PWNED) `touch PWNED` ; &\nnext"
	cmd := exec.Command("/bin/bash", "-c", "printf '%s' "+quoteArg(payload))
	cmd.Dir = t.TempDir()
	b, err := cmd.Output()
	if err != nil || string(b) != payload {
		t.Fatalf("literal argv changed: %q %v", b, err)
	}
	if _, err = os.Stat(filepath.Join(cmd.Dir, "PWNED")); !os.IsNotExist(err) {
		t.Fatal("shell injection")
	}
}
func TestResultArchiveRejectsTraversal(t *testing.T) {
	file := filepath.Join(t.TempDir(), "results.tgz")
	f, _ := os.Create(file)
	gz := gzip.NewWriter(f)
	tr := tar.NewWriter(gz)
	must(t, tr.WriteHeader(&tar.Header{Name: "results/../../escape", Size: 1, Mode: 0600}))
	reply(t, tr, "x")
	must(t, tr.Close())
	must(t, gz.Close())
	must(t, f.Close())
	if _, err := unpackResults(file, t.TempDir()); err == nil {
		t.Fatal("unsafe archive accepted")
	}
}

func TestAmbiguousCreateRetainsReservationWithoutRetry(t *testing.T) {
	p := fixturePlan(t)
	p.TermsVerified = true
	repo, err := exec.Command("git", "rev-parse", "--show-toplevel").Output()
	if err != nil {
		t.Fatal(err)
	}
	p.Repo = strings.TrimSpace(string(repo))
	sha, err := exec.Command("git", "rev-parse", "HEAD").Output()
	if err != nil {
		t.Fatal(err)
	}
	p.Source = strings.TrimSpace(string(sha))
	state := t.TempDir()
	data := filepath.Join(state, "input.bin")
	must(t, os.WriteFile(data, []byte("fixture only"), 0600))
	dataSHA, _ := hashFile(data)
	p.Assets = []asset{{Path: data, Destination: "data/train.bin", Role: "train", SHA256: dataSHA}, {Path: data, Destination: "tokenizer/tokenizer.json", Role: "tokenizer", SHA256: dataSHA}}
	must(t, os.WriteFile(filepath.Join(state, "probe_ed25519"), []byte("fixture only"), 0600))
	must(t, os.WriteFile(filepath.Join(state, "probe_ed25519.pub"), []byte("ssh-ed25519 fixture-only"), 0600))
	deadline := time.Now().UTC().Add(time.Duration(p.seconds()+30) * time.Second)
	if err = writeJSON(watchPath(state, "ambiguous"), watchReceipt{Job: "ambiguous", Host: "independent-fixture-host", At: time.Now().UTC(), Deadline: deadline, CleanupSeconds: p.TeardownSeconds}); err != nil {
		t.Fatal(err)
	}
	l, err := openLedger(state)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	if err = l.append(event{Kind: "reconcile", Amount: usd(t, "7.860638")}); err != nil {
		t.Fatal(err)
	}
	creates := 0
	api := fakeProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/catalog/gpus" {
			reply(t, w, `{"gpus":[{"id":"NVIDIA GeForce RTX 4090","price":{"secure":"0.89"},"availability":"LOW","dataCenters":[{"id":"EU-RO-1","availability":"LOW"}]}]}`)
			return
		}
		if r.Method == "POST" {
			creates++
			w.WriteHeader(503)
			reply(t, w, "response contains secret-test-key and is suppressed")
			return
		}
		field := "pods"
		if r.URL.Path == "/network-volumes" {
			field = "networkVolumes"
		}
		must(t, json.NewEncoder(w).Encode(map[string]any{field: []resource{}, "pagination": map[string]bool{"hasNextPage": false}}))
	}, true)
	q := quote{Maximum: usd(t, "5"), WallSeconds: p.seconds() + 60, Hourly: usd(t, "0.89"),
		GPUCost: usd(t, "5"), GPU: "NVIDIA GeForce RTX 4090", measurements: fixtureMeasurements()}
	err = execute(context.Background(), api, l, state, t.TempDir(), "ambiguous", p, q)
	if err == nil || !strings.Contains(err.Error(), "ambiguous create") || strings.Contains(err.Error(), "secret-test-key") {
		t.Fatalf("unexpected outcome: %v", err)
	}
	if creates != 1 || l.active() != q.Maximum || l.Jobs["ambiguous"].Closed {
		t.Fatal("ambiguous create retried or reservation released")
	}
}

func TestGPUPreferenceFallbackBudgetAndUnknownMeasurement(t *testing.T) {
	p := fixturePlan(t)
	p.Kind = "experiment"
	p.GPUs = []string{"NVIDIA RTX 5090", "NVIDIA GeForce RTX 4090"}
	p.Command = []string{"python", "-u", "-c", "print('ok')"}
	p.Args = nil
	cat := []gpu{fixtureGPU("NVIDIA RTX 5090", "1.19", true), fixtureGPU("NVIDIA GeForce RTX 4090", "0.89", true)}
	q, err := makeQuote(p, cat, nil, usd(t, "7.860638"))
	must(t, err)
	if q.GPU != "NVIDIA RTX 5090" {
		t.Fatal("ignored explicit preference")
	}
	if q.PositionsPerSecond != 0 || q.GPUCost != prorate(usd(t, "1.19"), 1, q.WallSeconds, 3600) {
		t.Fatal("unmeasured quote not wall-time bounded")
	}
	p.MaxJob = q.Maximum - 1
	if _, err = makeQuote(p, cat, nil, 0); err == nil {
		t.Fatal("per-job cap breached")
	}
	p.MaxJob = 0
	cat[0].Availability = "NONE"
	q, err = makeQuote(p, cat, nil, 0)
	must(t, err)
	if q.GPU != "NVIDIA GeForce RTX 4090" || q.GPUCost != prorate(usd(t, "1.19"), 1, q.WallSeconds, 3600) {
		t.Fatal("NONE fallback lost reserve envelope")
	}
}
func TestExperimentKindLiteralArgv(t *testing.T) {
	p := fixturePlan(t)
	p.Kind = "experiment"
	p.Args = nil
	p.Command = []string{"python", "-u", "-c", `print("literal; $(touch PWNED)")`}
	p.Assets = nil
	p.Source = strings.Repeat("a", 40)
	if err := p.validate(true); err != nil {
		t.Fatal(err)
	}
	script := workerScript(p)
	if !strings.Contains(script, quoteArg(p.Command[3])) || strings.Contains(script, "train_t64cs") {
		t.Fatal("experiment command did not remain literal")
	}
}
func TestDefinitiveFallbackAndServiceBody(t *testing.T) {
	p := fixturePlan(t)
	p.Kind = "serve"
	p.Label = "SERVE"
	p.Residuals = nil
	p.Positions = 0
	p.GPUs = []string{"NVIDIA GeForce RTX 4090"}
	p.Image = "vllm/vllm-openai:v0.30.0-cu129"
	p.ServeEngine = "vllm"
	p.Model = "Qwen/Qwen3-4B-AWQ"
	p.Repo = ""
	p.Source = ""
	p.Args = nil
	p.Assets = nil
	p.VolumeGB = 0
	must(t, p.validate(true))
	cat := []gpu{fixtureGPU("NVIDIA GeForce RTX 4090", "0.89", true)}
	cat[0].DataCenters = append(cat[0].DataCenters, struct {
		ID           string `json:"id"`
		Availability string `json:"availability"`
	}{"US-IL-1", "LOW"})
	q, err := makeQuote(p, cat, nil, 0)
	must(t, err)
	state := t.TempDir()
	l, err := openLedger(state)
	must(t, err)
	defer l.Close()
	must(t, l.append(event{Kind: "reconcile", Amount: 0}))
	must(t, l.append(event{Kind: "reserve", Job: "serve-test", Amount: q.Maximum, Deadline: time.Now().Add(time.Hour)}))
	attempts, cleanups := 0, 0
	api := fakeProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/catalog/gpus" {
			must(t, json.NewEncoder(w).Encode(map[string]any{"gpus": cat}))
			return
		}
		if r.Method == "POST" && r.URL.Path == "/pods" {
			attempts++
			var body map[string]any
			must(t, json.NewDecoder(r.Body).Decode(&body))
			if body["ports"] == nil || !strings.Contains(body["args"].(string), "--api-key ephemeral-test") {
				t.Error("missing protected public service port")
			}
			if attempts == 1 {
				w.WriteHeader(409)
				return
			}
			reply(t, w, `{"id":"pod-test-123","name":"t64pod-serve-test"}`)
			return
		}
		if r.URL.Path == "/pods" || r.URL.Path == "/network-volumes" {
			cleanups++
			field := "pods"
			if r.URL.Path == "/network-volumes" {
				field = "networkVolumes"
			}
			must(t, json.NewEncoder(w).Encode(map[string]any{field: []resource{}, "pagination": map[string]any{"hasNextPage": false}}))
			return
		}
		t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
	}, true)
	created, _, unknown, err := api.createWithFallback(context.Background(), l, p, q, "serve-test", "", "ephemeral-test")
	must(t, err)
	if unknown || created.ID != "pod-test-123" || attempts != 2 || cleanups < 2 {
		t.Fatal("definitive placement fallback failed")
	}
}
func TestOpenAIProxyCompletionRequiresBearer(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer ephemeral-test" {
			t.Error("missing ephemeral bearer")
		}
		if r.URL.Path != "/v1/chat/completions" {
			t.Error("wrong API path")
		}
		reply(t, w, `{"choices":[{"message":{"content":"connected"}}]}`)
	}))
	defer server.Close()
	got, err := probeCompletion(context.Background(), server.URL+"/v1", "ephemeral-test", "Qwen/Qwen3-4B-AWQ")
	must(t, err)
	if got != "connected" {
		t.Fatal("did not confirm completion")
	}
}
func TestWatcherHostBoundReceipt(t *testing.T) {
	state := t.TempDir()
	w := watchReceipt{Job: "test", Host: "WRX80", At: time.Now().UTC(), Deadline: time.Now().Add(time.Hour), CleanupSeconds: 180}
	must(t, writeJSON(watchPath(state, "test"), w))
	if !watcherAlive(state, "test", w) {
		t.Fatal("valid independent heartbeat rejected")
	}
	w.Host = "mac.local"
	if watcherAlive(state, "test", w) {
		t.Fatal("unexpected watchdog host accepted")
	}
}

func TestPodBillingProviderAndLedgerActual(t *testing.T) {
	state := t.TempDir()
	l, err := openLedger(state)
	must(t, err)
	defer l.Close()
	must(t, l.append(event{Kind: "reconcile", Amount: usd(t, "7.86")}))
	must(t, l.append(event{Kind: "reserve", Job: "billed-fixture", Amount: usd(t, "0.80"), Deadline: time.Now().Add(time.Hour)}))
	must(t, l.append(event{Kind: "attach", Job: "billed-fixture", Pod: "pod-test-123"}))
	must(t, l.append(event{Kind: "close", Job: "billed-fixture"}))
	before := l.Floor
	billed := false
	p := fakeProvider(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/billing/pods" || r.URL.Query().Get("podId") != "pod-test-123" {
			t.Error("wrong billing query")
		}
		if !billed {
			reply(t, w, `{"records":[],"metadata":{"recordCount":0,"totals":{"totalAmount":"0"}}}`)
		} else {
			reply(t, w, `{"records":[{"podId":"pod-test-123","totalAmount":"0.009157"}],"metadata":{"recordCount":1,"totals":{"totalAmount":"0.009157"}}}`)
		}
	}, false)
	amount, posted, err := p.podBilling(context.Background(), "pod-test-123")
	must(t, err)
	if posted || amount != 0 {
		t.Fatal("treated pending billing as settled")
	}
	billed = true
	amount, posted, err = p.podBilling(context.Background(), "pod-test-123")
	must(t, err)
	if !posted || amount != usd(t, "0.009157") {
		t.Fatal("incorrect precise billed amount")
	}
	must(t, l.recordActual("billed-fixture", amount))
	if !l.Jobs["billed-fixture"].Billed || l.Jobs["billed-fixture"].Actual != amount || l.Floor < before {
		t.Fatal("actual billing not journaled or consumed conservative envelope")
	}
	must(t, l.recordActual("billed-fixture", amount))
}
func TestGGUFExplicitQuantPreventsBF16Fallback(t *testing.T) {
	p := fixturePlan(t)
	p.Kind = "serve"
	p.Label = "SERVE"
	p.Positions = 0
	p.VolumeGB = 0
	p.Repo = ""
	p.Source = ""
	p.Assets = nil
	p.Args = nil
	p.Image = "ghcr.io/ggml-org/llama.cpp:server-cuda"
	p.ServeEngine = "llama"
	p.Model = "bartowski/SmolLM2-360M-Instruct-GGUF"
	if p.validate(true) == nil {
		t.Fatal("allowing implicit GGUF quant")
	}
	p.GGUFQuant = "Q4_K_M"
	must(t, p.validate(true))
	body := podBody(p, "job", gpuChoice{ID: "gpu", DataCenter: "dc"}, "", "ephemeral", "")
	if !strings.Contains(body["args"].(string), "-hf bartowski/SmolLM2-360M-Instruct-GGUF:Q4_K_M") {
		t.Fatal("quant not pinned")
	}
}
