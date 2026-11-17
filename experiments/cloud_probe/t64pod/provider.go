package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const apiURL = "https://api.runpod.io/v2"

type provider struct {
	base, key string
	client    *http.Client
	writes    bool
}
type apiError struct {
	status int
	path   string
}

func (e *apiError) Error() string {
	return fmt.Sprintf("Runpod %s: HTTP %d (response suppressed)", e.path, e.status)
}
func newProvider(state string, writes bool) (*provider, error) {
	b, err := os.ReadFile(filepath.Join(state, "api_key"))
	if err != nil {
		return nil, errors.New("runpod API key: missing/unreadable in state directory")
	}
	key := strings.TrimSpace(string(b))
	if key == "" || strings.ContainsAny(key, "\r\n") {
		return nil, errors.New("runpod API key: empty/invalid")
	}
	return &provider{base: apiURL, key: key, client: &http.Client{Timeout: 30 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}, writes: writes}, nil
}
func (p *provider) call(ctx context.Context, method, path string, body, out any) error {
	if method != http.MethodGet && !p.writes {
		return errors.New("read-only provider: mutation refused")
	}
	var buf bytes.Buffer
	if body != nil {
		if err := json.NewEncoder(&buf).Encode(body); err != nil {
			return err
		}
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	r, err := http.NewRequestWithContext(ctx, method, p.base+path, &buf)
	if err != nil {
		return errors.New("invalid Runpod request")
	}
	r.Header.Set("Authorization", "Bearer "+p.key)
	r.Header.Set("Content-Type", "application/json")
	resp, err := p.client.Do(r)
	if err != nil {
		return fmt.Errorf("runpod %s: transport failed", strings.Split(path, "?")[0])
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return &apiError{resp.StatusCode, strings.Split(path, "?")[0]}
	}
	if out == nil {
		_, err = io.Copy(io.Discard, resp.Body)
		return err
	}
	d := json.NewDecoder(io.LimitReader(resp.Body, 32<<20))
	d.UseNumber()
	if err = d.Decode(out); err != nil {
		return fmt.Errorf("runpod %s: invalid JSON", strings.Split(path, "?")[0])
	}
	return nil
}

type resource struct {
	ID   string `json:"id"`
	Name string `json:"name"`
}
type endpoint struct {
	Host     string `json:"host"`
	Port     int    `json:"port"`
	Username string `json:"username"`
}
type pod struct {
	resource
	Status    string `json:"status"`
	Cost      USD    `json:"cost"`
	CostPerHr USD    `json:"costPerHr"`
	SSH       struct {
		Direct *endpoint `json:"direct"`
	} `json:"ssh"`
}

func (p pod) hourly() USD {
	if p.Cost > 0 {
		return p.Cost
	}
	return p.CostPerHr
}
func (p *provider) resources(ctx context.Context, path, field string) ([]resource, error) {
	var all []resource
	cursor := ""
	seen := map[string]bool{}
	for page := 0; page < 1000; page++ {
		var data map[string]json.RawMessage
		u := path
		if cursor != "" {
			u += "?cursor=" + url.QueryEscape(cursor)
		}
		if err := p.call(ctx, "GET", u, nil, &data); err != nil {
			return nil, err
		}
		var items []resource
		if data[field] == nil || string(data[field]) == "null" {
			return nil, fmt.Errorf("runpod %s: missing %s", path, field)
		}
		if err := json.Unmarshal(data[field], &items); err != nil {
			return nil, err
		}
		for _, item := range items {
			if item.ID == "" {
				return nil, errors.New("resource missing id")
			}
		}
		all = append(all, items...)
		var pg struct {
			HasNextPage *bool   `json:"hasNextPage"`
			NextCursor  *string `json:"nextCursor"`
		}
		if err := json.Unmarshal(data["pagination"], &pg); err != nil || pg.HasNextPage == nil {
			return nil, errors.New("missing resource pagination")
		}
		if !*pg.HasNextPage {
			return all, nil
		}
		if pg.NextCursor == nil || *pg.NextCursor == "" || seen[*pg.NextCursor] {
			return nil, errors.New("invalid/repeated resource cursor")
		}
		cursor = *pg.NextCursor
		seen[cursor] = true
	}
	return nil, errors.New("resource pagination limit reached")
}

type inventory struct{ Pods, Volumes, Globals []resource }

func (p *provider) inventory(ctx context.Context) (v inventory, err error) {
	if v.Pods, err = p.resources(ctx, "/pods", "pods"); err != nil {
		return
	}
	if v.Volumes, err = p.resources(ctx, "/network-volumes", "networkVolumes"); err != nil {
		return
	}
	v.Globals, err = p.resources(ctx, "/global-volumes", "globalVolumes")
	return
}
func (v inventory) empty() error {
	if len(v.Pods)+len(v.Volumes)+len(v.Globals) > 0 {
		return fmt.Errorf("orphan/unaccounted resources block launch: %d pods, %d network volumes, %d global volumes; inspect ownership before cleanup", len(v.Pods), len(v.Volumes), len(v.Globals))
	}
	return nil
}
func (p *provider) billing(ctx context.Context) (USD, error) {
	var b struct {
		Records []struct {
			Total *USD `json:"totalAmount"`
		} `json:"records"`
		Metadata struct {
			Query struct {
				Start string `json:"startTime"`
				End   string `json:"endTime"`
			} `json:"query"`
			Count  *int `json:"recordCount"`
			Totals struct {
				Total *USD `json:"totalAmount"`
			} `json:"totals"`
		} `json:"metadata"`
	}
	// Explicit lifetime-wide window; the default endpoint covers only 30 days.
	if err := p.call(ctx, "GET", "/billing?lastN=100&bucketSize=year", nil, &b); err != nil {
		return 0, err
	}
	start, e1 := time.Parse(time.RFC3339, b.Metadata.Query.Start)
	end, e2 := time.Parse(time.RFC3339, b.Metadata.Query.End)
	if e1 != nil || e2 != nil || start.Year() > 2000 || end.Before(time.Now()) || b.Records == nil || b.Metadata.Count == nil || *b.Metadata.Count != len(b.Records) || b.Metadata.Totals.Total == nil {
		return 0, errors.New("billing history incomplete; refusing reconciliation")
	}
	var sum USD
	for _, r := range b.Records {
		if r.Total == nil {
			return 0, errors.New("billing record missing totalAmount")
		}
		sum += *r.Total
	}
	total := *b.Metadata.Totals.Total
	// Per-bucket ceiling differs from total ceiling by at most one microdollar/bucket.
	if sum < total || sum-total > USD(len(b.Records)) {
		return 0, errors.New("billing totals disagree with records")
	}
	return sum, nil
}

type gpu struct {
	ID    string `json:"id"`
	Price struct {
		Secure USD `json:"secure"`
	} `json:"price"`
	Availability string `json:"availability"`
	DataCenters  []struct {
		ID           string `json:"id"`
		Availability string `json:"availability"`
	} `json:"dataCenters"`
}

func (p *provider) catalog(ctx context.Context, count int64) ([]gpu, error) {
	var out struct {
		GPUs []gpu `json:"gpus"`
	}
	err := p.call(ctx, "GET", "/catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&minCudaVersion=12.8&count="+strconv.FormatInt(count, 10), nil, &out)
	if err == nil && out.GPUs == nil {
		err = errors.New("catalog missing gpus")
	}
	return out.GPUs, err
}
