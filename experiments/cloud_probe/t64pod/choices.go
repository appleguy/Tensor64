package main

import (
	"errors"
	"fmt"
	"sort"
	"strings"
)

type gpuChoice struct {
	ID, DataCenter string
	Hourly         USD
	Measurement    *measurement
	Preference     int
}

func choicesFor(p plan, catalog []gpu, measurements []measurement) ([]gpuChoice, USD, error) {
	byID := map[string]gpu{}
	for _, g := range catalog {
		byID[g.ID] = g
	}
	// Explicit lists are the admission allowlist. Older training arms retain the
	// measured-only behavior, without silently selecting projected hardware.
	ids := append([]string(nil), p.GPUs...)
	if len(ids) == 0 {
		for _, m := range measurements {
			if m.Measured && m.PositionsPerSecond > 0 && (m.GPU == "NVIDIA GeForce RTX 4090" || strings.HasPrefix(m.GPU, "NVIDIA H100")) {
				ids = append(ids, m.GPU)
			}
		}
	}
	if len(ids) == 0 {
		return nil, 0, errors.New("no GPU choices (add gpu_preferences or qualified measurements)")
	}
	measured := map[string]*measurement{}
	for i := range measurements {
		m := &measurements[i]
		if m.Measured && m.PositionsPerSecond > 0 && m.PositionsPerSecond <= 100_000_000 && m.Workload != "" && m.Evidence != "" {
			measured[m.GPU] = m
		}
	}
	out := make([]gpuChoice, 0)
	seen := map[string]bool{}
	var maximumRate USD
	for order, id := range ids {
		if id == "" || seen[id] {
			return nil, 0, errors.New("GPU preference list contains duplicate/empty id")
		}
		seen[id] = true
		g, ok := byID[id]
		if !ok || g.Price.Secure <= 0 || g.Price.Secure > 100_000_000 {
			return nil, 0, fmt.Errorf("GPU %q missing from priced Secure catalog", id)
		}
		if g.Price.Secure > maximumRate {
			maximumRate = g.Price.Secure
		}
		var dcs []string
		if g.Availability != "NONE" && g.Availability != "" {
			for _, d := range g.DataCenters {
				if d.Availability != "NONE" && d.Availability != "" && d.ID != "" {
					dcs = append(dcs, d.ID)
				}
			}
		}
		sort.Strings(dcs)
		for _, dc := range dcs {
			out = append(out, gpuChoice{id, dc, g.Price.Secure, measured[id], order})
		}
	}
	if len(out) == 0 {
		return nil, 0, errors.New("all GPU preferences currently have NONE availability")
	}
	// Measured cost per training position wins among measured GPUs; remaining
	// choices retain the operator's explicit ordering.
	if p.jobKind() == "train" {
		sort.SliceStable(out, func(i, j int) bool {
			a, b := out[i], out[j]
			if (a.Measurement != nil) != (b.Measurement != nil) {
				return a.Measurement != nil
			}
			if a.Measurement != nil && b.Measurement != nil {
				x := int64(a.Hourly) * b.Measurement.PositionsPerSecond
				y := int64(b.Hourly) * a.Measurement.PositionsPerSecond
				if x != y {
					return x < y
				}
			}
			return a.Preference < b.Preference
		})
	} else {
		sort.SliceStable(out, func(i, j int) bool { return out[i].Preference < out[j].Preference })
	}
	return out, maximumRate, nil
}

func makeQuote(p plan, catalog []gpu, measurements []measurement, spent USD) (quote, error) {
	q := quote{Job: p.Name, WallSeconds: p.seconds() + 60, Spent: spent, Remaining: capUSD - spent, measurements: measurements}
	choices, worstRate, err := choicesFor(p, catalog, measurements)
	if err != nil {
		return q, err
	}
	first := choices[0]
	q.GPU, q.DataCenter, q.Hourly = first.ID, first.DataCenter, first.Hourly
	if first.Measurement != nil && p.jobKind() == "train" {
		m := first.Measurement
		q.PositionsPerSecond, q.Evidence = m.PositionsPerSecond, m.Evidence
		q.EstimatedTrainSeconds = (p.Positions + m.PositionsPerSecond - 1) / m.PositionsPerSecond
		if q.EstimatedTrainSeconds > p.TrainSeconds {
			return q, errors.New("measured training estimate exceeds train_seconds cap")
		}
		q.DollarsPerBillion = prorate(q.Hourly, p.gpuN(), 1_000_000_000, 3600*m.PositionsPerSecond)
	}
	// Reserve the most expensive ALLOWED fallback, including SKUs unavailable
	// at quote time. This prevents later availability changes breaking the cap.
	q.GPUCost = prorate(worstRate, p.gpuN(), q.WallSeconds, 3600)
	hours := (q.WallSeconds+3599)/3600 + 1
	q.StorageCost = prorate(p.DiskRate, p.DiskGB, hours, 720)
	if p.VolumeGB > 0 {
		q.StorageCost += prorate(p.VolumeRate, p.VolumeGB, hours, 720)
	}
	q.Other = p.Egress + p.Fees
	q.Maximum = q.GPUCost + q.StorageCost + q.Other
	if p.MaxJob > 0 && q.Maximum > p.MaxJob {
		return q, fmt.Errorf("job worst case $%s exceeds per-job cap $%s", q.Maximum, p.MaxJob)
	}
	q.Alarm = spent+q.Maximum >= alarmUSD
	q.Notes = []string{
		"Catalog availability is not a capacity reservation; ambiguous create responses are NEVER retried.",
		"Worst-case GPU charge covers the dearest configured preference, not only the selected SKU.",
		"Storage/egress/fees are declared bounds; verify account terms before any paid run.",
		"No pod or volume created by quote.",
	}
	return q, nil
}
