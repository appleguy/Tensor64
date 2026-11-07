package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
)

// podBilling reads the provider's isolated per-pod billing history. Its result
// can lag behind termination, in which case the full reservation remains
// protected and the command reports pending rather than inventing $0 cost.
func (p *provider) podBilling(ctx context.Context, id string) (USD, bool, error) {
	if !podID.MatchString(id) {
		return 0, false, errors.New("invalid pod id")
	}
	var result struct {
		Records []struct {
			PodID string `json:"podId"`
			Total *USD   `json:"totalAmount"`
		} `json:"records"`
		Metadata struct {
			Count  *int `json:"recordCount"`
			Totals struct {
				Total *USD `json:"totalAmount"`
			} `json:"totals"`
		} `json:"metadata"`
	}
	if err := p.call(ctx, "GET", "/billing/pods?podId="+url.QueryEscape(id)+"&lastN=14&bucketSize=day", nil, &result); err != nil {
		return 0, false, err
	}
	if result.Records == nil || result.Metadata.Count == nil || *result.Metadata.Count != len(result.Records) || result.Metadata.Totals.Total == nil {
		return 0, false, errors.New("provider returned incomplete per-pod billing")
	}
	if len(result.Records) == 0 {
		return 0, false, nil
	}
	var total USD
	for _, r := range result.Records {
		if r.PodID != id || r.Total == nil {
			return 0, false, errors.New("provider returned mismatched pod billing record")
		}
		total += *r.Total
	}
	if total < *result.Metadata.Totals.Total || total-*result.Metadata.Totals.Total > USD(len(result.Records)) {
		return 0, false, fmt.Errorf("provider per-pod billing totals disagree")
	}
	if total == 0 {
		return 0, false, nil
	}
	return total, true, nil
}

func (l *ledger) recordActual(job string, amount USD) error {
	r, ok := l.Jobs[job]
	if !ok || !r.Closed || r.Pod == "" {
		return errors.New("no closed pod for per-pod billing")
	}
	if r.Billed && r.Actual == amount {
		return nil
	}
	if r.Billed && r.Actual > amount {
		return errors.New("provider billing decreased; hold for reconciliation")
	}
	return l.append(event{Kind: "billed", Job: job, Pod: r.Pod, Amount: amount})
}

func formatBillingReceipt(job, pod string, amount USD, recorded bool) []byte {
	b, _ := json.MarshalIndent(map[string]any{"job": job, "pod_id": pod, "actual_billed_usd": amount, "posted": recorded, "source": "RunPod v2 /billing/pods per-pod filter", "conservative_envelope_retained": true}, "", "  ")
	return append(b, '\n')
}
