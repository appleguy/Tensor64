package main

import (
	"context"
	"errors"
	"fmt"
	"strings"
)

// A rejected validation/admission response is definitive; a connection reset,
// 429, 5xx or missing response is NOT. Never retry an ambiguous POST.
func definiteRejection(err error) bool {
	var e *apiError
	return errors.As(err, &e) && (e.status == 400 || e.status == 409 || e.status == 422)
}

func podBody(arm plan, job string, c gpuChoice, pub, serviceToken, volumeID string) map[string]any {
	body := map[string]any{
		"name": "t64pod-" + job, "image": arm.Image, "disk": arm.DiskGB,
		"cloud": "SECURE", "dataCenterIds": []string{c.DataCenter},
		"gpu": map[string]any{"id": c.ID, "count": arm.gpuN(), "minCudaVersion": "12.8"},
	}
	if arm.jobKind() == "serve" {
		body["ports"] = []string{"8000/http"}
		if arm.ServeEngine == "vllm" {
			body["args"] = "--model " + arm.Model + " --host 0.0.0.0 --port 8000 --max-model-len 4096 --api-key " + serviceToken
		} else {
			body["args"] = "-hf " + arm.Model + ":" + arm.GGUFQuant + " --host 0.0.0.0 --port 8000 -ngl 99 -c 4096 --api-key " + serviceToken
		}
	} else {
		body["startSsh"] = true
		body["ports"] = []string{"22/tcp"}
		body["env"] = map[string]string{"PUBLIC_KEY": strings.TrimSpace(pub)}
		body["mounts"] = map[string]any{"network": []map[string]string{{"volumeId": volumeID, "path": "/workspace/t64"}}}
	}
	return body
}

func (p *provider) createWithFallback(ctx context.Context, l *ledger, arm plan, q quote, job, pub, token string) (pod, gpuChoice, bool, error) {
	var empty pod
	// Refresh capacity exactly before placement, after the reservation. Quote
	// bounds cover the most expensive configured GPU even if its stock changed.
	cat, err := p.catalog(ctx, arm.gpuN())
	if err != nil {
		return empty, gpuChoice{}, false, err
	}
	choices, _, err := choicesFor(arm, cat, q.measurements)
	if err != nil {
		return empty, gpuChoice{}, false, err
	}
	// Training's measured ranking must be preserved across the refetch.
	// The quote's initially selected measured GPU remains first when present.
	if arm.jobKind() == "train" && q.PositionsPerSecond > 0 {
		for i, c := range choices {
			if c.ID == q.GPU {
				choices[0], choices[i] = choices[i], choices[0]
				break
			}
		}
	}
	for _, c := range choices {
		if prorate(c.Hourly, arm.gpuN(), q.WallSeconds, 3600) > q.GPUCost {
			return empty, c, false, errors.New("refreshed GPU rate exceeds reserved worst-case bound")
		}
		volumeID := ""
		if arm.jobKind() != "serve" {
			var vol resource
			err = p.call(ctx, "POST", "/network-volumes", map[string]any{
				"name": "t64pod-" + job, "dataCenter": c.DataCenter, "size": arm.VolumeGB, "type": "STANDARD",
			}, &vol)
			if err != nil {
				if definiteRejection(err) {
					continue
				}
				return empty, c, true, err
			}
			if vol.ID == "" {
				return empty, c, true, errors.New("volume create returned no ID")
			}
			volumeID = vol.ID
			if err = l.append(event{Kind: "attach", Job: job, Volume: vol.ID}); err != nil {
				return empty, c, false, err
			}
		}
		var created pod
		err = p.call(ctx, "POST", "/pods", podBody(arm, job, c, pub, token, volumeID), &created)
		if err != nil {
			if !definiteRejection(err) {
				return empty, c, true, err
			}
			// A definitively rejected pod POST can be retried with another
			// placement only AFTER deleting the provisional volume by name.
			if err = p.cleanup(ctx, job); err != nil {
				return empty, c, true, err
			}
			continue
		}
		if created.ID == "" {
			return empty, c, true, errors.New("pod create returned no ID")
		}
		if err = l.append(event{Kind: "attach", Job: job, Pod: created.ID}); err != nil {
			return empty, c, false, err
		}
		return created, c, false, nil
	}
	return empty, gpuChoice{}, false, fmt.Errorf("all %d GPU/data-center placements rejected or unavailable", len(choices))
}
