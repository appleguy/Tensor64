package main

import (
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
)

func oneMinusSSIM(a, b []byte) float64 {
	total := 0.0
	for y := 0; y < 240; y += 8 {
		for x := 0; x < 320; x += 8 {
			var ma, mb, aa, bb, ab float64
			for j := 0; j < 8; j++ {
				for i := 0; i < 8; i++ {
					p := ((y+j)*320 + x + i) * 3
					u := .2126*float64(a[p]) + .7152*float64(a[p+1]) + .0722*float64(a[p+2])
					v := .2126*float64(b[p]) + .7152*float64(b[p+1]) + .0722*float64(b[p+2])
					ma += u
					mb += v
					aa += u * u
					bb += v * v
					ab += u * v
				}
			}
			ma /= 64
			mb /= 64
			aa = aa/64 - ma*ma
			bb = bb/64 - mb*mb
			ab = ab/64 - ma*mb
			total += 1 - ((2*ma*mb+6.5025)*(2*ab+58.5225))/((ma*ma+mb*mb+6.5025)*(aa+bb+58.5225))
		}
	}
	return total / 1200
}
func paired() map[string]map[string]float64 {
	// This is an engineering selection heuristic, not a validated human preference.
	js(filepath.Join(out, "selection_policy.json"), map[string]any{"reference": "cadence_1", "rule": "largest N in 1,2,4,8 with mean paired 1-SSIM <= .01 and p95 <= .03", "mean_limit": .01, "p95_limit": .03, "scope": "HOST preview only; provisional until rendered Ares and physical evidence"})
	result := map[string]map[string]float64{}
	for _, v := range variants {
		a, e := os.Open(filepath.Join(out, v.Name, "frames.rgb"))
		must(e)
		b, e := os.Open(filepath.Join(out, "cadence_1/frames.rgb"))
		must(e)
		f, e := os.Create(filepath.Join(out, v.Name, "paired.csv"))
		must(e)
		fmt.Fprintln(f, "frame,one_minus_ssim_vs_cadence1,rgb_mae_vs_cadence1")
		pa, pb := make([]byte, 320*240*3), make([]byte, 320*240*3)
		var vals []float64
		var mean, mae float64
		for frame := 0; frame < 256; frame++ {
			_, e = io.ReadFull(a, pa)
			must(e)
			_, e = io.ReadFull(b, pb)
			must(e)
			ss := oneMinusSSIM(pa, pb)
			diff := 0.0
			for i := range pa {
				diff += math.Abs(float64(pa[i]) - float64(pb[i]))
			}
			diff /= float64(len(pa)) * 255
			fmt.Fprintf(f, "%d,%.9f,%.9f\n", frame, ss, diff)
			if frame > 0 {
				vals = append(vals, ss)
				mean += ss
				mae += diff
			}
		}
		must(a.Close())
		must(b.Close())
		must(f.Close())
		sort.Float64s(vals)
		result[v.Name] = map[string]float64{"mean": mean / 255, "p95": vals[242], "mean_rgb_mae": mae / 255}
	}
	js(filepath.Join(out, "paired_summary.json"), result)
	return result
}
