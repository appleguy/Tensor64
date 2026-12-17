package main

import (
	"encoding/json"
	"fmt"
	"io"
	"strconv"
	"strings"
)

func containsArg(args []string, value string) bool {
	for _, a := range args {
		if a == value {
			return true
		}
	}
	return false
}

func parseLayoutTolerance(args []string) ([]string, int64, *LayoutIssue) {
	var tolerance int64
	seen := false
	filtered := []string{}
	for i := 0; i < len(args); i++ {
		if args[i] != "--tolerance" {
			filtered = append(filtered, args[i])
			continue
		}
		if seen || i+1 >= len(args) {
			return args, 0, &LayoutIssue{"argument_invalid", "--tolerance requires one nonnegative byte count"}
		}
		n, err := strconv.ParseInt(args[i+1], 10, 64)
		if err != nil || n < 0 {
			return args, 0, &LayoutIssue{"argument_invalid", "--tolerance requires one nonnegative byte count"}
		}
		tolerance = n
		seen = true
		i++
	}
	if seen && !containsArg(filtered, "--measured") {
		return args, 0, &LayoutIssue{"argument_invalid", "--tolerance requires --measured"}
	}
	return filtered, tolerance, nil
}

// parseLayoutPIRate strips --pi-rate bytes/s overrides (both "--pi-rate N"
// and "--pi-rate=N" forms) from args and returns the highest override seen
// (0 = none). The override prices the streamed-tier ms/token; it applies to
// layout-versioned files only.
func parseLayoutPIRate(args []string) ([]string, float64, *LayoutIssue) {
	rate := 0.0
	seen := false
	filtered := []string{}
	value := func(s string) float64 {
		n, err := strconv.ParseFloat(s, 64)
		if err != nil || n <= 0 {
			return -1
		}
		return n
	}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "--pi-rate":
			if seen || i+1 >= len(args) {
				return args, 0, &LayoutIssue{"argument_invalid", "--pi-rate requires one positive byte rate"}
			}
			n := value(args[i+1])
			if n < 0 {
				return args, 0, &LayoutIssue{"argument_invalid", "--pi-rate must be a positive byte rate in bytes per second"}
			}
			rate = n
			seen = true
			i++
		case strings.HasPrefix(arg, "--pi-rate="):
			if seen {
				return args, 0, &LayoutIssue{"argument_invalid", "--pi-rate may be provided only once"}
			}
			n := value(strings.TrimPrefix(arg, "--pi-rate="))
			if n < 0 {
				return args, 0, &LayoutIssue{"argument_invalid", "--pi-rate must be a positive byte rate in bytes per second"}
			}
			rate = n
			seen = true
		default:
			filtered = append(filtered, arg)
		}
	}
	return filtered, rate, nil
}

func runLayoutV2(data []byte, measured *int64, tolerance int64, jsonOutput bool, stdout, stderr io.Writer) int {
	r := CheckLayoutV2(data)
	if measured != nil && len(r.Tiers) > 0 {
		predicted := r.Tiers[0].HighWater
		delta := predicted - *measured
		abs := delta
		if abs < 0 {
			abs = -abs
		}
		r.Measured = measured
		r.Delta = &delta
		r.AbsDelta = &abs
		r.Tolerance = &tolerance
		if abs > tolerance {
			r.Valid = false
			r.Verdict = "FAIL"
			r.Errors = append(r.Errors, LayoutIssue{"E_MEASUREMENT_DELTA", fmt.Sprintf("absolute high-water delta %d B exceeds tolerance %d B", abs, tolerance)})
		}
	}
	if jsonOutput {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(r); err != nil {
			fmt.Fprintln(stderr, err)
			return 1
		}
	} else {
		fmt.Fprintf(stdout, "%s %s coverage=%s deployment_verified=%t\n", r.Version, r.Verdict, r.Coverage, r.DeploymentVerified)
		for _, t := range r.Tiers {
			fmt.Fprintf(stdout, "%s: high-water %d B; extent %d B; physical margin %d B; peak phases %v\n", t.Tier, t.HighWater, t.Extent, t.PhysicalMargin, t.PeakPhases)
			if t.PolicyMargin != nil {
				fmt.Fprintf(stdout, "RDRAM policy margin %d B; extent margin %d B\n", *t.PolicyMargin, *t.PolicyExtentMargin)
			}
		}
		if r.Measured != nil {
			fmt.Fprintf(stdout, "predicted %d B; measured %d B (%.2f MiB); delta %+d B; absolute delta %d B; tolerance %d B\n", r.Tiers[0].HighWater, *r.Measured, float64(*r.Measured)/1048576, *r.Delta, *r.AbsDelta, *r.Tolerance)
		}
		for _, x := range r.Transfers {
			if x.ChunkSeconds != nil {
				fmt.Fprintf(stdout, "%s: ANALYTIC PI-only chunk %.6f s; measured chunk domain=%t\n", x.ID, *x.ChunkSeconds, x.InMeasuredDomain)
			}
		}
		for _, c := range r.ICache {
			fmt.Fprintf(stdout, "I-cache %s: unwrapped hot set %d B; wrapped footprint %d B; conflicting indexes %d; declared call-edge conflicts %d\n", c.Phase, c.HotBytes, c.Footprint, c.ConflictLines, c.CallEdges)
		}
		for _, w := range r.Warnings {
			fmt.Fprintln(stdout, "warning:", w)
		}
		for _, e := range r.Errors {
			fmt.Fprintf(stdout, "%s: %s\n", e.Code, e.Message)
		}
	}
	if !r.Valid {
		return 1
	}
	return 0
}
