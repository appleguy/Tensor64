package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
)

func main() {
	mode := flag.String("mode", "analyze", "analyze, filter, or report")
	input := flag.String("in", "", "source JSONL (full corpus for filter)")
	output := flag.String("outdir", "", "new output directory")
	analysisPath := flag.String("analysis", "", "analysis JSON (defaults to OUTDIR/analysis.json)")
	sampleMod := flag.Uint64("sample-mod", 106, "analyze one deterministic record in N")
	nearMode := flag.String("near", "full", "full LSH near-duplicate filtering or sampled LSH")
	maxDFShare := flag.Float64("max-df-share", 0.005, "motif document-frequency cap share of kept corpus")
	capCount := flag.Int("cap-count", 0, "override conservative calculated motif cap")
	protectAfter := flag.Int("protect-after", 2115696, "zero-indexed first human story, protected from motif cap (-1 disables)")
	maxDocs := flag.Int("max-docs", 0, "test on first N documents (zero=all)")
	flag.Parse()
	if *output == "" {
		fmt.Fprintln(os.Stderr, "-outdir required")
		os.Exit(2)
	}
	if *analysisPath == "" {
		*analysisPath = filepath.Join(*output, "analysis.json")
	}
	var err error
	switch *mode {
	case "analyze":
		if *input == "" {
			err = fmt.Errorf("-in required")
			break
		}
		if *sampleMod == 0 {
			err = fmt.Errorf("-sample-mod must be positive")
			break
		}
		err = os.MkdirAll(*output, 0755)
		if err == nil {
			err = runAnalyze(*input, *analysisPath, *sampleMod, *maxDocs)
		}
	case "filter":
		if *input == "" {
			err = fmt.Errorf("-in required")
			break
		}
		err = runFilter(*input, *analysisPath, *output, *nearMode, *maxDFShare, *capCount, *protectAfter, *maxDocs)
	case "report":
		err = runReport(*output)
	default:
		err = fmt.Errorf("unknown mode %q", *mode)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "ERROR:", err)
		os.Exit(1)
	}
}
