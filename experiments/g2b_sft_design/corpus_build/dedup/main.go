package main

import (
	"fmt"
	"os"
)

const usage = `usage: dedup <exact|near|tune|quality|merge> [flags] manifest.jsonl...
  exact    global exact dedup from content_hash
  near     MinHash+LSH near-dup over parquet text (keeps longest per cluster)
  tune     measure LSH band/row choices against exact Jaccard on one shard
  quality  per-doc quality score + drop flags
  merge    combine exact/near/quality outputs into one doc_id-keyed JSONL`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
	args := os.Args[2:]
	switch os.Args[1] {
	case "exact":
		runExact(args)
	case "near":
		runNear(args)
	case "tune":
		runTune(args)
	case "quality":
		runQuality(args)
	case "merge":
		runMerge(args)
	default:
		fmt.Fprintln(os.Stderr, usage)
		os.Exit(2)
	}
}
