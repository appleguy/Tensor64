// qa-source-refine filters scored candidate JSONL without granting admission.
package main

import (
	"bufio"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"tensor64/curriculum-factory-v1/internal/factory"
)

func run() error {
	pool := flag.String("pool", "", "retro or story")
	flag.Parse()
	if (*pool != "retro" && *pool != "story") || flag.NArg() != 0 {
		return errors.New("requires --pool retro or --pool story; reads JSONL from stdin")
	}
	s := bufio.NewScanner(os.Stdin)
	s.Buffer(make([]byte, 4096), 16*1024*1024)
	out := bufio.NewWriter(os.Stdout)
	defer out.Flush()
	for n := 1; s.Scan(); n++ {
		var v struct {
			Pool    string `json:"pool"`
			Excerpt string `json:"excerpt"`
			Retro   int    `json:"retro_score"`
			Story   int    `json:"narrative_score"`
		}
		if err := json.Unmarshal(s.Bytes(), &v); err != nil {
			return fmt.Errorf("line %d: %w", n, err)
		}
		if v.Pool != *pool || v.Excerpt == "" {
			return fmt.Errorf("line %d: pool or excerpt missing", n)
		}
		// Recompute rather than trusting mutable input scores.
		score := factory.ScoreSourceContent(v.Excerpt)
		if score.Retro != v.Retro || score.Narrative != v.Story {
			return fmt.Errorf("line %d: content score mismatch", n)
		}
		if factory.HighPrecisionSource(*pool, v.Excerpt, score) {
			if _, err := out.Write(append(s.Bytes(), '\n')); err != nil {
				return err
			}
		}
	}
	if err := s.Err(); err != nil {
		return err
	}
	return out.Flush()
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
