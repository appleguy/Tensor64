package main

import (
	"crypto/md5"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"time"
)

type phraseDF struct {
	Phrase          string `json:"phrase"`
	SampleDF        int    `json:"sample_df"`
	EstimatedFullDF int    `json:"estimated_full_df"`
}
type sentenceDF struct {
	Sentence        string `json:"sentence"`
	SampleDF        int    `json:"sample_df"`
	EstimatedFullDF int    `json:"estimated_full_df"`
}
type analysis struct {
	Input            string       `json:"input"`
	InputCount       int          `json:"input_count"`
	ExactDuplicates  int          `json:"exact_duplicates"`
	SampleCount      int          `json:"sample_count"`
	SampleMod        uint64       `json:"sample_mod"`
	SampleMoral      int          `json:"sample_ending_moral"`
	SampleExact      int          `json:"sample_exact_duplicates"`
	SampleNear       int          `json:"sample_near_nonexact_duplicates"`
	SampleNearChecks int64        `json:"sample_near_jaccard_checks"`
	Top200           []phraseDF   `json:"top200"`
	Motifs           []phraseDF   `json:"motif_candidates"`
	Openings         []sentenceDF `json:"top_openings"`
	Closings         []sentenceDF `json:"top_closings"`
	Seconds          float64      `json:"seconds"`
}

type keyCount struct {
	key   uint64
	count uint32
}

func topPhraseCounts(df map[uint64]uint32, limit int) []keyCount {
	// Singles cannot be high-frequency motifs. Avoid sorting millions of singles.
	arr := make([]keyCount, 0, 10000)
	for key, ct := range df {
		if ct >= 2 {
			arr = append(arr, keyCount{key, ct})
		}
	}
	sort.Slice(arr, func(i, j int) bool {
		if arr[i].count != arr[j].count {
			return arr[i].count > arr[j].count
		}
		return arr[i].key < arr[j].key
	})
	if len(arr) > limit {
		arr = arr[:limit]
	}
	return arr
}
func topSentenceCounts(df map[string]int, max, sampleSize, inputSize int) []sentenceDF {
	arr := make([]sentenceDF, 0, len(df))
	for s, c := range df {
		arr = append(arr, sentenceDF{s, c, int(math.Round(float64(c) * float64(inputSize) / float64(sampleSize)))})
	}
	sort.Slice(arr, func(i, j int) bool {
		if arr[i].SampleDF != arr[j].SampleDF {
			return arr[i].SampleDF > arr[j].SampleDF
		}
		return arr[i].Sentence < arr[j].Sentence
	})
	if len(arr) > max {
		arr = arr[:max]
	}
	return arr
}

func runAnalyze(in, out string, mod uint64, maxDocs int) error {
	started := time.Now()
	samples := make([]string, 0, 24000)
	seen := make(map[[16]byte]struct{})
	exact := 0
	count, err := scanJSONL(in, maxDocs, func(i int, text string) error {
		digest := md5.Sum([]byte(text))
		if _, ok := seen[digest]; ok {
			exact++
		} else {
			seen[digest] = struct{}{}
		}
		if pickSample(i, mod) {
			samples = append(samples, text)
		}
		if i > 0 && i%250000 == 0 {
			fmt.Fprintf(os.Stderr, "analyze: %d documents, %d sampled, %s\n", i, len(samples), time.Since(started).Round(time.Second))
		}
		return nil
	})
	if err != nil {
		return err
	}
	if len(samples) == 0 {
		return fmt.Errorf("sample empty: mod %d", mod)
	}
	df := make(map[uint64]uint32)
	op := make(map[string]int)
	cl := make(map[string]int)
	near := newNearIndex()
	sampleSeen := make(map[[16]byte]bool, len(samples))
	morals, nearCount, sampleExact := 0, 0, 0
	for i, text := range samples {
		ws := words(text)
		p := prefixes(ws)
		perDoc := make(map[uint64]struct{}, len(ws)*3)
		for n := 6; n <= 10; n++ {
			for j := 0; j+n <= len(ws); j++ {
				if !meaningfulPhrase(ws[j : j+n]) {
					continue
				}
				perDoc[phraseHash(p, j, n)] = struct{}{}
			}
		}
		for h := range perDoc {
			df[h]++
		}
		opening, closing := firstLastSentences(text)
		if opening != "" {
			op[opening]++
		}
		if closing != "" {
			cl[closing]++
		}
		if endsMoral(text) {
			morals++
		}
		digest := md5.Sum([]byte(text))
		if sampleSeen[digest] {
			sampleExact++
		} else {
			sampleSeen[digest] = true
			sh := fiveShingles(ws)
			if near.isNear(sh) {
				nearCount++
			} else {
				near.add(sh)
			}
		}
		if i > 0 && i%5000 == 0 {
			fmt.Fprintf(os.Stderr, "analyze sample: %d/%d, candidate hashes %d, %s\n", i, len(samples), len(df), time.Since(started).Round(time.Second))
		}
	}
	// Reconstruct only the top candidate phrases, avoiding a string per n-gram.
	top := topPhraseCounts(df, 5000)
	selected := make(map[uint64]struct{}, len(top))
	for _, v := range top {
		selected[v.key] = struct{}{}
	}
	names := make(map[uint64]string, len(top))
	for _, text := range samples {
		ws := words(text)
		p := prefixes(ws)
		for n := 6; n <= 10; n++ {
			for j := 0; j+n <= len(ws); j++ {
				k := phraseHash(p, j, n)
				if _, ok := selected[k]; !ok {
					continue
				}
				if _, ok := names[k]; !ok {
					names[k] = joinPhrase(ws[j : j+n])
				}
			}
		}
		if len(names) == len(top) {
			break
		}
	}
	ps := make([]phraseDF, 0, len(top))
	for _, v := range top {
		ps = append(ps, phraseDF{
			Phrase: names[v.key], SampleDF: int(v.count),
			EstimatedFullDF: int(math.Round(float64(v.count) * float64(count) / float64(len(samples)))),
		})
	}
	a := analysis{
		Input: in, InputCount: count, ExactDuplicates: exact, SampleCount: len(samples),
		SampleMod: mod, SampleMoral: morals, SampleExact: sampleExact,
		SampleNear: nearCount, SampleNearChecks: near.comparisons,
		Top200: ps[:min(len(ps), 200)], Motifs: ps,
		Openings: topSentenceCounts(op, 100, len(samples), count),
		Closings: topSentenceCounts(cl, 100, len(samples), count),
		Seconds:  time.Since(started).Seconds(),
	}
	if err := saveJSON(out, a); err != nil {
		return err
	}
	summary := map[string]any{"input": count, "sample": len(samples), "exact_duplicates": exact,
		"sample_near_nonexact": nearCount, "sample_moral": morals, "candidate_motifs": len(ps),
		"top_phrase": ps[0], "seconds": a.Seconds}
	b, _ := json.Marshal(summary)
	fmt.Println(string(b))
	return nil
}

func joinPhrase(ws []string) string {
	if len(ws) == 0 {
		return ""
	}
	n := len(ws) - 1
	for _, w := range ws {
		n += len(w)
	}
	b := make([]byte, 0, n)
	for i, w := range ws {
		if i > 0 {
			b = append(b, ' ')
		}
		b = append(b, w...)
	}
	return string(b)
}
