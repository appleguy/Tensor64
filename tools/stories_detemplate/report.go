package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
)

type tokenStats struct {
	Tokenizer            string `json:"tokenizer"`
	BeforeDocuments      int    `json:"before_documents"`
	AfterDocuments       int    `json:"after_documents"`
	BeforeTokens         int64  `json:"before_tokens"`
	AfterTokens          int64  `json:"after_tokens"`
	BeforeScaledTokens   int64  `json:"before_scaled_tokens"`
	AfterScaledTokens    int64  `json:"after_scaled_tokens"`
	IncludeSpecialTokens bool   `json:"include_special_tokens"`
}

func readStruct(name string, v any) error {
	b, err := os.ReadFile(name)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

func samplesFile(name string) ([]sampleEntry, error) {
	arr := make([]sampleEntry, 0, 20)
	_, err := scanJSONL(name, 0, func(_ int, text string) error {
		arr = append(arr, sampleEntry{Text: text})
		return nil
	})
	return arr, err
}

func runReport(outdir string) error {
	var before, after analysis
	var filter filterStats
	var tokens tokenStats
	for _, v := range []struct {
		file string
		dest any
	}{
		{"analysis.json", &before}, {"after_analysis.json", &after},
		{"filter_stats.json", &filter}, {"token_stats.json", &tokens},
	} {
		if err := readStruct(filepath.Join(outdir, v.file), v.dest); err != nil {
			return fmt.Errorf("%s: %w", v.file, err)
		}
	}
	if filter.InputCount != before.InputCount {
		return fmt.Errorf("count mismatch")
	}
	if tokens.BeforeDocuments == 0 || tokens.AfterDocuments == 0 || tokens.Tokenizer == "" {
		return fmt.Errorf("token samples missing frozen tokenizer metadata")
	}
	keptSamples, err := samplesFile(filepath.Join(outdir, "spotcheck_kept.jsonl"))
	if err != nil {
		return err
	}
	droppedSamples, err := samplesFile(filepath.Join(outdir, "spotcheck_dropped.jsonl"))
	if err != nil {
		return err
	}

	var b bytes.Buffer
	fmt.Fprintf(&b, "# SimpleStories de-templating report\n\n")
	fmt.Fprintf(&b, "**Input:** `%s` (combined SimpleStories + 556 public-domain human stories)\n\n", filter.Input)
	fmt.Fprintf(&b, "**Kept output:** `%s`\n\n", filepath.Join(outdir, "kept.jsonl"))
	fmt.Fprintf(&b, "| Full-corpus measure | Count | Share of input |\n|---|---:|---:|\n")
	fmt.Fprintf(&b, "| Input | %d | 100%% |\n", filter.InputCount)
	fmt.Fprintf(&b, "| Kept | %d | %.3f%% |\n", filter.Kept, 100*float64(filter.Kept)/float64(filter.InputCount))
	for _, item := range []struct {
		name  string
		count int
	}{
		{"Dropped exact duplicates", filter.DropExact},
		{"Dropped 5-shingle near duplicates (Jaccard >= 0.8)", filter.DropNear},
		{"Dropped motif-cap violations", filter.DropMotif},
	} {
		fmt.Fprintf(&b, "| %s | %d | %.3f%% |\n", item.name, item.count, 100*float64(item.count)/float64(filter.InputCount))
	}
	fmt.Fprintf(&b, "| Protected human tail kept | %d | %.3f%% |\n", filter.ProtectedTailKept, 100*float64(filter.ProtectedTailKept)/float64(filter.InputCount))
	fmt.Fprintf(&b, "\n**Raw exact-duplicate census:** %d identical text records across all %d input documents (%.3f%%).\n", before.ExactDuplicates, before.InputCount, 100*float64(before.ExactDuplicates)/float64(before.InputCount))
	fmt.Fprintf(&b, "**Near-duplicate method:** %s 5-word shingle LSH, 8 disjoint hash buckets with up to 4 minima each and 2 representatives per bucket; every candidate accepted as near was checked by exact shingle Jaccard >= 0.8. LSH recall is approximate; this is not an exhaustive all-pairs guarantee. %d full-pass candidate comparisons, %d shared band probes. Sample %d documents yielded %d non-exact near duplicates and %d exact duplicates *within the sample*; the sampled near fraction must not be extrapolated to the full corpus.\n", filter.NearMode, filter.NearChecks, filter.NearSharedBands, before.SampleCount, before.SampleNear, before.SampleExact)
	fmt.Fprintf(&b, "**Motif cap:** configured %.3f%% of kept documents, conservative fixed cap %d per monitored motif. Selected from %d sampled documents, 6-10 lexical words with at least one non-stopword content word; frequency-ranked top 5,000 candidates plus common first/last sentences. Actual maximum monitored DF: %.4f%%, phrase `%s`. Human originals were protected against motif rejection. A sampled discovery pass cannot certify absence of every frequent unmonitored phrase.\n", 100*filter.RequestedMaxShare, filter.MotifCap, before.SampleCount, 100*filter.ActualMaxMotifShare, filter.MaxMotif)
	if filter.ActualMaxMotifShare > filter.RequestedMaxShare {
		fmt.Fprintf(&b, "**Warning:** monitored motif cap exceeded after keeping protected human entries; re-run with a stricter explicit cap if needed.\n")
	}
	fmt.Fprintf(&b, "\n## Frozen-tokenizer exposure\n\n")
	fmt.Fprintf(&b, "Tokenizer: `%s`. Hugging Face ByteLevel BPE; no added BOS/EOS tokens in counts (include_special_tokens=%v). The totals below are **sample means scaled** to input/kept documents, not full tokenization.\n\n", tokens.Tokenizer, tokens.IncludeSpecialTokens)
	fmt.Fprintf(&b, "| Measure | Before | After |\n|---|---:|---:|\n")
	fmt.Fprintf(&b, "| Sampled documents | %d | %d |\n", tokens.BeforeDocuments, tokens.AfterDocuments)
	fmt.Fprintf(&b, "| Tokens in sample | %d | %d |\n", tokens.BeforeTokens, tokens.AfterTokens)
	fmt.Fprintf(&b, "| Mean tokens / story | %.2f | %.2f |\n", float64(tokens.BeforeTokens)/float64(tokens.BeforeDocuments), float64(tokens.AfterTokens)/float64(tokens.AfterDocuments))
	fmt.Fprintf(&b, "| Scaled tokens | %d | %d |\n", tokens.BeforeScaledTokens, tokens.AfterScaledTokens)
	fmt.Fprintf(&b, "| Words (all documents, lexical count) | %d | %d |\n", filter.BeforeWords, filter.AfterWords)
	fmt.Fprintf(&b, "\n## Repeated language and moral endings\n\n")
	fmt.Fprintf(&b, "Moral-ending lexical heuristic (last 450 characters matching learned/realized/understood, treasure, lesson, friendship, kindness, etc.): **%d/%d = %.2f%% before**, **%d/%d = %.2f%% after** (sampled, not semantic classification).\n\n", before.SampleMoral, before.SampleCount, 100*float64(before.SampleMoral)/float64(before.SampleCount), after.SampleMoral, after.SampleCount, 100*float64(after.SampleMoral)/float64(after.SampleCount))
	fmt.Fprintf(&b, "### Top 20 6-10-word phrases before\n\n| Phrase | Sample DF | Estimated full DF | Sample share |\n|---|---:|---:|---:|\n")
	for _, p := range before.Top200[:min(20, len(before.Top200))] {
		fmt.Fprintf(&b, "| %s | %d | %d | %.3f%% |\n", p.Phrase, p.SampleDF, p.EstimatedFullDF, 100*float64(p.SampleDF)/float64(before.SampleCount))
	}
	fmt.Fprintf(&b, "\n### Top 20 6-10-word phrases after\n\n| Phrase | Sample DF | Estimated kept DF | Sample share |\n|---|---:|---:|---:|\n")
	for _, p := range after.Top200[:min(20, len(after.Top200))] {
		estimate := int(math.Round(float64(p.SampleDF) * float64(filter.Kept) / float64(after.SampleCount)))
		fmt.Fprintf(&b, "| %s | %d | %d | %.3f%% |\n", p.Phrase, p.SampleDF, estimate, 100*float64(p.SampleDF)/float64(after.SampleCount))
	}
	fmt.Fprintf(&b, "\n### Top opening sentences (sampled)\n\n| Normalized opening | Sample DF | Scaled full DF |\n|---|---:|---:|\n")
	for _, s := range before.Openings[:min(30, len(before.Openings))] {
		fmt.Fprintf(&b, "| %s | %d | %d |\n", truncate(s.Sentence, 125), s.SampleDF, s.EstimatedFullDF)
	}
	fmt.Fprintf(&b, "\n### Top closing sentences (sampled)\n\n| Normalized ending | Sample DF | Scaled full DF |\n|---|---:|---:|\n")
	for _, s := range before.Closings[:min(30, len(before.Closings))] {
		fmt.Fprintf(&b, "| %s | %d | %d |\n", truncate(s.Sentence, 125), s.SampleDF, s.EstimatedFullDF)
	}
	fmt.Fprintf(&b, "\nThe complete **top 200 phrases** with document frequencies are in `top200_phrases.tsv`, while `analysis.json` records the full 5,000-candidate motif shortlist and top 100 openings/closings. All quoted frequencies are estimates from %d uniformly hash-selected input documents unless stated as full-corpus measurements.\n", before.SampleCount)
	for _, group := range []struct {
		name  string
		items []sampleEntry
		file  string
	}{
		{"Kept", keptSamples, "spotcheck_kept.jsonl"},
		{"Dropped", droppedSamples, "spotcheck_dropped.jsonl"},
	} {
		fmt.Fprintf(&b, "\n## 20 random %s spot checks\n\nFull, untruncated texts: `%s`. The list below is only a reading preview.\n\n", strings.ToLower(group.name), group.file)
		for i, s := range group.items {
			fmt.Fprintf(&b, "%d. %s\n", i+1, excerpt(s.Text, 230))
		}
	}
	fmt.Fprintf(&b, "\n## Verification and boundaries\n\n")
	fmt.Fprintf(&b, "- Filter is a new standalone Go tool. It does not overwrite source JSONL/parquet, training bins, or the live training run.\n")
	fmt.Fprintf(&b, "- Near-dedup is LSH candidate search with exact 5-shingle Jaccard verification, not complete O(N²) exhaustive pairwise comparison. Other semantically similar stories may remain.\n")
	fmt.Fprintf(&b, "- The motif cap applies to the discovered frequent candidate phrases/openings/closings, not every possible low-frequency n-gram, and the human tail is preserved.\n")
	fmt.Fprintf(&b, "- No claim of improved model quality without a blinded run; this is a corpus intervention.\n")
	fmt.Fprintf(&b, "- Re-run commands: `GO111MODULE=off go test ./tools/stories_detemplate`; `GO111MODULE=off go run ./tools/stories_detemplate -mode analyze -in <input> -outdir <outdir>`; then `-mode filter` with the same paths.\n")
	if err := os.WriteFile(filepath.Join(outdir, "REPORT.md"), b.Bytes(), 0644); err != nil {
		return err
	}
	var tsv bytes.Buffer
	tsv.WriteString("rank\tphrase\tsample_doc_frequency\testimated_full_doc_frequency\tsample_docs\n")
	for i, p := range before.Top200 {
		fmt.Fprintf(&tsv, "%d\t%s\t%d\t%d\t%d\n", i+1, p.Phrase, p.SampleDF, p.EstimatedFullDF, before.SampleCount)
	}
	return os.WriteFile(filepath.Join(outdir, "top200_phrases.tsv"), tsv.Bytes(), 0644)
}

func truncate(s string, limit int) string {
	r := []rune(s)
	if len(r) <= limit {
		return s
	}
	return string(r[:limit]) + "…"
}
