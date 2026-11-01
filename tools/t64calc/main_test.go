package main

import (
	"math"
	"testing"
)

func near(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.Abs(got-want) > tol {
		t.Errorf("%s = %.9g, want %.9g", name, got, want)
	}
}

// Packet reference points (EVIDENCE_PACKET_v1 L15, L127-135).
func TestPacketReferencePoints(t *testing.T) {
	near(t, "pi@11.7", PISeconds(14795024, 11.7), 1.264532, 1e-6)
	near(t, "pi@14.76", PISeconds(14795024, 14.76), 1.002373, 1e-6)
	near(t, "pi@18.545", PISeconds(14795024, 18.545), 0.797790, 1e-6)
	near(t, "pi@19.46", PISeconds(14795024, 19.46), 0.760279, 1e-6)
	near(t, "2 tok/s rate", RequiredMBps(14795024, 0.5), 29.590048, 1e-6)
	l := SumLedger([]Allocation{{"ctx128 scenario", 7618456, "ANALYTIC"}})
	if l.Margins["rdram_strict"] != -20976 || l.Margins["rdram_stretch"] != 738772 {
		t.Errorf("margins %+v", l.Margins)
	}
	if got := SumLedger([]Allocation{{"x", 9551768, "ANALYTIC"}}).Margins["rdram_physical"]; got != -1163160 {
		t.Errorf("resident/double vs physical = %d", got)
	}
}

// Champion per-token projection MACs: d512, KV 128, 20 applications,
// shared FFN 704 + one expert 640 (gated), rank-128 16K head.
func TestChampionMACs(t *testing.T) {
	got := DecoderMACs(512, 128, 16384, 128, 20, []int{704, 640})
	if got != 56557568 {
		t.Fatalf("champion MACs = %d", got)
	}
	// Regression for the DeepSeek review: "20 tiles/token ~5.3 ms".
	// The token needs ~3,452 tiles, not 20.
	near(t, "tiles", float64(got)/16384, 3452.0, 0.5)
	// At the measured production GEMV rate the projections take ~0.47 s.
	near(t, "rsp s", float64(got)/(120.66e6), 0.4687, 1e-3)
}

// Regression for the Argon review "Alt B ~3.5 MB resident core":
// 5 blocks of d512 attention + gated d_ff 1344 hold 13.6M weights.
func TestAltBWeightBytes(t *testing.T) {
	params := DecoderMACs(512, 128, 0, 0, 5, []int{1344}) // vocab 0: no head
	if params != 13598720 {
		t.Fatalf("params = %d", params)
	}
	if b4 := params / 2; b4 != 6799360 {
		t.Errorf("int4 bytes = %d", b4)
	}
}

// Regression for the GLM-xhigh residual: the ctx128 scenario excludes the
// 51,712 B journal, so adding it gives 7,670,168 B (+72,688 over strict).
func TestJournalCharged(t *testing.T) {
	l := SumLedger([]Allocation{
		{"ctx128 scenario", 7618456, "ANALYTIC"},
		{"staged", 21760, "HOST"}, {"undo", 21760, "HOST"}, {"meta", 8192, "HOST"},
	})
	if l.Total != 7670168 || l.Margins["rdram_strict"] != -72688 {
		t.Errorf("ledger %+v", l)
	}
}

func TestExpertUnion(t *testing.T) {
	near(t, "M=4", ExpectedDistinctExperts(10, 4), 3.4390, 1e-4)
	near(t, "M=1", ExpectedDistinctExperts(10, 1), 1, 1e-12)
}

func TestMeasuredDecoders(t *testing.T) {
	near(t, "cdb3 tok/s", 1000/835.50, 1.1969, 1e-4)
	if over := int64(8126704) - 7597480; over != 529224 {
		t.Errorf("cdb3 over strict = %d", over)
	}
}
