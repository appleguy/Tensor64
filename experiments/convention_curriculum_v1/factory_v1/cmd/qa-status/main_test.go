package main

import (
	"strings"
	"testing"
	"time"
)

func TestLine(t *testing.T) {
	now := time.Unix(10000, 0)
	s := []sample{{at: now.Add(-time.Hour), total: 100, reconstructed: true}, {at: now, total: 200, counts: [4]int{50, 50, 50, 50}}}
	got := line(s)
	if !strings.Contains(got, "rate_reconstructed-approx=100_labels/hour") || !strings.Contains(got, "total_unique=200") {
		t.Fatal(got)
	}
	if !strings.Contains(line(s[1:]), "last-hour-rate=unavailable") {
		t.Fatal("missing unavailable")
	}
}
