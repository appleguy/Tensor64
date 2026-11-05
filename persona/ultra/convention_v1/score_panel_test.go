package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestSelfTestContract(t *testing.T) {
	var output bytes.Buffer
	if err := runSelfTest(&output); err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(output.String(), "PASS score_panel self-test") {
		t.Fatalf("unexpected self-test output: %q", output.String())
	}
}

func TestPanelJSONEnvelopeAndPrivateOverlapFilter(t *testing.T) {
	panelJSON := `{"prompts":[{"id":"P1","text":"How do cartridges load so fast?"}]}`
	panel, err := parsePanel([]byte(panelJSON), "fixture")
	if err != nil {
		t.Fatal(err)
	}
	if len(panel) != 1 || panel[0].Question != "How do cartridges load so fast?" {
		t.Fatalf("unexpected panel: %+v", panel)
	}
	if got := ngramSignatures(panel[0].Question); len(got) != 2 {
		t.Fatalf("five-token signatures=%d, want 2", len(got))
	}
}

func TestAxisSeparationAndWhitespaceTokenFallback(t *testing.T) {
	item := PanelItem{
		ID: "P1", Question: "What do the graphics chips do?",
		MustInclude:      [][]string{{"Reality Coprocessor"}, {"graphics"}},
		NeutralReference: "It draws graphics.", UltraReference: "My Reality Coprocessor draws graphics.",
	}
	text := "My Reality Coprocessor handles graphics with care. It works with the RSP and RDP. That is my favorite part."
	result := scoreItem(item, Answer{ID: "P1", Answer: text, EOS: boolPtr(true)})
	if result.Scores.Factuality != 2 || result.Scores.Persona != 2 || result.TokenCountSource != "whitespace_estimate" {
		t.Fatalf("unexpected separated scores: %+v", result)
	}
}

func boolPtr(v bool) *bool { return &v }
