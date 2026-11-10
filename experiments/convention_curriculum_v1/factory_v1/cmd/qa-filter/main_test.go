package main

import (
	"reflect"
	"testing"
)

func qa(q, a string) candidate {
	return candidate{Messages: []message{{Role: "user", Content: q}, {Role: "assistant", Content: a}}}
}

func TestDefects(t *testing.T) {
	cases := []struct {
		c    candidate
		want []string
	}{
		{qa("Why do leaves change colour in autumn?", "Chlorophyll breaks down, so yellow and orange pigments show through."), nil},
		{qa("What processor does the N64 use?", "I can't verify that from what I have here."), []string{"cant_verify", "n64_probe"}},
		{qa("What does suppleness mean in horse training?", "Bending without stiffness. The source says it depends on relaxation."), []string{"source_mention"}},
		{qa("What does the article say about tides?", "The Moon's pull raises two bulges of water."), []string{"context_question"}},
		{qa("Do I need square-holed coins?", "No. Any three identical coins will do."), []string{"bare_no"}},
		{qa("Does a sprain mean a fracture?", "A sprain alone does not establish that a bone broke."), nil},
		{qa("Why does the checklist recommend gloves?", "They reduce the risk of infection."), []string{"context_question"}},
		{qa("What are the two parts of Part I of this final exam?", "One essay and two short answers."), []string{"context_question"}},
		{qa("How does the card activity get people talking?", "Each card asks a question."), []string{"context_question"}},
		{qa("Where did Samuel send his sons?", "The account names Bethel and Beersheba."), []string{"source_mention"}},
		{qa("What does I/O mean?", "Input and output: a tidy little hardware conversation."), []string{"tic"}},
		{qa("Who is a guide dog for?", "People who are blind or have low vision."), nil},
	}
	for _, tc := range cases {
		if got := defects(tc.c); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%q: got %v want %v", tc.c.Messages[0].Content, got, tc.want)
		}
	}
}
