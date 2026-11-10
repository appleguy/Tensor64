package panel

import (
	"fmt"
	"strings"
	"testing"
)

func TestValidatorRules(t *testing.T) {
	base := Pair{"Where is the Eiffel Tower?", "Paris.", "The Eiffel Tower is in Paris.", "place"}
	passage := "The Eiffel Tower is in Paris."
	check := func(p Pair, existing []Item, want string) {
		t.Helper()
		i, d := Validate("q1", passage, "sha", p, existing)
		if want == "" {
			if d != nil || i.Category != "facts" {
				t.Fatalf("unexpected drop %+v", d)
			}
			return
		}
		if d == nil || !strings.Contains(strings.Join(d.Reasons, ","), want) {
			t.Fatalf("missing %s: %+v", want, d)
		}
	}
	check(base, nil, "")
	p := base
	p.Evidence = "not present"
	check(p, nil, "evidence_not_verbatim")
	p = base
	p.Answer = "<think>hidden</think> Paris."
	check(p, nil, "answer_contains_thinking_markup")
	p = base
	p.Answer = strings.Repeat("word ", 26)
	check(p, nil, "answer_over_25_words")
	p = base
	p.Question = "What does the article say?"
	check(p, nil, "question_mentions_source")
	p = base
	p.Question = "She lives where?"
	check(p, nil, "question_starts_pronoun")
	check(base, []Item{{Prompt: "Where is the Eiffel Tower?", Reference: "different"}}, "duplicate_or_near_duplicate")
	p = base
	p.Kind = "number"
	i, d := Validate("id", passage, "sha", p, nil)
	if d != nil || i.Category != "names_numbers" {
		t.Fatal(i, d)
	}
}
func TestNearDuplicates(t *testing.T) {
	if !Near("A blue green yellow brown dog", "A blue green yellow brown dog!") {
		t.Fatal("exact miss")
	}
	if !Near("the blue green yellow brown dog", "the blue green yellow brown dog today") {
		t.Fatal("near miss")
	}
	if !Near("Cartridge", "cartridges") {
		t.Fatal("short fuzzy miss")
	}
	if Near("yes", "yep") || Near("the blue dog", "the blue cat") {
		t.Fatal("overbroad near match")
	}
}
func TestRenderWindowAndDecode(t *testing.T) {
	p, e := Render("{{source_id}}: {{passage}}", "id", "source")
	if e != nil || p != "id: source" {
		t.Fatal(p, e)
	}
	if _, e = Render("{{passage}}", "id", "x"); e == nil {
		t.Fatal("missing source id")
	}
	long := strings.Repeat("abc ", 1501)
	if got := Window(long); len(words(got)) != 1500 || !strings.HasPrefix(long, got) {
		t.Fatal("bad window")
	}
	if _, e = DecodePairs([]byte(`{"pairs":[]} garbage`)); e == nil {
		t.Fatal("trailing garbage")
	}
	if _, e = DecodePairs([]byte(`{"pairs":[]}`)); e != nil {
		t.Fatal(e)
	}
}
func TestPersonaItems(t *testing.T) {
	items := PersonaItems("specsha")
	if len(items) < 40 || len(items) > 60 {
		t.Fatal(len(items))
	}
	seen := map[string]bool{}
	for _, i := range items {
		if seen[i.ID] || i.Prompt == "" || i.Reference == "" || i.SourceSHA != "specsha" || len(words(i.Reference)) > 25 {
			t.Fatal(fmt.Sprintf("invalid item %+v", i))
		}
		if i.Category != "persona" && i.Category != "greeting" {
			t.Fatal(i.Category)
		}
		seen[i.ID] = true
	}
}

func TestPersonaUniqueAfterFiltering(t *testing.T) {
	var accepted []Item
	for _, item := range PersonaItems("spec") {
		if !Duplicate(item, accepted) {
			accepted = append(accepted, item)
		}
	}
	if len(accepted) < 40 {
		t.Fatalf("only %d distinct persona/greeting templates", len(accepted))
	}
}

func TestContextRawAndBounds(t *testing.T) {
	s := "Navigation: skip\nBefore. The\u00a0tower is in Paris. Next."
	w, e := Context(s, "The\u00a0tower is in Paris.")
	if e != nil || w != "The\u00a0tower is in Paris." {
		t.Fatal(w, e)
	}
	if _, e = Context(s, "The tower is in Paris."); e == nil {
		t.Fatal("normalized evidence accepted")
	}
	if _, e = Context(s, "Navigation: skip"); e == nil {
		t.Fatal("boilerplate evidence accepted")
	}
	if _, e = Context(strings.Repeat("word ", 121)+"end.", "end."); e == nil {
		t.Fatal("oversized context accepted")
	}
	if got := UserContent(w, " Where? "); got != "Context:\n"+w+"\n\nQuestion: Where?" {
		t.Fatal(got)
	}
}

func TestCorrectnessPersona(t *testing.T) {
	items := CorrectnessPersona("spec")
	if len(items) != 20 {
		t.Fatal(len(items))
	}
	ids := map[string]bool{}
	for i, x := range items {
		if ids[x.ID] || x.SourceSHA != "spec" || len(words(x.Reference)) > 25 {
			t.Fatal(x)
		}
		ids[x.ID] = true
		if i < 12 && (x.Category != "persona" || x.Rubric != "") {
			t.Fatal(x)
		}
		if i >= 12 && (x.Category != "greeting" || x.Rubric == "") {
			t.Fatal(x)
		}
	}
}
