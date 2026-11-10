package main

import (
	"encoding/json"
	"fmt"
	"testing"
)

func TestCalibrationThresholdsAndCompleteness(t *testing.T) {
	var keys []Key
	var rs []Review
	for _, class := range []string{"good", "real_bad", "synthetic_a"} {
		for i := 0; i < 30; i++ {
			id := fmt.Sprintf("%s%d", class, i)
			keys = append(keys, Key{id, class})
			v := "reject"
			d := []string{"bad"}
			if class == "good" {
				v = "accept"
				d = nil
			}
			rs = append(rs, Review{ID: id, Verdict: v, Scores: map[string]int{"correctness": 3, "coherence": 3, "usefulness": 3, "voice": 3}, Defects: d})
		}
	}
	got, e := evaluate(keys, rs)
	if e != nil || !got.Pass {
		t.Fatal(got, e)
	}
	// The production critic schema names the field candidate_id.
	var prod []Review
	for _, r := range rs {
		b, _ := json.Marshal(map[string]any{"candidate_id": r.ID, "verdict": r.Verdict, "scores": r.Scores, "defects": r.Defects})
		var pr Review
		if e = json.Unmarshal(b, &pr); e != nil {
			t.Fatal(e)
		}
		prod = append(prod, pr)
	}
	if got, e = evaluate(keys, prod); e != nil || !got.Pass {
		t.Fatal("candidate_id reviews:", got, e)
	}
	prod[0].ID = "other"
	if _, e = evaluate(keys, prod); e == nil {
		t.Fatal("accepted id/candidate_id mismatch")
	}
	if _, e = evaluate(keys, rs[:89]); e == nil {
		t.Fatal("accepted incomplete result")
	}
	rs[0].ID = rs[1].ID
	if _, e = evaluate(keys, rs); e == nil {
		t.Fatal("accepted duplicate")
	}
}
