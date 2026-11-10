package main

import (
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
			rs = append(rs, Review{id, v, map[string]int{"correctness": 3, "coherence": 3, "usefulness": 3, "voice": 3}, d})
		}
	}
	got, e := evaluate(keys, rs)
	if e != nil || !got.Pass {
		t.Fatal(got, e)
	}
	if _, e = evaluate(keys, rs[:89]); e == nil {
		t.Fatal("accepted incomplete result")
	}
	rs[0].ID = rs[1].ID
	if _, e = evaluate(keys, rs); e == nil {
		t.Fatal("accepted duplicate")
	}
}
