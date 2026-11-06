package g3layout_events

import "testing"

func TestBindReservationAndPhases(t *testing.T) {
	a := []Allocation{{Extent: Extent{"a", 1024, 8}, StartLine: 1, EndLine: 2}, {Extent: Extent{"b", 1024, 8}, StartLine: 3, EndLine: 4}}
	b := []Binding{{1, 16, 8, []string{"load"}, "allocator source"}, {3, 16, 8, []string{"decode"}, "allocator source"}}
	if _, err := Bind(a, b, []string{"load", "decode"}, nil); err != nil {
		t.Fatal(err)
	}
	b[1].Phases = []string{"load"}
	if _, err := Bind(a, b, []string{"load", "decode"}, nil); err == nil {
		t.Fatal("accepted phase overlap")
	}
	b[1].Phases = []string{"decode"}
	a[0].EndLine = 4
	if _, err := Bind(a, b, []string{"load", "decode"}, nil); err == nil {
		t.Fatal("accepted observed overlap")
	}
	a[0].EndLine = 2
	b[0].Reserved = 7
	if _, err := Bind(a, b, []string{"load", "decode"}, nil); err == nil {
		t.Fatal("accepted undersized reservation")
	}
	b[0].Reserved = 16
	b[0].Evidence = ""
	if _, err := Bind(a, b, []string{"load", "decode"}, nil); err == nil {
		t.Fatal("accepted unsupported binding")
	}
}
