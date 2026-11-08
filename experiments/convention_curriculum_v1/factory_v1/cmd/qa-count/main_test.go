package main

import "testing"

func TestUniqueLabels(t *testing.T) {
	c := counter{seen: map[string]bool{}}
	r := record{Accepted: true, Labels: []int{-100, 42, 1}, Supervised: 2}
	if e := c.add(r); e != nil {
		t.Fatal(e)
	}
	if e := c.add(r); e != nil {
		t.Fatal(e)
	}
	if c.Labels != 2 || c.Duplicates != 1 {
		t.Fatal(c)
	}
	r.Labels = []int{42, 2}
	if c.add(r) == nil {
		t.Fatal("missing EOS accepted")
	}
}
