// SPDX-License-Identifier: GPL-3.0-or-later
package main

import "testing"

func b(n int) bits { return bits{float64(n)} }
func TestSequentialBoundary(t *testing.T) {
	m := module{Ports: map[string]net{"in": {Bits: b(1), Direction: "input"}}, Cells: map[string]cell{
		"a":  {Type: "LUT4", Directions: map[string]string{"A": "input", "Z": "output"}, Connections: map[string]bits{"A": b(1), "Z": b(2)}},
		"b":  {Type: "CCU2D", Directions: map[string]string{"A0": "input", "COUT": "output"}, Connections: map[string]bits{"A0": b(2), "COUT": b(3)}},
		"ff": {Type: "TRELLIS_FF", Directions: map[string]string{"DI": "input", "Q": "output"}, Connections: map[string]bits{"DI": b(3), "Q": b(4)}},
	}}
	g, e := newGraph(m)
	if e != nil {
		t.Fatal(e)
	}
	p, e := g.depth(float64(3))
	if e != nil || p.Levels != 2 || p.LUT != 1 || p.Carry != 1 {
		t.Fatalf("%+v %v", p, e)
	}
	p, e = g.depth(float64(4))
	if e != nil || p.Levels != 0 {
		t.Fatalf("FF did not break path: %+v %v", p, e)
	}
}
func TestInvalidGraph(t *testing.T) {
	for _, input := range []int{2, 3} {
		m := module{Cells: map[string]cell{"a": {Type: "LUT4", Directions: map[string]string{"A": "input", "Z": "output"}, Connections: map[string]bits{"A": b(input), "Z": b(2)}}}}
		g, e := newGraph(m)
		if e != nil {
			t.Fatal(e)
		}
		if _, e = g.depth(float64(2)); e == nil {
			t.Fatal("accepted cycle or undriven input")
		}
	}
}
