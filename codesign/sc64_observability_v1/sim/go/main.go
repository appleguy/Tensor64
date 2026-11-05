// SPDX-License-Identifier: GPL-3.0-or-later
// Analyze a mapped observer, with FF boundaries and conservative cell arcs.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
)

type bits []any
type cell struct {
	Type        string            `json:"type"`
	Directions  map[string]string `json:"port_directions"`
	Connections map[string]bits   `json:"connections"`
}
type net struct {
	Bits      bits   `json:"bits"`
	Direction string `json:"direction"`
}
type module struct {
	Cells map[string]cell `json:"cells"`
	Nets  map[string]net  `json:"netnames"`
	Ports map[string]net  `json:"ports"`
}
type path struct {
	Levels int `json:"cell_levels"`
	LUT    int `json:"lut4_levels"`
	Carry  int `json:"ccu2d_levels"`
}
type graph struct {
	m        module
	driver   map[int]string
	source   map[int]bool
	memo     map[int]path
	visiting map[int]bool
}

func id(v any) (int, bool) { n, ok := v.(float64); return int(n), ok }
func newGraph(m module) (*graph, error) {
	g := &graph{m: m, driver: map[int]string{}, source: map[int]bool{}, memo: map[int]path{}, visiting: map[int]bool{}}
	for _, p := range m.Ports {
		if p.Direction == "input" {
			for _, b := range p.Bits {
				if n, ok := id(b); ok {
					g.source[n] = true
				}
			}
		}
	}
	for name, c := range m.Cells {
		if c.Type != "LUT4" && c.Type != "CCU2D" && c.Type != "TRELLIS_FF" {
			return nil, fmt.Errorf("unsupported mapped cell %s: %s", name, c.Type)
		}
		for p, bb := range c.Connections {
			if c.Directions[p] == "output" {
				for _, b := range bb {
					if n, ok := id(b); ok {
						if c.Type == "TRELLIS_FF" {
							g.source[n] = true
						} else {
							if old, exists := g.driver[n]; exists {
								return nil, fmt.Errorf("multiple drivers bit %d: %s / %s", n, old, name)
							}
							g.driver[n] = name
						}
					}
				}
			}
		}
	}
	return g, nil
}
func (g *graph) depth(v any) (path, error) {
	n, ok := id(v)
	if !ok {
		return path{}, nil
	}
	if g.source[n] {
		return path{}, nil
	}
	if p, exists := g.memo[n]; exists {
		return p, nil
	}
	if g.visiting[n] {
		return path{}, fmt.Errorf("combinational cycle at bit %d", n)
	}
	name, exists := g.driver[n]
	if !exists {
		return path{}, fmt.Errorf("undriven bit %d", n)
	}
	g.visiting[n] = true
	c := g.m.Cells[name]
	best := path{}
	// All input-to-output arcs are included, including conservative CCU2D arcs.
	// Sorted ports make tie selection reproducible.
	ports := make([]string, 0, len(c.Connections))
	for p := range c.Connections {
		ports = append(ports, p)
	}
	sort.Strings(ports)
	for _, p := range ports {
		if c.Directions[p] == "input" {
			for _, b := range c.Connections[p] {
				q, err := g.depth(b)
				if err != nil {
					return path{}, err
				}
				if q.Levels > best.Levels {
					best = q
				}
			}
		}
	}
	best.Levels++
	if c.Type == "LUT4" {
		best.LUT++
	} else {
		best.Carry++
	}
	g.visiting[n] = false
	g.memo[n] = best
	return best, nil
}
func (g *graph) sinks(c cell) (path, error) {
	best := path{}
	for _, p := range []string{"DI", "CE", "LSR"} {
		for _, b := range c.Connections[p] {
			q, err := g.depth(b)
			if err != nil {
				return path{}, err
			}
			if q.Levels > best.Levels {
				best = q
			}
		}
	}
	return best, nil
}
func analyze(m module) (map[string]path, map[string]int, error) {
	g, err := newGraph(m)
	if err != nil {
		return nil, nil, err
	}
	counts := map[string]int{}
	qff := map[int]cell{}
	for _, c := range m.Cells {
		counts[c.Type]++
		if c.Type == "TRELLIS_FF" {
			for _, b := range c.Connections["Q"] {
				if n, ok := id(b); ok {
					qff[n] = c
				}
			}
		}
	}
	result := map[string]path{}
	for name, net := range m.Nets {
		if !(strings.HasPrefix(name, "count[") || strings.HasPrefix(name, "age[") || strings.HasPrefix(name, "maximum[") || name == "overflow" || name == "clipped" || name == "sequence_id" || name == "active" || name == "valid" || name == "partial" || name == "censored" || name == "censored_read" || name == "censored_write" || name == "overlap_seen" || name == "previous_busy" || name == "previous_error" || name == "operation" || name == "incomplete") {
			continue
		}
		best := path{}
		found := false
		for _, b := range net.Bits {
			if n, ok := id(b); ok {
				if c, exists := qff[n]; exists {
					found = true
					q, e := g.sinks(c)
					if e != nil {
						return nil, nil, e
					}
					if q.Levels > best.Levels {
						best = q
					}
				}
			}
		}
		if found {
			result[name] = best
		}
	}
	for name, p := range m.Ports {
		if p.Direction == "output" {
			best := path{}
			for _, b := range p.Bits {
				q, e := g.depth(b)
				if e != nil {
					return nil, nil, e
				}
				if q.Levels > best.Levels {
					best = q
				}
			}
			result["output:"+name] = best
		}
	}
	return result, counts, nil
}
func run() error {
	if len(os.Args) != 2 {
		return fmt.Errorf("usage: netdepth mapped-observer.json")
	}
	f, err := os.Open(os.Args[1])
	if err != nil {
		return err
	}
	defer f.Close()
	var design struct {
		Modules map[string]module `json:"modules"`
	}
	if err = json.NewDecoder(f).Decode(&design); err != nil {
		return err
	}
	m, ok := design.Modules["sc64_observe"]
	if !ok {
		return fmt.Errorf("missing sc64_observe")
	}
	paths, counts, err := analyze(m)
	if err != nil {
		return err
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(struct {
		Method string          `json:"method"`
		Cells  map[string]int  `json:"cells"`
		Paths  map[string]path `json:"paths"`
	}{"Conservative mapped-cell levels from input/FF-Q to FF DI/CE/LSR or output; LUT4 and CCU2D each one level; no ns, placement, routing or timing closure", counts, paths})
}
func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
