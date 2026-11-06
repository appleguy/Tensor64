package g3layout_events

import (
	"fmt"
	"sort"
)

// Binding is supplied per allocation instance, identified by the line of its
// successful allocation event. Reservation and phase claims need independent
// source evidence; requested bytes alone establish neither.
type Binding struct {
	StartLine int      `json:"start_line"`
	Reserved  uint64   `json:"reserved_bytes"`
	Alignment uint64   `json:"alignment_bytes"`
	Phases    []string `json:"phases"`
	Evidence  string   `json:"evidence"`
}

type BoundAllocation struct {
	Allocation
	Binding
}

// Bind refuses to infer phases or allocator overhead. The caller must provide
// every allocation exactly once and the full set of declared phase names.
// This checks consistency, not the truth of the cited source evidence.
func Bind(allocs []Allocation, bindings []Binding, phases []string, static []Extent) ([]BoundAllocation, error) {
	validPhases := map[string]bool{}
	for _, p := range phases {
		if p == "" || validPhases[p] {
			return nil, fmt.Errorf("empty or duplicate phase %q", p)
		}
		validPhases[p] = true
	}
	byLine := map[int]Binding{}
	for _, b := range bindings {
		if b.StartLine <= 0 || byLine[b.StartLine].StartLine != 0 {
			return nil, fmt.Errorf("invalid or duplicate binding line %d", b.StartLine)
		}
		byLine[b.StartLine] = b
	}
	var out []BoundAllocation
	for _, a := range allocs {
		b, ok := byLine[a.StartLine]
		if !ok {
			return nil, fmt.Errorf("line %d: missing binding", a.StartLine)
		}
		delete(byLine, a.StartLine)
		if b.Evidence == "" || b.Reserved < a.Bytes || b.Alignment == 0 || b.Alignment&(b.Alignment-1) != 0 || a.Offset%b.Alignment != 0 || a.Offset >= RDRAMBytes || b.Reserved > RDRAMBytes-a.Offset {
			return nil, fmt.Errorf("line %d: invalid reservation or evidence", a.StartLine)
		}
		if len(b.Phases) == 0 {
			return nil, fmt.Errorf("line %d: missing phases", a.StartLine)
		}
		seen := map[string]bool{}
		for _, p := range b.Phases {
			if !validPhases[p] || seen[p] {
				return nil, fmt.Errorf("line %d: unknown or duplicate phase %q", a.StartLine, p)
			}
			seen[p] = true
		}
		x := Extent{a.ID, a.Offset, b.Reserved}
		for _, s := range static {
			if overlap(x, s) {
				return nil, fmt.Errorf("line %d: reservation overlaps static %s", a.StartLine, s.ID)
			}
		}
		for _, old := range out {
			if !overlap(x, Extent{old.ID, old.Offset, old.Reserved}) {
				continue
			}
			// Even disjoint asserted phases cannot override observed coexistence.
			if (old.EndLine == 0 || a.StartLine < old.EndLine) && (a.EndLine == 0 || old.Allocation.StartLine < a.EndLine) {
				return nil, fmt.Errorf("line %d: reservations overlap while live", a.StartLine)
			}
			for _, p := range old.Phases {
				if seen[p] {
					return nil, fmt.Errorf("line %d: reservations overlap in phase %s", a.StartLine, p)
				}
			}
		}
		out = append(out, BoundAllocation{a, b})
	}
	if len(byLine) != 0 {
		return nil, fmt.Errorf("binding without allocation")
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Allocation.StartLine < out[j].Allocation.StartLine })
	return out, nil
}
