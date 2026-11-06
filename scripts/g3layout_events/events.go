// Package g3layout_events validates guest allocation observations. Event order
// is evidence of coexistence, not evidence of named execution phases.
package g3layout_events

import (
	"bufio"
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"
)

const RDRAMBytes uint64 = 8 * 1024 * 1024

type Extent struct {
	ID            string
	Offset, Bytes uint64
}
type Allocation struct {
	Extent
	StartLine, EndLine int
}

var identifier = regexp.MustCompile(`^[a-z][a-z0-9_]{0,63}$`)

// Parse returns successful placements, preserving every allocation instance,
// including reused IDs and addresses. EndLine zero means live at capture end.
// Static sections must be passed once each; nested symbols such as state/KV
// are not independent allocations. Requested sizes are not reservation sizes.
func Parse(r io.Reader, static []Extent) ([]Allocation, error) {
	active := make(map[string]int)
	var result []Allocation
	s := bufio.NewScanner(r)
	s.Buffer(make([]byte, 4096), 1024*1024)
	line := 0
	for s.Scan() {
		line++
		text := s.Text()
		i := strings.Index(text, "T64ALLOC,")
		if i < 0 {
			continue
		}
		parts := strings.Split(strings.TrimSpace(text[i:]), ",")
		if len(parts) != 5 {
			return nil, fmt.Errorf("line %d: malformed event", line)
		}
		fields := map[string]string{}
		for _, part := range parts[1:] {
			k, v, ok := strings.Cut(part, "=")
			if !ok || v == "" || (k != "id" && k != "offset" && k != "bytes" && k != "live") {
				return nil, fmt.Errorf("line %d: invalid field", line)
			}
			if _, exists := fields[k]; exists {
				return nil, fmt.Errorf("line %d: duplicate field %s", line, k)
			}
			fields[k] = v
		}
		id := fields["id"]
		if !identifier.MatchString(id) {
			return nil, fmt.Errorf("line %d: invalid id", line)
		}
		off, e1 := strconv.ParseUint(fields["offset"], 0, 64)
		n, e2 := strconv.ParseUint(fields["bytes"], 0, 64)
		if e1 != nil || e2 != nil || n == 0 || off >= RDRAMBytes || n > RDRAMBytes-off {
			return nil, fmt.Errorf("line %d: invalid extent", line)
		}
		x := Extent{id, off, n}
		switch fields["live"] {
		case "1":
			if _, ok := active[id]; ok {
				return nil, fmt.Errorf("line %d: duplicate active id %s", line, id)
			}
			for _, a := range static {
				if overlap(x, a) {
					return nil, fmt.Errorf("line %d: %s overlaps static %s", line, id, a.ID)
				}
			}
			for _, ix := range active {
				if overlap(x, result[ix].Extent) {
					return nil, fmt.Errorf("line %d: %s overlaps live %s", line, id, result[ix].ID)
				}
			}
			active[id] = len(result)
			result = append(result, Allocation{Extent: x, StartLine: line})
		case "0":
			ix, ok := active[id]
			if !ok || result[ix].Offset != off || result[ix].Bytes != n {
				return nil, fmt.Errorf("line %d: unmatched free %s", line, id)
			}
			result[ix].EndLine = line
			delete(active, id)
		default:
			return nil, fmt.Errorf("line %d: invalid live", line)
		}
	}
	if err := s.Err(); err != nil {
		return nil, err
	}
	return result, nil
}

func overlap(a, b Extent) bool {
	// Subtraction avoids overflow even for malformed static input.
	if a.Offset <= b.Offset {
		return b.Offset-a.Offset < a.Bytes
	}
	return a.Offset-b.Offset < b.Bytes
}
