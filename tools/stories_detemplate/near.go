package main

import "sort"

// Five-word shingle sets are sorted so Jaccard verification is exact for
// candidate pairs. LSH only proposes candidates; it never decides a drop.
func fiveShingles(ws []string) []uint64 {
	if len(ws) < 5 {
		return nil
	}
	p := prefixes(ws)
	a := make([]uint64, 0, len(ws)-4)
	for i := 0; i+5 <= len(ws); i++ {
		a = append(a, phraseHash(p, i, 5))
	}
	sort.Slice(a, func(i, j int) bool { return a[i] < a[j] })
	n := 0
	for _, h := range a {
		if n == 0 || a[n-1] != h {
			a[n] = h
			n++
		}
	}
	return a[:n]
}

func jaccardAtLeast80(a, b []uint64) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	mi, ma := len(a), len(b)
	if mi > ma {
		mi, ma = ma, mi
	}
	if 5*mi < 4*ma {
		return false
	}
	i, j, intersection := 0, 0, 0
	for i < len(a) && j < len(b) {
		if a[i] == b[j] {
			intersection++
			i++
			j++
		} else if a[i] < b[j] {
			i++
		} else {
			j++
		}
	}
	return 9*intersection >= 4*(len(a)+len(b))
}

func bandKeys(sh []uint64) []uint64 {
	if len(sh) < 4 {
		return nil
	}
	// Consistent-one-permutation LSH: stable partitioning prevents a single
	// insertion among the smallest hashes from shifting *all* band positions.
	// Take the four minimum hashes in each of eight disjoint hash buckets.
	var mins [8][4]uint64
	var counts [8]int
	for _, s := range sh {
		b := int(mix64(s) & 7)
		if counts[b] < 4 {
			mins[b][counts[b]] = s
			counts[b]++
		}
	}
	keys := make([]uint64, 0, 8)
	for b := 0; b < 8; b++ {
		if counts[b] != 4 {
			continue
		}
		h := mix64(uint64(b) + 0x6c73682d62616e64)
		for _, s := range mins[b] {
			h = mix64(h ^ s)
		}
		keys = append(keys, h)
	}
	return keys
}

// Each 4-minimum-hash band indexes two representatives. This constrains
// memory and worst-case probes on boilerplate-heavy corpora. A true positive
// always receives an exact 5-shingle Jaccard check; recall is approximate.
type nearIndex struct {
	docs        [][]uint64
	primary     map[uint64]uint32
	secondary   map[uint64]uint32
	comparisons int64
	sharedBands int64
}

func newNearIndex() *nearIndex {
	return &nearIndex{primary: make(map[uint64]uint32), secondary: make(map[uint64]uint32)}
}
func (n *nearIndex) isNear(sh []uint64) bool {
	var checked [16]uint32
	nChecked := 0
	for _, key := range bandKeys(sh) {
		for rep := 0; rep < 2; rep++ {
			var id uint32
			var ok bool
			if rep == 0 {
				id, ok = n.primary[key]
			} else {
				id, ok = n.secondary[key]
			}
			if !ok {
				continue
			}
			n.sharedBands++
			already := false
			for k := 0; k < nChecked; k++ {
				if checked[k] == id {
					already = true
					break
				}
			}
			if already {
				continue
			}
			checked[nChecked] = id
			nChecked++
			n.comparisons++
			if jaccardAtLeast80(sh, n.docs[id]) {
				return true
			}
		}
	}
	return false
}
func (n *nearIndex) add(sh []uint64) {
	id := uint32(len(n.docs))
	n.docs = append(n.docs, sh)
	for _, key := range bandKeys(sh) {
		if _, ok := n.primary[key]; !ok {
			n.primary[key] = id
		} else if _, ok := n.secondary[key]; !ok {
			n.secondary[key] = id
		}
	}
}
