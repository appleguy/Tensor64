// scan.go: stream uint16 token bins once and count occurrences of the eval 13-gram hashes.
// usage: go run scan.go grams.bin out.tsv bin1 [bin2 ...]   (out: gram index, then one count per bin)
package main

import (
	"encoding/binary"
	"fmt"
	"os"
	"sort"
	"sync"
)

const (
	N     = 13
	P     = uint64(1000003)
	chunk = 1 << 26
	bits  = 28 // prefilter 2^28 bits = 32 MB, ~0.02% fill
)

func main() {
	gb, _ := os.ReadFile(os.Args[1])
	ng := len(gb) / 8
	set := make(map[uint64]int, ng)
	pre := make([]uint64, 1<<(bits-6))
	for i := 0; i < ng; i++ {
		h := binary.LittleEndian.Uint64(gb[i*8:])
		set[h] = i
		k := h >> (64 - bits)
		pre[k>>6] |= 1 << (k & 63)
	}
	var pn uint64 = 1
	for i := 0; i < N; i++ {
		pn *= P
	}
	bins := os.Args[3:]
	counts := make([][]uint32, len(bins))
	for b, path := range bins {
		counts[b] = make([]uint32, ng)
		f, err := os.Open(path)
		if err != nil {
			panic(err)
		}
		st, _ := f.Stat()
		ntok := st.Size() / 2
		var mu sync.Mutex
		var wg sync.WaitGroup
		next := int64(0)
		for w := 0; w < 16; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				buf := make([]byte, (chunk+N)*2)
				local := make([]uint32, ng)
				for {
					mu.Lock()
					lo := next
					next += chunk
					mu.Unlock()
					if lo >= ntok {
						break
					}
					hi := lo + chunk + N - 1
					if hi > ntok {
						hi = ntok
					}
					n, _ := f.ReadAt(buf[:(hi-lo)*2], lo*2)
					m := n / 2
					if m < N {
						continue
					}
					var h uint64
					for i := 0; i < N; i++ {
						h = h*P + uint64(binary.LittleEndian.Uint16(buf[i*2:])) + 1
					}
					last := m - N + 1 // windows starting in [0,last); keep only starts < chunk
					if last > chunk {
						last = chunk
					}
					for i := 0; i < last; i++ {
						k := h >> (64 - bits)
						if pre[k>>6]>>(k&63)&1 != 0 {
							if gi, ok := set[h]; ok {
								local[gi]++
							}
						}
						if i+N < m {
							h = h*P + uint64(binary.LittleEndian.Uint16(buf[(i+N)*2:])) + 1 -
								(uint64(binary.LittleEndian.Uint16(buf[i*2:]))+1)*pn
						}
					}
				}
				mu.Lock()
				for i, c := range local {
					counts[b][i] += c
				}
				mu.Unlock()
			}()
		}
		wg.Wait()
		f.Close()
		fmt.Fprintln(os.Stderr, "done", path, ntok)
	}
	out, _ := os.Create(os.Args[2])
	idx := make([]int, ng)
	for i := range idx {
		idx[i] = i
	}
	sort.Ints(idx)
	for _, i := range idx {
		fmt.Fprintf(out, "%d", i)
		for b := range bins {
			fmt.Fprintf(out, "\t%d", counts[b][i])
		}
		fmt.Fprintln(out)
	}
	out.Close()
}
