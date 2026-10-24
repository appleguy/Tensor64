// lshband: parallel exact-hash + LSH band duplicate marking, semantics identical to g2_dedup_v2.py.
package main

import (
	"archive/zip"
	"bufio"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"
)

const bands = 14

type pair struct {
	k uint64
	i int32
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "lshband:", err)
		os.Exit(1)
	}
}

func parallel(n int, fn func(lo, hi int)) {
	p := runtime.GOMAXPROCS(0)
	var wg sync.WaitGroup
	for w := 0; w < p; w++ {
		lo, hi := n*w/p, n*(w+1)/p
		wg.Add(1)
		go func() { defer wg.Done(); fn(lo, hi) }()
	}
	wg.Wait()
}

// npyHeader parses a v1/v2 .npy header and returns the element count of a 1-D or 2-D array.
func readNpy(r io.Reader) (rows, cols int, err error) {
	var magic [8]byte
	if _, err = io.ReadFull(r, magic[:]); err != nil {
		return
	}
	var hl int
	if magic[6] == 1 {
		var b [2]byte
		if _, err = io.ReadFull(r, b[:]); err != nil {
			return
		}
		hl = int(binary.LittleEndian.Uint16(b[:]))
	} else {
		var b [4]byte
		if _, err = io.ReadFull(r, b[:]); err != nil {
			return
		}
		hl = int(binary.LittleEndian.Uint32(b[:]))
	}
	h := make([]byte, hl)
	if _, err = io.ReadFull(r, h); err != nil {
		return
	}
	s := string(h)
	if !strings.Contains(s, "'<u8'") || strings.Contains(s, "'fortran_order': True") {
		err = fmt.Errorf("unsupported npy header %q", s)
		return
	}
	i := strings.Index(s, "'shape': (")
	sh := s[i+len("'shape': ("):]
	sh = sh[:strings.Index(sh, ")")]
	parts := strings.Split(strings.ReplaceAll(sh, " ", ""), ",")
	rows, err = strconv.Atoi(parts[0])
	cols = 1
	if len(parts) > 1 && parts[1] != "" {
		cols, err = strconv.Atoi(parts[1])
	}
	return
}

func openEntry(zr *zip.ReadCloser, name string) io.ReadCloser {
	for _, f := range zr.File {
		if f.Name == name {
			rc, err := f.Open()
			must(err)
			return rc
		}
	}
	must(fmt.Errorf("missing %s", name))
	return nil
}

func rowsOf(path string) int {
	zr, err := zip.OpenReader(path)
	must(err)
	defer zr.Close()
	rc := openEntry(zr, "ex.npy")
	defer rc.Close()
	n, _, err := readNpy(bufio.NewReader(rc))
	must(err)
	return n
}

func loadInto(path string, sig []uint64, ex []uint64) {
	zr, err := zip.OpenReader(path)
	must(err)
	defer zr.Close()
	fill := func(name string, dst []uint64, wantCols int) {
		rc := openEntry(zr, name)
		defer rc.Close()
		br := bufio.NewReaderSize(rc, 1<<20)
		rows, cols, err := readNpy(br)
		must(err)
		if cols != wantCols || rows*cols != len(dst) {
			must(fmt.Errorf("%s %s shape %dx%d, want %d values", path, name, rows, cols, len(dst)))
		}
		_, err = io.ReadFull(br, unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*8))
		must(err)
	}
	if len(ex) > 0 {
		fill("sig.npy", sig, bands)
		fill("ex.npy", ex, 1)
	}
}

// firstOf returns rep[j] = smallest index j' with key(j') == key(j).
func firstOf(n int, key func(j int) uint64) []int32 {
	const nb = 1024
	p := runtime.GOMAXPROCS(0)
	cnt := make([][nb]int, p)
	var wg sync.WaitGroup
	for w := 0; w < p; w++ {
		lo, hi := n*w/p, n*(w+1)/p
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := lo; j < hi; j++ {
				cnt[w][key(j)>>54]++
			}
		}()
	}
	wg.Wait()
	start := make([]int, nb+1)
	pos := make([][nb]int, p)
	acc := 0
	for b := 0; b < nb; b++ {
		start[b] = acc
		for w := 0; w < p; w++ {
			pos[w][b] = acc
			acc += cnt[w][b]
		}
	}
	start[nb] = acc
	arr := make([]pair, n)
	for w := 0; w < p; w++ {
		lo, hi := n*w/p, n*(w+1)/p
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := lo; j < hi; j++ {
				k := key(j)
				b := k >> 54
				arr[pos[w][b]] = pair{k, int32(j)}
				pos[w][b]++
			}
		}()
	}
	wg.Wait()
	rep := make([]int32, n)
	jobs := make(chan int, nb)
	for b := 0; b < nb; b++ {
		jobs <- b
	}
	close(jobs)
	for w := 0; w < p; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for b := range jobs {
				s := arr[start[b]:start[b+1]]
				slices.SortFunc(s, func(a, c pair) int {
					if a.k != c.k {
						if a.k < c.k {
							return -1
						}
						return 1
					}
					return int(a.i) - int(c.i)
				})
				for x := 0; x < len(s); {
					y := x + 1
					for y < len(s) && s[y].k == s[x].k {
						y++
					}
					f := s[x].i
					for z := x; z < y; z++ {
						rep[s[z].i] = f
					}
					x = y
				}
			}
		}()
	}
	wg.Wait()
	return rep
}

func writeNpy(path string, descr string, n int, data []byte) {
	f, err := os.Create(path)
	must(err)
	defer f.Close()
	w := bufio.NewWriterSize(f, 1<<20)
	h := fmt.Sprintf("{'descr': '%s', 'fortran_order': False, 'shape': (%d,), }", descr, n)
	pad := 64 - (10+len(h)+1)%64
	h += strings.Repeat(" ", pad%64) + "\n"
	w.Write([]byte("\x93NUMPY\x01\x00"))
	var l [2]byte
	binary.LittleEndian.PutUint16(l[:], uint16(len(h)))
	w.Write(l[:])
	w.WriteString(h)
	w.Write(data)
	must(w.Flush())
}

func bandMain(args []string) {
	fs := flag.NewFlagSet("band", flag.ExitOnError)
	scratch := fs.String("scratch", "", "dir with <file>.npz")
	list := fs.String("list", "", "file with one jsonl name per line, in order")
	out := fs.String("out", "", "output dir")
	fs.Parse(args)
	t0 := time.Now()
	lb, err := os.ReadFile(*list)
	must(err)
	names := strings.Fields(string(lb))
	sizes := make([]int, len(names))
	parallel(len(names), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			sizes[i] = rowsOf(filepath.Join(*scratch, names[i]+".npz"))
		}
	})
	base := make([]int, len(names)+1)
	for i, s := range sizes {
		base[i+1] = base[i] + s
	}
	n := base[len(names)]
	sig := make([]uint64, n*bands)
	ex := make([]uint64, n)
	var wg sync.WaitGroup
	jobs := make(chan int, len(names))
	for i := range names {
		jobs <- i
	}
	close(jobs)
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				loadInto(filepath.Join(*scratch, names[i]+".npz"), sig[base[i]*bands:base[i+1]*bands], ex[base[i]:base[i+1]])
			}
		}()
	}
	wg.Wait()
	fmt.Printf("docs %d loaded %.1fs\n", n, time.Since(t0).Seconds())

	rep := firstOf(n, func(j int) uint64 { return ex[j] })
	exactDup := make([]byte, n)
	canonExact := make([]int64, n)
	nExact := 0
	sv := make([]int32, 0, n)
	for j := 0; j < n; j++ {
		canonExact[j] = int64(rep[j])
		if int(rep[j]) != j {
			exactDup[j] = 1
			nExact++
		} else {
			sv = append(sv, int32(j))
		}
	}
	fmt.Printf("exact duplicates %d %.1fs\n", nExact, time.Since(t0).Seconds())

	m := len(sv)
	dup := make([]bool, m)
	canon := make([]int32, m)
	for j := range canon {
		canon[j] = -1
	}
	for b := 0; b < bands; b++ {
		r := firstOf(m, func(j int) uint64 { return sig[int(sv[j])*bands+b] })
		parallel(m, func(lo, hi int) {
			for j := lo; j < hi; j++ {
				if int(r[j]) != j {
					dup[j] = true
					if canon[j] < 0 || r[j] < canon[j] {
						canon[j] = r[j]
					}
				}
			}
		})
		fmt.Printf("band %d done %.1fs\n", b, time.Since(t0).Seconds())
	}
	nearDup := make([]byte, n)
	canonNear := make([]int64, n)
	for j := range canonNear {
		canonNear[j] = -1
	}
	nNear := 0
	for j := 0; j < m; j++ {
		if dup[j] {
			nearDup[sv[j]] = 1
			canonNear[sv[j]] = int64(sv[canon[j]])
			nNear++
		}
	}
	must(os.MkdirAll(*out, 0o755))
	i8 := func(x []int64) []byte { return unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), len(x)*8) }
	writeNpy(filepath.Join(*out, "exact_dup.npy"), "|b1", n, exactDup)
	writeNpy(filepath.Join(*out, "canon_exact.npy"), "<i8", n, i8(canonExact))
	writeNpy(filepath.Join(*out, "near_dup.npy"), "|b1", n, nearDup)
	writeNpy(filepath.Join(*out, "canon_near.npy"), "<i8", n, i8(canonNear))
	fmt.Printf("near candidates %d done %.1fs\n", nNear, time.Since(t0).Seconds())
}

func main() {
	if len(os.Args) > 1 && os.Args[1] == "verify" {
		verifyMain(os.Args[2:])
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "band" {
		bandMain(os.Args[2:])
		return
	}
	fmt.Fprintln(os.Stderr, "usage: lshband band|verify [flags]")
	os.Exit(2)
}
