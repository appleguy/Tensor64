package main

// verify: exact shingle-Jaccard of every near-duplicate candidate pair. Rows are read with parallel pread and
// the raw JSON "text" token is forwarded (no re-escaping) to the Rust `verify-batch` workers, so the Unicode word
// semantics stay those of the Rust/Python reference. Output: jaccard.npy (<f8), one value per candidate in position order.

import (
	"archive/zip"
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
	"unsafe"
)

const batchPairs = 512

type batch struct {
	idx     int
	n       int
	payload []byte
}

func loadNpyU8(path, entry string) []uint64 {
	zr, err := zip.OpenReader(path)
	must(err)
	defer zr.Close()
	rc := openEntry(zr, entry)
	defer rc.Close()
	br := bufio.NewReaderSize(rc, 1<<20)
	rows, _, err := readNpy(br)
	must(err)
	a := make([]uint64, rows)
	_, err = io.ReadFull(br, unsafe.Slice((*byte)(unsafe.Pointer(&a[0])), rows*8))
	must(err)
	return a
}

func loadNpyI8(path string) []int64 {
	f, err := os.ReadFile(path)
	must(err)
	// header: 10 bytes magic+len, then padded dict; data starts at 10+hl
	hl := int(f[8]) | int(f[9])<<8
	d := f[10+hl:]
	return unsafe.Slice((*int64)(unsafe.Pointer(&d[0])), len(d)/8)
}

func loadNpyBool(path string) []byte {
	f, err := os.ReadFile(path)
	must(err)
	hl := int(f[8]) | int(f[9])<<8
	return f[10+hl:]
}

type rowReader struct {
	files []*os.File
	offs  [][]uint64
	base  []int
}

func (r *rowReader) rawText(pos int) []byte {
	fi := sort.Search(len(r.base), func(i int) bool { return r.base[i] > pos }) - 1
	off := int64(r.offs[fi][pos-r.base[fi]])
	buf := make([]byte, 64<<10)
	n := 0
	for {
		m, err := r.files[fi].ReadAt(buf[n:], off+int64(n))
		n += m
		if i := bytes.IndexByte(buf[:n], '\n'); i >= 0 {
			n = i
			break
		}
		if err != nil { // EOF without newline
			break
		}
		nb := make([]byte, len(buf)*2)
		copy(nb, buf[:n])
		buf = nb
	}
	var row struct {
		Text json.RawMessage `json:"text"`
	}
	must(json.Unmarshal(buf[:n], &row))
	return row.Text
}

func verifyMain(args []string) {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	scratch := fs.String("scratch", "", "scratch dir with <file>.npz")
	list := fs.String("list", "", "file list")
	src := fs.String("src", "", "dir with the jsonl files")
	lsh := fs.String("lsh", "", "dir with near_dup.npy and canon_near.npy")
	bin := fs.String("binary", "", "Rust pipeline binary (verify-batch)")
	procs := fs.Int("rust-procs", 3, "Rust verify-batch processes")
	thr := fs.Int("rust-threads", 8, "threads per Rust process")
	out := fs.String("out", "", "jaccard.npy")
	fs.Parse(args)
	t0 := time.Now()
	lb, err := os.ReadFile(*list)
	must(err)
	names := strings.Fields(string(lb))
	rr := &rowReader{files: make([]*os.File, len(names)), offs: make([][]uint64, len(names)), base: make([]int, len(names)+1)}
	var wg sync.WaitGroup
	parallel(len(names), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			rr.offs[i] = loadNpyU8(filepath.Join(*scratch, names[i]+".npz"), "off.npy")
			f, err := os.Open(filepath.Join(*src, names[i]))
			must(err)
			rr.files[i] = f
		}
	})
	for i := range names {
		rr.base[i+1] = rr.base[i] + len(rr.offs[i])
	}
	nearDup := loadNpyBool(filepath.Join(*lsh, "near_dup.npy"))
	canon := loadNpyI8(filepath.Join(*lsh, "canon_near.npy"))
	var cand []int32
	for p, v := range nearDup {
		if v != 0 {
			cand = append(cand, int32(p))
		}
	}
	nc := len(cand)
	fmt.Printf("candidates %d, offsets loaded %.1fs\n", nc, time.Since(t0).Seconds())
	jac := make([]float64, nc)
	nb := (nc + batchPairs - 1) / batchPairs
	reqs := make(chan batch, 2**procs)
	// Rust workers
	for r := 0; r < *procs; r++ {
		cmd := exec.Command(*bin, "verify-batch", fmt.Sprint(*thr))
		cmd.Stderr = os.Stderr
		in, _ := cmd.StdinPipe()
		o, _ := cmd.StdoutPipe()
		must(cmd.Start())
		wg.Add(1)
		go func() {
			defer wg.Done()
			br := bufio.NewReaderSize(o, 1<<20)
			for b := range reqs {
				_, err := in.Write(b.payload)
				must(err)
				line, err := br.ReadBytes('\n')
				must(err)
				var resp struct {
					Counts [][2]uint64 `json:"counts"`
				}
				must(json.Unmarshal(line, &resp))
				if len(resp.Counts) != b.n {
					must(fmt.Errorf("batch %d: %d counts for %d pairs", b.idx, len(resp.Counts), b.n))
				}
				for k, c := range resp.Counts {
					d := c[1]
					if d < 1 {
						d = 1
					}
					jac[b.idx*batchPairs+k] = float64(c[0]) / float64(d)
				}
			}
			in.Close()
			must(cmd.Wait())
		}()
	}
	// producers
	var pwg sync.WaitGroup
	next := make(chan int, nb)
	for i := 0; i < nb; i++ {
		next <- i
	}
	close(next)
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		pwg.Add(1)
		go func() {
			defer pwg.Done()
			for bi := range next {
				lo, hi := bi*batchPairs, min((bi+1)*batchPairs, nc)
				var p bytes.Buffer
				p.WriteString(`{"pairs":[`)
				for k := lo; k < hi; k++ {
					if k > lo {
						p.WriteByte(',')
					}
					p.WriteByte('[')
					p.Write(rr.rawText(int(cand[k])))
					p.WriteByte(',')
					p.Write(rr.rawText(int(canon[cand[k]])))
					p.WriteByte(']')
				}
				p.WriteString("]}\n")
				reqs <- batch{bi, hi - lo, p.Bytes()}
				if bi%2000 == 0 {
					fmt.Printf("batch %d/%d %.1fs\n", bi, nb, time.Since(t0).Seconds())
				}
			}
		}()
	}
	pwg.Wait()
	close(reqs)
	wg.Wait()
	writeNpy(*out, "<f8", nc, unsafe.Slice((*byte)(unsafe.Pointer(&jac[0])), nc*8))
	fmt.Printf("verified %d pairs in %.1fs\n", nc, time.Since(t0).Seconds())
}
