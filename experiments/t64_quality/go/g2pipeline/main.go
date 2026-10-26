// g2pipeline implements the G2 pass-A kernel and its NumPy-compatible NPZ output.
package main

import (
	"archive/zip"
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math/bits"
	"os"
	"path/filepath"
	"strings"
	"unicode"
)

const prime1 uint64 = 11400714785074694791
const prime2 uint64 = 14029467366897019727
const prime3 uint64 = 1609587929392839161
const prime4 uint64 = 9650029242287828579
const prime5 uint64 = 2870177450012600261
const modulus uint64 = (1 << 31) - 1
const bands = 14

func round(acc, input uint64) uint64 {
	acc += input * prime2
	acc = bits.RotateLeft64(acc, 31)
	return acc * prime1
}
func xxh64(p []byte) uint64 {
	n := len(p)
	i := 0
	var h uint64
	if n >= 32 {
		v1, v2, v3, v4 := prime1, prime2, uint64(0), ^prime1+1
		v1 += prime2
		for i <= n-32 {
			v1 = round(v1, binary.LittleEndian.Uint64(p[i:]))
			v2 = round(v2, binary.LittleEndian.Uint64(p[i+8:]))
			v3 = round(v3, binary.LittleEndian.Uint64(p[i+16:]))
			v4 = round(v4, binary.LittleEndian.Uint64(p[i+24:]))
			i += 32
		}
		h = bits.RotateLeft64(v1, 1) + bits.RotateLeft64(v2, 7) + bits.RotateLeft64(v3, 12) + bits.RotateLeft64(v4, 18)
		for _, v := range []uint64{v1, v2, v3, v4} {
			h ^= round(0, v)
			h = h*prime1 + prime4
		}
	} else {
		h = prime5
	}
	h += uint64(n)
	for i+8 <= n {
		k := round(0, binary.LittleEndian.Uint64(p[i:]))
		h ^= k
		h = bits.RotateLeft64(h, 27)*prime1 + prime4
		i += 8
	}
	if i+4 <= n {
		h ^= uint64(binary.LittleEndian.Uint32(p[i:])) * prime1
		h = bits.RotateLeft64(h, 23)*prime2 + prime3
		i += 4
	}
	for i < n {
		h ^= uint64(p[i]) * prime5
		h = bits.RotateLeft64(h, 11) * prime1
		i++
	}
	h ^= h >> 33
	h *= prime2
	h ^= h >> 29
	h *= prime3
	h ^= h >> 32
	return h
}

func words(s string) []string {
	s = pythonLower(s)
	out := make([]string, 0, 256)
	start := -1
	for i, r := range s {
		if unicode.IsLetter(r) || unicode.IsNumber(r) || r == '_' {
			if start < 0 {
				start = i
			}
		} else if start >= 0 {
			out = append(out, s[start:i])
			start = -1
		}
	}
	if start >= 0 {
		out = append(out, s[start:])
	}
	return out
}
func signature(text string, a, b []uint64) [bands]uint64 {
	w := words(text)
	if len(w) < 5 {
		if len(w) == 0 {
			w = []string{"\x00empty", "\x00empty", "\x00empty", "\x00empty", "\x00empty"}
		} else {
			for len(w) < 5 {
				w = append(w, "\x00pad")
			}
		}
	}
	mins := make([]uint64, len(a))
	for i := range mins {
		mins[i] = ^uint64(0)
	}
	for i := 0; i+5 <= len(w); i++ {
		sh := strings.Join(w[i:i+5], " ")
		hv := xxh64([]byte(sh)) & 0x7fffffff
		hv %= modulus
		for j := range a {
			v := (hv*a[j] + b[j]) % modulus
			if v < mins[j] {
				mins[j] = v
			}
		}
	}
	var sig [bands]uint64
	raw := make([]byte, 8*8)
	for band := 0; band < bands; band++ {
		for j := 0; j < 8; j++ {
			binary.LittleEndian.PutUint64(raw[j*8:], mins[band*8+j])
		}
		sig[band] = xxh64(raw)
	}
	return sig
}
func pySpace(r rune) bool { return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f) }
func normHash(s string) uint64 {
	s = pythonLower(s)
	var b strings.Builder
	space := false
	for _, r := range s {
		if pySpace(r) {
			if !space {
				b.WriteByte(' ')
			}
			space = true
		} else {
			b.WriteRune(r)
			space = false
		}
	}
	return xxh64([]byte(strings.TrimFunc(b.String(), pySpace)))
}

// Go uses simple lowercase mappings; Python/Rust full lowercase expands U+0130.
func pythonLower(s string) string { return strings.ToLower(strings.ReplaceAll(s, "İ", "i\u0307")) }
func npyHeader(shape string) []byte {
	h := []byte(fmt.Sprintf("{'descr': '<u8', 'fortran_order': False, 'shape': %s, }", shape))
	pad := 16 - ((10 + len(h) + 1) % 16)
	if pad == 16 {
		pad = 0
	}
	h = append(h, bytes.Repeat([]byte{' '}, pad)...)
	h = append(h, '\n')
	o := append([]byte("\x93NUMPY\x01\x00"), byte(len(h)), byte(len(h)>>8))
	return append(o, h...)
}
func run() error {
	fs := flag.NewFlagSet("pass-a", flag.ContinueOnError)
	coeff := fs.String("coefficients", "", "JSON file containing A/B arrays")
	src := fs.String("src", "", "input JSONL")
	out := fs.String("out", "", "output NPZ path")
	limit := fs.Int("limit-rows", 0, "maximum rows (0 means all)")
	if err := fs.Parse(os.Args[2:]); err != nil {
		return err
	}
	if *coeff == "" || *src == "" || *out == "" {
		return fmt.Errorf("pass-a requires -coefficients, -src and -out")
	}
	var c struct{ A, B []uint64 }
	cb, err := os.ReadFile(*coeff)
	if err != nil {
		return err
	}
	if err = json.Unmarshal(cb, &c); err != nil {
		return err
	}
	if len(c.A) != 112 || len(c.B) != 112 {
		return fmt.Errorf("expected 112 A/B coefficients")
	}
	f, err := os.Open(*src)
	if err != nil {
		return err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 1<<20)
	sigs := make([]uint64, 0)
	ex := make([]uint64, 0)
	offs := make([]uint64, 0)
	var offset uint64
	for *limit == 0 || len(ex) < *limit {
		line, e := br.ReadBytes('\n')
		if len(line) == 0 {
			if e == io.EOF {
				break
			}
			if e != nil {
				return e
			}
		}
		offs = append(offs, offset)
		offset += uint64(len(line))
		var row struct {
			Text string `json:"text"`
		}
		if err = json.Unmarshal(line, &row); err != nil {
			return fmt.Errorf("row %d: %w", len(ex), err)
		}
		s := signature(row.Text, c.A, c.B)
		for _, v := range s {
			sigs = append(sigs, v)
		}
		ex = append(ex, normHash(row.Text))
		if e == io.EOF {
			break
		}
		if e != nil {
			return e
		}
	}
	if err = os.MkdirAll(filepath.Dir(*out), 0755); err != nil {
		return err
	}
	z, err := os.Create(*out)
	if err != nil {
		return err
	}
	zw := zip.NewWriter(z)
	write := func(name, shape string, vals []uint64) error {
		w, e := zw.Create(name)
		if e != nil {
			return e
		}
		if _, e = w.Write(npyHeader(shape)); e != nil {
			return e
		}
		bw := bufio.NewWriterSize(w, 1<<20)
		var buf [8]byte
		for _, v := range vals {
			binary.LittleEndian.PutUint64(buf[:], v)
			if _, e = bw.Write(buf[:]); e != nil {
				return e
			}
		}
		return bw.Flush()
	}
	err = write("sig.npy", fmt.Sprintf("(%d, 14)", len(ex)), sigs)
	if err == nil {
		err = write("ex.npy", fmt.Sprintf("(%d,)", len(ex)), ex)
	}
	if err == nil {
		err = write("off.npy", fmt.Sprintf("(%d,)", len(ex)), offs)
	}
	ce := zw.Close()
	fe := z.Close()
	if err != nil {
		return err
	}
	if ce != nil {
		return ce
	}
	if fe != nil {
		return fe
	}
	fmt.Printf("G2_PASS_A rows=%d bytes=%d\n", len(ex), offset)
	return nil
}
func main() {
	if len(os.Args) < 2 || os.Args[1] != "pass-a" {
		fmt.Fprintln(os.Stderr, "usage: g2pipeline pass-a -coefficients FILE -src FILE -out FILE [-limit-rows N]")
		os.Exit(2)
	}
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
