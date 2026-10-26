// nemofeed: stream feeder and control-set builder for the Nemotron public-text overlap check
// (docs/research_notes/2026-10-25_nemotron_public_text_overlap_protocol_v1.md).
//
//	nemofeed feed -list FILE -k K -copies C -dir FIFODIR -ledger FILE
//	  Creates C*K named pipes FIFODIR/c<copy>_<pipe>.jsonl, then runs K writers. Each writer takes the next object from
//	  the list (curl URL -> zstd -dc), writes the decoded rows to its pipe in every copy, and appends one ledger line per
//	  object with the line number where the object starts in that pipe, so a reader's "pipe:line" maps back to an
//	  object and row. A reader (contain) per copy opens the K pipes of that copy. Objects are URLs (https://...) or
//	  local paths (read through curl file://). A decoded object that does not end in a newline gets one, so rows of two
//	  objects never join; the ledger records it.
//
//	nemofeed mkctrl -out DIR -high F -medium F -low F
//	  Builds the pilot control files from rows of three local .jsonl.zstd objects (see protocol section 5a).
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"
)

type countReader struct {
	r io.Reader
	n int64
}

func (c *countReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}

type ledgerEntry struct {
	Object     string  `json:"object"`
	Pipe       int     `json:"pipe"`
	StartLine  int64   `json:"start_line"`
	Lines      int64   `json:"lines"`
	CompBytes  int64   `json:"compressed_bytes"`
	DecBytes   int64   `json:"decoded_bytes"`
	AddedNL    bool    `json:"added_newline"`
	Start      string  `json:"start"`
	Seconds    float64 `json:"seconds"`
	Error      string  `json:"error,omitempty"`
	CompMBps   float64 `json:"compressed_mb_per_s"`
	DecodedMBs float64 `json:"decoded_mb_per_s"`
}

// curlExtra holds extra curl arguments from -curl-args (for example a byte range).
var curlExtra []string

func objectURL(o string) string {
	if strings.Contains(o, "://") {
		return o
	}
	abs, err := filepath.Abs(o)
	if err != nil {
		abs = o
	}
	return "file://" + abs
}

// streamObject decodes one object into w (all copies), returning its counters.
func streamObject(obj string, w io.Writer) (lines, comp, dec int64, addedNL bool, err error) {
	curl := exec.Command("curl", append(append([]string{"-sS", "-f", "--connect-timeout", "30"}, curlExtra...), objectURL(obj))...)
	var curlErr, zErr bytes.Buffer
	curl.Stderr = &curlErr
	co, err := curl.StdoutPipe()
	if err != nil {
		return
	}
	cr := &countReader{r: co}
	zs := exec.Command("zstd", "-dc", "-q")
	zs.Stdin = cr
	zs.Stderr = &zErr
	zo, err := zs.StdoutPipe()
	if err != nil {
		return
	}
	if err = curl.Start(); err != nil {
		return
	}
	if err = zs.Start(); err != nil {
		curl.Process.Kill()
		curl.Wait()
		return
	}
	buf := make([]byte, 1<<20)
	var last byte
	var werr error
	for {
		n, rerr := zo.Read(buf)
		if n > 0 {
			lines += int64(bytes.Count(buf[:n], []byte{'\n'}))
			dec += int64(n)
			last = buf[n-1]
			if _, werr = w.Write(buf[:n]); werr != nil {
				break
			}
		}
		if rerr != nil {
			break
		}
	}
	if werr != nil {
		curl.Process.Kill()
		zs.Process.Kill()
	}
	zerr := zs.Wait()
	cerr := curl.Wait()
	comp = cr.n
	switch {
	case werr != nil:
		err = fmt.Errorf("write: %w", werr)
	case cerr != nil: // a failed download makes zstd report a premature end, so curl is the root cause
		err = fmt.Errorf("curl: %v: %s", cerr, strings.TrimSpace(curlErr.String()))
	case zerr != nil:
		err = fmt.Errorf("zstd: %v: %s", zerr, strings.TrimSpace(zErr.String()))
	}
	if err == nil && dec > 0 && last != '\n' {
		if _, werr = w.Write([]byte{'\n'}); werr != nil {
			err = fmt.Errorf("write: %w", werr)
		}
		lines++
		addedNL = true
	}
	return
}

func feed(args []string) {
	fs := flag.NewFlagSet("feed", flag.ExitOnError)
	list := fs.String("list", "", "file with one object (URL or path) per line")
	k := fs.Int("k", 3, "pipes per copy (one writer each)")
	copies := fs.Int("copies", 1, "identical copies of the stream (one reader process each)")
	dir := fs.String("dir", "", "directory for the named pipes")
	ledger := fs.String("ledger", "", "ledger JSONL path (appended)")
	extra := fs.String("curl-args", "", "extra curl arguments, space separated (for example \"-r 0-67108863\")")
	fs.Parse(args)
	curlExtra = strings.Fields(*extra)
	raw, err := os.ReadFile(*list)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	var objs []string
	for _, l := range strings.Split(string(raw), "\n") {
		l = strings.TrimSpace(l)
		if l != "" && !strings.HasPrefix(l, "#") {
			objs = append(objs, l)
		}
	}
	if err := os.MkdirAll(*dir, 0o755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	paths := make([][]string, *copies)
	for c := range paths {
		for i := 0; i < *k; i++ {
			p := filepath.Join(*dir, fmt.Sprintf("c%d_%02d.jsonl", c, i))
			os.Remove(p)
			if err := syscall.Mkfifo(p, 0o600); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(2)
			}
			paths[c] = append(paths[c], p)
		}
	}
	lf, err := os.OpenFile(*ledger, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	defer lf.Close()
	var lmu sync.Mutex
	ch := make(chan string, len(objs))
	for _, o := range objs {
		ch <- o
	}
	close(ch)
	fmt.Fprintf(os.Stderr, "fifos ready: %d copies x %d pipes, %d objects\n", *copies, *k, len(objs))
	failed := false
	var fmu sync.Mutex
	var wg sync.WaitGroup
	for i := 0; i < *k; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			var files []io.Writer
			var closers []*os.File
			for c := 0; c < *copies; c++ {
				f, err := os.OpenFile(paths[c][i], os.O_WRONLY, 0) // blocks until the reader opens it
				if err != nil {
					fmt.Fprintln(os.Stderr, "open", paths[c][i], err)
					return
				}
				files = append(files, f)
				closers = append(closers, f)
			}
			defer func() {
				for _, f := range closers {
					f.Close()
				}
			}()
			w := io.MultiWriter(files...)
			next := int64(1)
			for obj := range ch {
				t0 := time.Now()
				lines, comp, dec, addedNL, err := streamObject(obj, w)
				el := time.Since(t0).Seconds()
				e := ledgerEntry{Object: obj, Pipe: i, StartLine: next, Lines: lines, CompBytes: comp, DecBytes: dec,
					AddedNL: addedNL, Start: t0.Format(time.RFC3339), Seconds: el}
				if el > 0 {
					e.CompMBps = float64(comp) / 1e6 / el
					e.DecodedMBs = float64(dec) / 1e6 / el
				}
				if err != nil {
					e.Error = err.Error()
					fmu.Lock()
					failed = true
					fmu.Unlock()
				}
				next += lines
				b, _ := json.Marshal(e)
				lmu.Lock()
				lf.Write(append(b, '\n'))
				lmu.Unlock()
				if err != nil {
					return
				}
			}
		}(i)
	}
	wg.Wait()
	if failed {
		fmt.Fprintln(os.Stderr, "feed: at least one object failed (see ledger)")
		os.Exit(1)
	}
}

type ctrlRow struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

type srcRow struct {
	Object string
	Line   int
	Text   string
}

// pickRows streams the object and returns the first n rows with at least minWords whitespace words.
func pickRows(path string, n, minWords int) ([]srcRow, error) {
	zs := exec.Command("zstd", "-dc", "-q", path)
	out, err := zs.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := zs.Start(); err != nil {
		return nil, err
	}
	var rows []srcRow
	buf := make([]byte, 0, 1<<20)
	tmp := make([]byte, 1<<20)
	ln := 0
	for len(rows) < n {
		m, rerr := out.Read(tmp)
		buf = append(buf, tmp[:m]...)
		for len(rows) < n {
			i := bytes.IndexByte(buf, '\n')
			if i < 0 {
				break
			}
			line := buf[:i]
			buf = buf[i+1:]
			ln++
			var r struct {
				Text string `json:"text"`
			}
			if json.Unmarshal(line, &r) == nil && len(strings.Fields(r.Text)) >= minWords {
				rows = append(rows, srcRow{filepath.Base(path), ln, r.Text})
			}
		}
		if rerr != nil {
			break
		}
	}
	zs.Process.Kill()
	zs.Wait()
	if len(rows) < n {
		return nil, fmt.Errorf("%s: only %d rows with >= %d words", path, len(rows), minWords)
	}
	return rows, nil
}

func writeJSONL(path string, rows []ctrlRow) error {
	var b bytes.Buffer
	for _, r := range rows {
		j, _ := json.Marshal(r)
		b.Write(j)
		b.WriteByte('\n')
	}
	return os.WriteFile(path, b.Bytes(), 0o644)
}

func shuffled(w []string, rng *rand.Rand) []string {
	s := append([]string(nil), w...)
	rng.Shuffle(len(s), func(i, j int) { s[i], s[j] = s[j], s[i] })
	return s
}

func mkctrl(args []string) {
	fs := flag.NewFlagSet("mkctrl", flag.ExitOnError)
	out := fs.String("out", "", "output directory")
	high := fs.String("high", "", "high object (.jsonl.zstd)")
	medium := fs.String("medium", "", "medium object")
	low := fs.String("low", "", "low object")
	minWords := fs.Int("min-words", 300, "shortest control row, in whitespace words")
	seed := fs.Uint64("seed", 20261025, "shuffle seed")
	fs.Parse(args)
	var src []srcRow
	for _, t := range []struct {
		p string
		n int
	}{{*high, 7}, {*medium, 7}, {*low, 6}} {
		r, err := pickRows(t.p, t.n, *minWords)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		src = append(src, r...)
	}
	rng := rand.New(rand.NewPCG(*seed, *seed^0x9E3779B97F4A7C15))
	var c1, c2a, c2b, c3 []ctrlRow
	var tsv strings.Builder
	for i, r := range src {
		id := fmt.Sprintf("%02d_%s_L%d", i, strings.TrimSuffix(r.Object, ".jsonl.zstd"), r.Line)
		w := strings.Fields(r.Text)
		h := sha256.Sum256([]byte(r.Text))
		fmt.Fprintf(&tsv, "%s\t%s\t%d\t%d\t%s\n", id, r.Object, r.Line, len(w), hex.EncodeToString(h[:]))
		c1 = append(c1, ctrlRow{"c1_" + id, r.Text})
		if i < 5 {
			half := len(w) / 2
			c2a = append(c2a, ctrlRow{"c2a_" + id, strings.Join(w[:half], " ")})
			c2b = append(c2b, ctrlRow{"c2b_" + id, strings.Join(append(append([]string(nil), w[:half]...), shuffled(w[half:], rng)...), " ")})
		}
		c3 = append(c3, ctrlRow{"c3_" + id, strings.Join(shuffled(w, rng), " ")})
	}
	os.MkdirAll(*out, 0o755)
	for name, rows := range map[string][]ctrlRow{"ctrl_c1": c1, "ctrl_c2a": c2a, "ctrl_c2b": c2b, "ctrl_c3": c3} {
		if err := writeJSONL(filepath.Join(*out, name+".jsonl"), rows); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	os.WriteFile(filepath.Join(*out, "ctrl_rows.tsv"), []byte(tsv.String()), 0o644)
	fmt.Printf("controls: c1 %d, c2a %d, c2b %d, c3 %d\n", len(c1), len(c2a), len(c2b), len(c3))
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: nemofeed feed|mkctrl ...")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "feed":
		feed(os.Args[2:])
	case "mkctrl":
		mkctrl(os.Args[2:])
	default:
		fmt.Fprintln(os.Stderr, "unknown subcommand", os.Args[1])
		os.Exit(2)
	}
}
