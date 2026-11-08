// qa-count counts unique assistant/EOS targets from receipt-bound manifests.
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"tensor64/curriculum-factory-v1/internal/factory"
)

type manifest struct {
	Sources []struct {
		Path string `json:"path"`
		SHA  string `json:"sha256"`
	} `json:"sources"`
}
type receipt struct {
	Status      string `json:"status"`
	ManifestSHA string `json:"manifest_sha256"`
}
type record struct {
	Accepted   bool  `json:"accepted_for_training"`
	Labels     []int `json:"labels"`
	Supervised int   `json:"supervised_tokens"`
}
type counter struct {
	seen                        map[string]bool
	Labels, Records, Duplicates int
}

func (c *counter) add(r record) error {
	if !r.Accepted {
		return errors.New("unaccepted record")
	}
	var targets []int
	for _, n := range r.Labels {
		if n != -100 {
			if n < 0 {
				return errors.New("invalid label")
			}
			targets = append(targets, n)
		}
	}
	if len(targets) == 0 || targets[len(targets)-1] != 1 || len(targets) != r.Supervised {
		return errors.New("invalid supervised EOS labels")
	}
	b, _ := json.Marshal(targets)
	h := sha256.Sum256(b)
	key := hex.EncodeToString(h[:])
	if c.seen[key] {
		c.Duplicates++
		return nil
	}
	c.seen[key] = true
	c.Records++
	c.Labels += len(targets)
	return nil
}
func hash(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }
func (c *counter) addDir(dir string) error {
	if err := factory.RequirePrivateOutput(dir); err != nil {
		return err
	}
	mbytes, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return err
	}
	mh := hash(mbytes)
	for _, name := range []string{"rights-receipt.json", "leakage-receipt.json"} {
		b, e := os.ReadFile(filepath.Join(dir, name))
		if e != nil {
			return e
		}
		var r receipt
		if json.Unmarshal(b, &r) != nil || r.Status != "PASS" || r.ManifestSHA != mh {
			return errors.New("receipt not bound to passing manifest")
		}
	}
	var m manifest
	if json.Unmarshal(mbytes, &m) != nil || len(m.Sources) == 0 {
		return errors.New("invalid manifest")
	}
	for _, s := range m.Sources {
		if filepath.Base(s.Path) != s.Path || s.Path == "." {
			return errors.New("invalid manifest source path")
		}
		b, e := os.ReadFile(filepath.Join(dir, s.Path))
		if e != nil {
			return e
		}
		if hash(b) != s.SHA {
			return errors.New("manifest source hash mismatch")
		}
		scan := bufio.NewScanner(strings.NewReader(string(b)))
		scan.Buffer(make([]byte, 4096), 16<<20)
		for scan.Scan() {
			var row record
			if json.Unmarshal(scan.Bytes(), &row) != nil {
				return errors.New("invalid source record")
			}
			if e = c.add(row); e != nil {
				return e
			}
		}
		if e = scan.Err(); e != nil {
			return e
		}
	}
	return nil
}
func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: qa-count QUALIFIED_DIR...")
		os.Exit(2)
	}
	c := counter{seen: map[string]bool{}}
	for _, dir := range os.Args[1:] {
		if e := c.addDir(dir); e != nil {
			fmt.Fprintln(os.Stderr, e)
			os.Exit(2)
		}
	}
	json.NewEncoder(os.Stdout).Encode(map[string]int{"unique_assistant_eos_labels": c.Labels, "unique_targets": c.Records, "duplicate_targets": c.Duplicates})
}
