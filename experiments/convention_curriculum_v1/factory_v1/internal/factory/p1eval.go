package factory

// P1 evaluation sources are deliberately distinct from P2 training admission.
// Their manifest and original bytes are checked again whenever a plan is run.
import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"unicode/utf8"
)

const p1Root = "/Volumes/NVM/Tensor64-Private/working/corpus_admission_p1_v1"
const p1ReceiptSHA = "6889757488bd2401f390389a3efab136ff4e4a1859d4c3726b38476024a937e0"
const p1EvalSHA = "8345032b37013e90be9cdf8fb20f9ed50ba17e69365889393e74262fa0d125a3"

func p1Source(d p2Doc, text string) (Source, error) {
	if d.DocID == "" || d.SourceFamily == "" || p2Topic(d.TopicClass) == "" || d.Role != "eval" || d.Split != "EVAL" || d.Exclusion != nil || d.Rights.Status != "not_flagged_by_pinned_gate" || !utf8.ValidString(text) || len(text) < 8 || int64(len(text)) != d.Original.Length || shaText(text) != d.SHA {
		return Source{}, errors.New("invalid P1 EVAL source")
	}
	b := P2Binding{DocID: d.DocID, SourceFamily: d.SourceFamily, TopicClass: d.TopicClass, DocumentSHA256: d.SHA, DocumentOffset: d.Original.Offset, DocumentLength: d.Original.Length, ExcerptEnd: d.Original.Length}
	return Source{P1Eval: &b, SourceID: d.DocID, SourceGroup: "p1-" + shaText(d.SourceFamily)[:24], FactCluster: d.DocID, Topic: p2Topic(d.TopicClass), Kind: "reference", Title: "P1 EVAL " + d.DocID, Locator: "p1-eval:" + d.DocID, Role: "selection", ApprovedForTraining: false, Text: text, SourceSHA256: d.SHA, RightsClass: "P1_eval_gate_not_flagged_unclean", CreditState: "p1_eval_unreviewed"}, nil
}

func loadP1Eval(root, receiptSHA, manifestSHA string) (Catalog, error) {
	for path, want := range map[string]string{"receipt.json": receiptSHA, "EVAL.jsonl": manifestSHA} {
		got, err := hashFile(filepath.Join(root, path))
		if err != nil {
			return Catalog{}, err
		}
		if got != want {
			return Catalog{}, fmt.Errorf("P1 %s hash mismatch", path)
		}
	}
	f, err := os.Open(filepath.Join(root, "EVAL.jsonl"))
	if err != nil {
		return Catalog{}, err
	}
	defer f.Close()
	store, err := os.Open(filepath.Join(root, "EVAL.utf8.bin"))
	if err != nil {
		return Catalog{}, err
	}
	defer store.Close()
	c := Catalog{}
	seen := map[string]bool{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 4096), 8*1024*1024)
	for sc.Scan() {
		var d p2Doc
		if err = json.Unmarshal(sc.Bytes(), &d); err != nil {
			return Catalog{}, err
		}
		if d.Original.Offset < 0 || d.Original.Length <= 0 || d.Original.Length > 18000 {
			return Catalog{}, errors.New("invalid P1 byte span")
		}
		data := make([]byte, d.Original.Length)
		if _, err = store.ReadAt(data, d.Original.Offset); err != nil {
			return Catalog{}, err
		}
		s, e := p1Source(d, string(data))
		if e != nil {
			return Catalog{}, fmt.Errorf("%s: %w", d.DocID, e)
		}
		if seen[s.SourceID] {
			return Catalog{}, errors.New("duplicate P1 document")
		}
		seen[s.SourceID] = true
		c.Sources = append(c.Sources, s)
	}
	if err = sc.Err(); err != nil {
		return Catalog{}, err
	}
	if len(c.Sources) == 0 {
		return Catalog{}, errors.New("empty P1 EVAL manifest")
	}
	return c, nil
}

// Packet contains only identities; all source text is loaded from the pinned view.
type p1Packet struct {
	Schema   string `json:"schema"`
	Passages []struct {
		DocID  string `json:"doc_id"`
		Family string `json:"source_family"`
		Topic  string `json:"topic_class"`
	} `json:"passages"`
}

func WriteP1EvalPacket(path string) error {
	if err := RequirePrivateOutput(path); err != nil {
		return err
	}
	c, err := loadP1Eval(p1Root, p1ReceiptSHA, p1EvalSHA)
	if err != nil {
		return err
	}
	var p p1Packet
	p.Schema = "t64-p1-eval-qa-passages-v1"
	for _, s := range c.Sources {
		p.Passages = append(p.Passages, struct {
			DocID  string `json:"doc_id"`
			Family string `json:"source_family"`
			Topic  string `json:"topic_class"`
		}{s.SourceID, s.P1Eval.SourceFamily, s.P1Eval.TopicClass})
	}
	data, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(append(data, '\n'))
	return err
}
func LoadP1EvalCatalog(path string) (Catalog, error) {
	if err := RequirePrivateOutput(path); err != nil {
		return Catalog{}, err
	}
	var p p1Packet
	if err := readJSON(path, &p); err != nil {
		return Catalog{}, err
	}
	if p.Schema != "t64-p1-eval-qa-passages-v1" || len(p.Passages) == 0 {
		return Catalog{}, errors.New("invalid P1 EVAL packet")
	}
	all, err := loadP1Eval(p1Root, p1ReceiptSHA, p1EvalSHA)
	if err != nil {
		return Catalog{}, err
	}
	byID := map[string]Source{}
	for _, s := range all.Sources {
		byID[s.SourceID] = s
	}
	out := Catalog{}
	seen := map[string]bool{}
	for _, v := range p.Passages {
		s, ok := byID[v.DocID]
		if !ok || seen[v.DocID] || s.P1Eval.SourceFamily != v.Family || s.P1Eval.TopicClass != v.Topic {
			return Catalog{}, errors.New("P1 packet identity mismatch")
		}
		seen[v.DocID] = true
		out.Sources = append(out.Sources, s)
	}
	return out, nil
}
func verifyP1EvalSources(sources []Source, root, receipt, manifest string) error {
	all, err := loadP1Eval(root, receipt, manifest)
	if err != nil {
		return err
	}
	byID := map[string]Source{}
	for _, s := range all.Sources {
		byID[s.SourceID] = s
	}
	seen := map[string]bool{}
	if len(sources) == 0 {
		return errors.New("missing P1 sources")
	}
	for _, s := range sources {
		if seen[s.SourceID] || !reflect.DeepEqual(s, byID[s.SourceID]) {
			return fmt.Errorf("P1 EVAL source changed: %s", s.SourceID)
		}
		seen[s.SourceID] = true
	}
	return nil
}

// VerifyP1EvalPlan rechecks every saved source against the pinned original view.
func VerifyP1EvalPlan(p Plan) error {
	if err := ValidatePlan(p); err != nil {
		return err
	}
	if p.SourceStatus != "p1_eval_bound_unreviewed" {
		return errors.New("not a P1 EVAL plan")
	}
	sources := make([]Source, 0, len(p.Units))
	for _, u := range p.Units {
		sources = append(sources, u.Source)
	}
	return verifyP1EvalSources(sources, p1Root, p1ReceiptSHA, p1EvalSHA)
}
