package factory

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
)

const p2Root = "/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1"
const p2ReceiptSHA = "1095cbec50b0eb4a6fce1b5bba89e3be1d18c6de070c0d8c1c9b20a6f81d477d"
const p2TrainSHA = "11bd54e9c89a824eda1f74bd32262eb6a4b23478a4f5755d9026d4eec3710865"

type P2Binding struct {
	DocID          string `json:"doc_id"`
	SourceFamily   string `json:"source_family"`
	TopicClass     string `json:"topic_class"`
	DocumentSHA256 string `json:"document_sha256"`
	DocumentOffset int64  `json:"document_offset"`
	DocumentLength int64  `json:"document_length"`
	ExcerptStart   int64  `json:"excerpt_start"`
	ExcerptEnd     int64  `json:"excerpt_end"`
}
type p2Passage struct {
	P2Binding
	Role       string `json:"role"`
	Excerpt    string `json:"excerpt"`
	ExcerptSHA string `json:"excerpt_sha256"`
	Rights     struct {
		Status string `json:"status"`
	} `json:"rights"`
}
type p2Doc struct {
	DocID        string `json:"doc_id"`
	Role         string `json:"role"`
	Split        string `json:"split"`
	SourceFamily string `json:"source_family"`
	TopicClass   string `json:"topic_class"`
	SHA          string `json:"sha256"`
	Exclusion    any    `json:"exclusion"`
	Rights       struct {
		Status string `json:"status"`
	} `json:"rights"`
	Original struct {
		Offset int64 `json:"offset"`
		Length int64 `json:"length"`
	} `json:"original_utf8"`
}

func p2Topic(t string) string {
	switch t {
	case "retro_games_hardware":
		return t
	case "science_nature_stable_knowledge":
		return "science_nature_world"
	case "english_language_narratives":
		return "english_short_stories"
	case "grounded_conversation", "explicit_ultra_persona":
		return "grounded_conversation"
	}
	return ""
}
func p2Source(p p2Passage) (Source, error) {
	topic := p2Topic(p.TopicClass)
	if p.DocID == "" || p.SourceFamily == "" || topic == "" || p.Role != "train" || p.Rights.Status != "not_flagged_by_pinned_gate" || p.ExcerptStart != 0 || p.ExcerptEnd != int64(len([]byte(p.Excerpt))) || p.ExcerptEnd > p.DocumentLength || shaText(p.Excerpt) != p.ExcerptSHA || len(p.Excerpt) < 8 {
		return Source{}, errors.New("invalid P2 excerpt metadata")
	}
	// Forge identifiers cannot contain slash or arbitrary domain punctuation; retain
	// the original family verbatim in P2, and derive a stable safe grouping key.
	group := "p2-" + shaText(p.SourceFamily)[:24]
	b := p.P2Binding
	return Source{SourceID: p.DocID, SourceGroup: group, FactCluster: p.DocID, Topic: topic, Kind: "reference", Title: "P2 TRAIN " + p.DocID, Locator: "p2:" + p.DocID, Role: "train", ApprovedForTraining: true, Text: p.Excerpt, SourceSHA256: p.ExcerptSHA, RightsClass: "P2_gate_not_flagged_unclean", CreditState: "p2_train_unreviewed", P2: &b}, nil
}
func LoadP2Catalog(path string) (Catalog, error) {
	if err := RequirePrivateOutput(path); err != nil {
		return Catalog{}, err
	}
	var packet struct {
		Schema   string      `json:"schema"`
		Status   string      `json:"status"`
		Receipt  string      `json:"receipt_sha256"`
		Manifest string      `json:"train_manifest_sha256"`
		Passages []p2Passage `json:"passages"`
	}
	if err := readJSON(path, &packet); err != nil {
		return Catalog{}, err
	}
	if packet.Schema != "t64-p2-qa-passages-v1" || packet.Status != "UNREVIEWED_NOT_FOR_TRAINING" || packet.Receipt != p2ReceiptSHA || packet.Manifest != p2TrainSHA || len(packet.Passages) == 0 {
		return Catalog{}, errors.New("invalid P2 selection packet")
	}
	cat := Catalog{}
	seen := map[string]bool{}
	for _, p := range packet.Passages {
		s, err := p2Source(p)
		if err != nil {
			return Catalog{}, err
		}
		if seen[s.SourceID] {
			return Catalog{}, errors.New("duplicate P2 doc id")
		}
		seen[s.SourceID] = true
		cat.Sources = append(cat.Sources, s)
	}
	if err := verifyP2Sources(cat.Sources, p2Root, p2ReceiptSHA, p2TrainSHA); err != nil {
		return Catalog{}, err
	}
	return cat, nil
}
func hashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err = io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
func verifyP2Sources(sources []Source, root, receiptSHA, trainSHA string) error {
	if len(sources) == 0 {
		return errors.New("P2 TRAIN source binding missing")
	}
	got, err := hashFile(filepath.Join(root, "receipt.json"))
	if err != nil {
		return err
	}
	if got != receiptSHA {
		return errors.New("P2 receipt hash mismatch")
	}
	var receipt struct {
		Status  string `json:"status"`
		Verdict string `json:"admission_verdict"`
		Output  map[string]struct {
			SHA string `json:"sha256"`
		} `json:"output_files"`
	}
	if err := readJSON(filepath.Join(root, "receipt.json"), &receipt); err != nil {
		return err
	}
	if receipt.Status != "UNCLEAN" || receipt.Verdict != "PASS" || receipt.Output["TRAIN.jsonl"].SHA != trainSHA {
		return errors.New("P2 TRAIN receipt binding mismatch")
	}
	required := map[string]Source{}
	for _, s := range sources {
		if s.P2 == nil || s.SourceID != s.P2.DocID || required[s.SourceID].SourceID != "" {
			return errors.New("invalid or duplicate P2 source")
		}
		required[s.SourceID] = s
	}
	f, err := os.Open(filepath.Join(root, "TRAIN.jsonl"))
	if err != nil {
		return err
	}
	defer f.Close()
	store, err := os.Open(filepath.Join(root, "TRAIN.utf8.bin"))
	if err != nil {
		return err
	}
	defer store.Close()
	h := sha256.New()
	sc := bufio.NewScanner(io.TeeReader(f, h))
	sc.Buffer(make([]byte, 4096), 8*1024*1024)
	found := 0
	for sc.Scan() {
		var d p2Doc
		if err := json.Unmarshal(sc.Bytes(), &d); err != nil {
			return err
		}
		s, ok := required[d.DocID]
		if !ok {
			continue
		}
		b := s.P2
		candidate := p2Passage{P2Binding: *b, Role: "train", Excerpt: s.Text, ExcerptSHA: s.SourceSHA256}
		candidate.Rights.Status = d.Rights.Status
		expected, err := p2Source(candidate)
		if err != nil || !reflect.DeepEqual(s, expected) {
			return fmt.Errorf("P2 source fields changed for %s", d.DocID)
		}
		if d.Role != "train" || d.Split != "TRAIN" || d.Exclusion != nil || d.Rights.Status != "not_flagged_by_pinned_gate" || d.SourceFamily != b.SourceFamily || d.TopicClass != b.TopicClass || d.SHA != b.DocumentSHA256 || d.Original.Offset != b.DocumentOffset || d.Original.Length != b.DocumentLength || b.DocumentLength <= 0 || b.DocumentLength > 4000000 || b.ExcerptStart != 0 || b.ExcerptEnd != int64(len([]byte(s.Text))) || b.ExcerptEnd > b.DocumentLength || s.SourceSHA256 != shaText(s.Text) || s.Topic != p2Topic(b.TopicClass) {
			return fmt.Errorf("P2 source binding mismatch for %s", d.DocID)
		}
		doc := make([]byte, b.DocumentLength)
		if _, err := store.ReadAt(doc, b.DocumentOffset); err != nil {
			return err
		}
		sum := sha256.Sum256(doc)
		if hex.EncodeToString(sum[:]) != b.DocumentSHA256 || !strings.HasPrefix(string(doc), s.Text) {
			return fmt.Errorf("P2 source bytes mismatch for %s", d.DocID)
		}
		found++
		delete(required, d.DocID)
	}
	if err := sc.Err(); err != nil {
		return err
	}
	if hex.EncodeToString(h.Sum(nil)) != trainSHA {
		return errors.New("P2 TRAIN manifest hash mismatch")
	}
	if found != len(sources) {
		return errors.New("P2 TRAIN document membership missing")
	}
	return nil
}
