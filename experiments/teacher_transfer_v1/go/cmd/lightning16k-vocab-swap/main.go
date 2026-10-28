// Command lightning16k-vocab-swap builds a small BF16 safetensors shard holding
// the Lightning teacher's exact embedding and untied output-head rows for the
// selected 16K tokenizer. Two unmatched special rows are initialized from the
// per-table mean of exact rows, accumulated in student-ID order as FP32 and
// rounded to BF16 nearest-even. No model is instantiated and no corpus is read.
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/appleguy/zkit/go/atomicfile"
)

const (
	expectedStudentSHA    = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
	expectedTeacherTokSHA = "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7"
	expectedConfigSHA     = "a3827a0f5e311547b40943dc081e3ff2f8a277466e8c1a3df2291e8db8a7617c"
	expectedIndexSHA      = "cd805a79b37e310f150b456851d7eaf94a340fa6f4316fc28b332ef8a23d1277"
	privateRoot           = "/Volumes/NVM/Tensor64-Private"
)

type addedToken struct {
	ID      int    `json:"id"`
	Content string `json:"content"`
	Special bool   `json:"special"`
}

type tokenizerJSON struct {
	Model struct {
		Vocab map[string]int `json:"vocab"`
	} `json:"model"`
	AddedTokens []addedToken `json:"added_tokens"`
}

type tensorDesc struct {
	DType       string  `json:"dtype"`
	Shape       []int64 `json:"shape"`
	DataOffsets []int64 `json:"data_offsets"`
}

type safetensorsReader struct {
	file      *os.File
	path      string
	desc      tensorDesc
	dataStart int64
	rowBytes  int64
}

func openTensor(path, key string, expectedRows, expectedCols int) (*safetensorsReader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	fail := func(e error) (*safetensorsReader, error) { _ = f.Close(); return nil, e }
	var prefix [8]byte
	if _, err = io.ReadFull(f, prefix[:]); err != nil {
		return fail(err)
	}
	headerLen := binary.LittleEndian.Uint64(prefix[:])
	if headerLen == 0 || headerLen > 100<<20 {
		return fail(fmt.Errorf("invalid safetensors header length %d in %s", headerLen, path))
	}
	header := make([]byte, int(headerLen))
	if _, err = io.ReadFull(f, header); err != nil {
		return fail(err)
	}
	var entries map[string]json.RawMessage
	if err = json.Unmarshal(header, &entries); err != nil {
		return fail(fmt.Errorf("parse safetensors header %s: %w", path, err))
	}
	raw, ok := entries[key]
	if !ok {
		return fail(fmt.Errorf("tensor %q absent from %s", key, path))
	}
	var d tensorDesc
	if err = json.Unmarshal(raw, &d); err != nil {
		return fail(err)
	}
	if d.DType != "BF16" || len(d.Shape) != 2 || d.Shape[0] != int64(expectedRows) || d.Shape[1] != int64(expectedCols) {
		return fail(fmt.Errorf("%s/%s shape or dtype mismatch: dtype=%s shape=%v", path, key, d.DType, d.Shape))
	}
	if len(d.DataOffsets) != 2 || d.DataOffsets[0] < 0 || d.DataOffsets[1] < d.DataOffsets[0] {
		return fail(fmt.Errorf("invalid data offsets for %s/%s: %v", path, key, d.DataOffsets))
	}
	rowBytes := int64(expectedCols * 2)
	need := int64(expectedRows) * rowBytes
	if d.DataOffsets[1]-d.DataOffsets[0] != need {
		return fail(fmt.Errorf("data byte count mismatch for %s/%s", path, key))
	}
	st, err := f.Stat()
	if err != nil {
		return fail(err)
	}
	dataStart := int64(8) + int64(headerLen)
	if dataStart+d.DataOffsets[1] > st.Size() {
		return fail(fmt.Errorf("tensor data exceeds file size for %s/%s", path, key))
	}
	return &safetensorsReader{file: f, path: path, desc: d, dataStart: dataStart, rowBytes: rowBytes}, nil
}

func (r *safetensorsReader) Close() error { return r.file.Close() }

func (r *safetensorsReader) ReadRow(id int, out []byte) error {
	if id < 0 || int64(id) >= r.desc.Shape[0] || int64(len(out)) != r.rowBytes {
		return fmt.Errorf("row read out of range: %d", id)
	}
	off := r.dataStart + r.desc.DataOffsets[0] + int64(id)*r.rowBytes
	n, err := r.file.ReadAt(out, off)
	if err != nil && err != io.EOF {
		return err
	}
	if int64(n) != r.rowBytes {
		return io.ErrUnexpectedEOF
	}
	return nil
}

func loadTokenizer(path string) (tokenizerJSON, string, error) {
	var t tokenizerJSON
	b, err := os.ReadFile(path)
	if err != nil {
		return t, "", err
	}
	if err = json.Unmarshal(b, &t); err != nil {
		return t, "", err
	}
	if len(t.Model.Vocab) == 0 {
		return t, "", fmt.Errorf("empty BPE vocab in %s", path)
	}
	h := sha256.Sum256(b)
	return t, hex.EncodeToString(h[:]), nil
}

func studentIDs(t tokenizerJSON, n int) ([]string, map[int]bool, error) {
	ids := make([]string, n)
	set := make([]bool, n)
	for token, id := range t.Model.Vocab {
		if id < 0 || id >= n {
			return nil, nil, fmt.Errorf("student vocab id out of range: %d", id)
		}
		if set[id] && ids[id] != token {
			return nil, nil, fmt.Errorf("student model vocab has two strings at id %d", id)
		}
		ids[id], set[id] = token, true
	}
	specials := map[int]bool{}
	for _, a := range t.AddedTokens {
		if a.ID < 0 || a.ID >= n {
			return nil, nil, fmt.Errorf("student added-token id out of range: %d", a.ID)
		}
		// Added tokens are the canonical token string for their numeric IDs.
		ids[a.ID], set[a.ID] = a.Content, true
		if a.Special {
			specials[a.ID] = true
		}
	}
	for id, ok := range set {
		if !ok {
			return nil, nil, fmt.Errorf("student tokenizer has no string for ID %d", id)
		}
	}
	return ids, specials, nil
}

func teacherVocab(t tokenizerJSON, n int) (map[string]int, error) {
	v := make(map[string]int, len(t.Model.Vocab)+len(t.AddedTokens))
	for token, id := range t.Model.Vocab {
		if id < 0 || id >= n {
			return nil, fmt.Errorf("teacher vocab id out of range: %d", id)
		}
		v[token] = id
	}
	for _, a := range t.AddedTokens {
		if a.ID < 0 || a.ID >= n {
			return nil, fmt.Errorf("teacher added-token id out of range: %d", a.ID)
		}
		v[a.Content] = a.ID
	}
	return v, nil
}

func mappingHash(mapping []int) string {
	h := sha256.New()
	var b [4]byte
	for _, id := range mapping {
		binary.LittleEndian.PutUint32(b[:], uint32(int32(id)))
		_, _ = h.Write(b[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

func rowHash(row []byte) string { h := sha256.Sum256(row); return hex.EncodeToString(h[:]) }

func bf16ToFloat32(x uint16) float32 { return math.Float32frombits(uint32(x) << 16) }

func float32ToBF16RNE(x float32) uint16 {
	b := math.Float32bits(x)
	// Round to nearest, ties to even, matching the standard BF16 conversion.
	b += 0x7fff + ((b >> 16) & 1)
	return uint16(b >> 16)
}

type outputTensor struct {
	Name    string
	Data    []byte
	MeanRow []byte
}

func buildRows(src *safetensorsReader, mapping []int, cols int) (outputTensor, error) {
	rowBytes := cols * 2
	out := outputTensor{Name: "", Data: make([]byte, len(mapping)*rowBytes), MeanRow: make([]byte, rowBytes)}
	row := make([]byte, rowBytes)
	mean := make([]float32, cols)
	exactCount := 0
	for sid, tid := range mapping {
		if tid < 0 {
			continue
		}
		if err := src.ReadRow(tid, row); err != nil {
			return out, fmt.Errorf("read source row %d: %w", tid, err)
		}
		dst := out.Data[sid*rowBytes : (sid+1)*rowBytes]
		copy(dst, row)
		for j := range mean {
			mean[j] += bf16ToFloat32(binary.LittleEndian.Uint16(row[2*j:]))
		}
		exactCount++
	}
	if exactCount == 0 {
		return out, errors.New("no exact rows to initialize special tokens")
	}
	for j, sum := range mean {
		binary.LittleEndian.PutUint16(out.MeanRow[2*j:], float32ToBF16RNE(sum/float32(exactCount)))
	}
	for sid, tid := range mapping {
		if tid >= 0 {
			continue
		}
		copy(out.Data[sid*rowBytes:(sid+1)*rowBytes], out.MeanRow)
	}
	return out, nil
}

func writeSafetensors(path string, tensors []outputTensor, rows, cols int) error {
	entries := map[string]any{"__metadata__": map[string]string{"format": "pt", "source": "lightning-16k-vocab-swap-v1"}}
	offset := int64(0)
	for _, t := range tensors {
		entries[t.Name] = tensorDesc{DType: "BF16", Shape: []int64{int64(rows), int64(cols)}, DataOffsets: []int64{offset, offset + int64(len(t.Data))}}
		offset += int64(len(t.Data))
	}
	header, err := json.Marshal(entries)
	if err != nil {
		return err
	}
	for len(header)%8 != 0 {
		header = append(header, ' ')
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".lightning16k-vocab-swap-*.tmp")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err = binary.Write(tmp, binary.LittleEndian, uint64(len(header))); err == nil {
		_, err = tmp.Write(header)
	}
	for _, t := range tensors {
		if err == nil {
			_, err = tmp.Write(t.Data)
		}
	}
	if err == nil {
		err = tmp.Sync()
	}
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	// Link gives atomic no-overwrite semantics on this same-filesystem temp.
	if err = os.Link(tmpPath, path); err != nil {
		return err
	}
	return nil
}

type rowReceipt struct {
	Tensor       string `json:"tensor"`
	StudentRow   int    `json:"student_row"`
	TeacherRow   int    `json:"teacher_row"`
	Method       string `json:"method"`
	SourceSHA256 string `json:"source_sha256,omitempty"`
	OutputSHA256 string `json:"output_sha256"`
}

type tensorManifest struct {
	Name                          string  `json:"name"`
	SourceShard                   string  `json:"source_shard"`
	SourceShardBytes              int64   `json:"source_shard_bytes"`
	SourceShape                   []int64 `json:"source_shape"`
	OutputShape                   []int64 `json:"output_shape"`
	DType                         string  `json:"dtype"`
	CopiedExactRows               int     `json:"copied_exact_rows"`
	MeanInitializedRows           []int   `json:"mean_initialized_rows"`
	ReadbackExactRowsBitIdentical bool    `json:"readback_exact_rows_bit_identical"`
	MeanRowSHA256                 string  `json:"mean_row_sha256"`
}

type manifest struct {
	Schema                       string           `json:"schema"`
	Route                        string           `json:"route"`
	Device                       string           `json:"device"`
	InputScope                   string           `json:"input_scope"`
	TeacherModel                 string           `json:"teacher_model"`
	TeacherConfigSHA256          string           `json:"teacher_config_sha256"`
	TeacherTokenizerSHA256       string           `json:"teacher_tokenizer_sha256"`
	TeacherIndexSHA256           string           `json:"teacher_index_sha256"`
	StudentTokenizerSHA256       string           `json:"student_tokenizer_sha256"`
	StudentVocab                 int              `json:"student_vocab"`
	HiddenSize                   int              `json:"hidden_size"`
	ExactRows                    int              `json:"exact_rows"`
	UnmatchedSpecialRows         []int            `json:"unmatched_special_rows"`
	MappingSHA256                string           `json:"mapping_sha256"`
	Initialization               string           `json:"special_row_initialization"`
	TensorRows                   []tensorManifest `json:"tensors"`
	OutputFile                   string           `json:"output_file"`
	OutputFileBytes              int64            `json:"output_file_bytes"`
	OutputFileSHA256             string           `json:"output_file_sha256"`
	RowHashesFile                string           `json:"row_hashes_file"`
	RowHashesSHA256              string           `json:"row_hashes_sha256"`
	RawTokensOrCorpusTextWritten bool             `json:"raw_tokens_or_corpus_text_written"`
}

func fileSHA(path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()
	h := sha256.New()
	n, err := io.Copy(h, f)
	if err != nil {
		return "", n, err
	}
	return hex.EncodeToString(h.Sum(nil)), n, nil
}

func privateOutputDir(path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	if err = os.MkdirAll(abs, 0o700); err != nil {
		return "", err
	}
	root, err := filepath.EvalSymlinks(privateRoot)
	if err != nil {
		return "", err
	}
	real, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(root, real)
	if err != nil {
		return "", err
	}
	if rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", fmt.Errorf("output directory must be below %s", privateRoot)
	}
	return real, nil
}

func shaFileStrict(path, expected string) error {
	h, _, err := fileSHA(path)
	if err != nil {
		return err
	}
	if h != expected {
		return fmt.Errorf("pinned SHA mismatch for %s: got %s expected %s", path, h, expected)
	}
	return nil
}

func run() error {
	modelDir := flag.String("model-dir", "/Volumes/NVM/AI_Agent_Runtime/models/nemotron-3.5-lightning-30b-a3b-base-bf16", "local BF16 teacher directory")
	studentTok := flag.String("student-tokenizer", "/Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_tokenizer_stage1_v1/train_only_clean_04/global_mass.tokenizer.json", "pinned student tokenizer JSON")
	outFlag := flag.String("out-dir", "", "new output directory below Tensor64-Private")
	flag.Parse()
	if *outFlag == "" {
		return errors.New("--out-dir is required")
	}
	if err := shaFileStrict(*studentTok, expectedStudentSHA); err != nil {
		return err
	}
	teacherTokPath := filepath.Join(*modelDir, "tokenizer.json")
	configPath := filepath.Join(*modelDir, "config.json")
	indexPath := filepath.Join(*modelDir, "model.safetensors.index.json")
	for _, p := range []struct{ path, sha string }{{teacherTokPath, expectedTeacherTokSHA}, {configPath, expectedConfigSHA}, {indexPath, expectedIndexSHA}} {
		if err := shaFileStrict(p.path, p.sha); err != nil {
			return err
		}
	}
	outDir, err := privateOutputDir(*outFlag)
	if err != nil {
		return err
	}
	outPath := filepath.Join(outDir, "lightning-16k-vocab-swap.safetensors")
	rowPath := filepath.Join(outDir, "row-hashes.jsonl")
	manifestPath := filepath.Join(outDir, "manifest.json")
	for _, p := range []string{outPath, rowPath, manifestPath} {
		if _, err := os.Lstat(p); err == nil {
			return fmt.Errorf("refusing to overwrite existing output %s", p)
		} else if !os.IsNotExist(err) {
			return err
		}
	}

	const vocab, hidden, teacherRows, expectedExact = 16384, 2688, 131072, 16382
	student, studentSHA, err := loadTokenizer(*studentTok)
	if err != nil {
		return err
	}
	teacher, teacherSHA, err := loadTokenizer(teacherTokPath)
	if err != nil {
		return err
	}
	studentIDTokens, specials, err := studentIDs(student, vocab)
	if err != nil {
		return err
	}
	teacherTokens, err := teacherVocab(teacher, teacherRows)
	if err != nil {
		return err
	}
	mapping := make([]int, vocab)
	for sid, token := range studentIDTokens {
		if tid, ok := teacherTokens[token]; ok {
			mapping[sid] = tid
		} else {
			mapping[sid] = -1
		}
	}
	unmatched := make([]int, 0)
	exact := 0
	for sid, tid := range mapping {
		if tid >= 0 {
			exact++
		} else {
			unmatched = append(unmatched, sid)
			if !specials[sid] {
				return fmt.Errorf("unmatched student row %d is not marked special", sid)
			}
		}
	}
	if exact != expectedExact || len(unmatched) != 2 || unmatched[0] != 0 || unmatched[1] != 1 {
		return fmt.Errorf("unexpected vocabulary mapping: exact=%d unmatched=%v", exact, unmatched)
	}
	if len(specials) != 2 || !specials[0] || !specials[1] {
		return fmt.Errorf("unexpected special-token IDs: %v", sortedKeys(specials))
	}
	mapSHA := mappingHash(mapping)

	var index struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	idxBytes, err := os.ReadFile(indexPath)
	if err != nil {
		return err
	}
	if err = json.Unmarshal(idxBytes, &index); err != nil {
		return err
	}
	keys := []string{"backbone.embeddings.weight", "lm_head.weight"}
	readers := make([]*safetensorsReader, 2)
	defer func() {
		for _, r := range readers {
			if r != nil {
				_ = r.Close()
			}
		}
	}()
	tensors := make([]outputTensor, 2)
	shardPaths := make([]string, 2)
	shardSizes := make([]int64, 2)
	for i, key := range keys {
		shard, ok := index.WeightMap[key]
		if !ok {
			return fmt.Errorf("index lacks %s", key)
		}
		path := filepath.Join(*modelDir, shard)
		st, err := os.Stat(path)
		if err != nil {
			return err
		}
		r, err := openTensor(path, key, teacherRows, hidden)
		if err != nil {
			return err
		}
		readers[i] = r
		shardPaths[i] = path
		shardSizes[i] = st.Size()
		tensors[i], err = buildRows(r, mapping, hidden)
		if err != nil {
			return err
		}
		tensors[i].Name = key
	}
	if err = writeSafetensors(outPath, tensors, vocab, hidden); err != nil {
		return err
	}

	// Reopen the serialized shard and verify every row against the source or the
	// deterministic synthesized special row before emitting any receipt.
	rowBuf := make([]byte, hidden*2)
	var receipts bytes.Buffer
	writer := bufio.NewWriter(&receipts)
	tensorManifests := make([]tensorManifest, 2)
	for i, key := range keys {
		outReader, e := openTensor(outPath, key, vocab, hidden)
		if e != nil {
			return e
		}
		sourceBuf := make([]byte, hidden*2)
		exactOK := true
		for sid, tid := range mapping {
			if e = outReader.ReadRow(sid, rowBuf); e != nil {
				_ = outReader.Close()
				return e
			}
			rec := rowReceipt{Tensor: key, StudentRow: sid, TeacherRow: tid, OutputSHA256: rowHash(rowBuf)}
			if tid >= 0 {
				if e = readers[i].ReadRow(tid, sourceBuf); e != nil {
					_ = outReader.Close()
					return e
				}
				if !bytes.Equal(rowBuf, sourceBuf) {
					exactOK = false
					_ = outReader.Close()
					return fmt.Errorf("readback mismatch %s student row %d teacher row %d", key, sid, tid)
				}
				rec.Method = "exact_teacher_row"
				rec.SourceSHA256 = rowHash(sourceBuf)
			} else {
				if !bytes.Equal(rowBuf, tensors[i].MeanRow) {
					_ = outReader.Close()
					return fmt.Errorf("mean initialized row mismatch %s student row %d", key, sid)
				}
				rec.Method = "fp32_exact_row_mean_bf16_rne"
			}
			line, e := json.Marshal(rec)
			if e != nil {
				_ = outReader.Close()
				return e
			}
			if _, e = writer.Write(append(line, '\n')); e != nil {
				_ = outReader.Close()
				return e
			}
		}
		if e = outReader.Close(); e != nil {
			return e
		}
		tensorManifests[i] = tensorManifest{Name: key, SourceShard: filepath.Base(shardPaths[i]), SourceShardBytes: shardSizes[i], SourceShape: []int64{teacherRows, hidden}, OutputShape: []int64{vocab, hidden}, DType: "BF16", CopiedExactRows: exact, MeanInitializedRows: append([]int(nil), unmatched...), ReadbackExactRowsBitIdentical: exactOK, MeanRowSHA256: rowHash(tensors[i].MeanRow)}
	}
	if err = writer.Flush(); err != nil {
		return err
	}
	if err = atomicfile.Write(rowPath, receipts.Bytes(), 0o600); err != nil {
		return err
	}
	outSHA, outSize, err := fileSHA(outPath)
	if err != nil {
		return err
	}
	rowSHA, _, err := fileSHA(rowPath)
	if err != nil {
		return err
	}
	manifestData := manifest{Schema: "lightning16k-vocab-swap-v1", Route: "HOST", Device: "Mac CPU only", InputScope: "tokenizer/model metadata and selected teacher parameter rows only; no corpus text read", TeacherModel: "Nemotron-3.5-Lightning-30B-A3B Base BF16", TeacherConfigSHA256: expectedConfigSHA, TeacherTokenizerSHA256: teacherSHA, TeacherIndexSHA256: expectedIndexSHA, StudentTokenizerSHA256: studentSHA, StudentVocab: vocab, HiddenSize: hidden, ExactRows: exact, UnmatchedSpecialRows: unmatched, MappingSHA256: mapSHA, Initialization: "exact rows copied byte-identically; each unmatched special row is FP32 arithmetic mean of exact rows in student-ID order, rounded to BF16 nearest-even", TensorRows: tensorManifests, OutputFile: filepath.Base(outPath), OutputFileBytes: outSize, OutputFileSHA256: outSHA, RowHashesFile: filepath.Base(rowPath), RowHashesSHA256: rowSHA, RawTokensOrCorpusTextWritten: false}
	mb, err := json.MarshalIndent(manifestData, "", "  ")
	if err != nil {
		return err
	}
	mb = append(mb, '\n')
	if err = atomicfile.Write(manifestPath, mb, 0o600); err != nil {
		return err
	}
	fmt.Printf("HOST: output=%s bytes=%d sha256=%s exact_rows=%d unmatched_special_rows=%v mapping_sha256=%s row_hashes_sha256=%s\n", outPath, outSize, outSHA, exact, unmatched, mapSHA, rowSHA)
	return nil
}

func sortedKeys(m map[int]bool) []int {
	out := make([]int, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "lightning16k-vocab-swap:", err)
		os.Exit(1)
	}
}
