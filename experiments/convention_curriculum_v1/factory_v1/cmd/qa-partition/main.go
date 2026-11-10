// qa-partition partitions a screened P2 packet by topic without sharing sources.
package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"tensor64/curriculum-factory-v1/internal/factory"
)

type passage struct {
	DocID  string `json:"doc_id"`
	Family string `json:"source_family"`
	Topic  string `json:"topic_class"`
}

func partition(data []byte, n int) ([][]byte, error) {
	if n < 1 || n > 4 {
		return nil, errors.New("partitions must be 1..4")
	}
	var packet map[string]json.RawMessage
	if err := json.Unmarshal(data, &packet); err != nil {
		return nil, err
	}
	var rows []json.RawMessage
	if err := json.Unmarshal(packet["passages"], &rows); err != nil || len(rows) == 0 {
		return nil, errors.New("passages missing")
	}
	groups := make([][]json.RawMessage, n)
	counts := make([]map[string]int, n)
	for i := range counts {
		counts[i] = map[string]int{}
	}
	docs, families, topicCount := map[string]bool{}, map[string]bool{}, map[string]int{}
	var schema string
	_ = json.Unmarshal(packet["schema"], &schema)
	familyPartition := map[string]int{}
	for _, raw := range rows {
		var p passage
		if json.Unmarshal(raw, &p) != nil || p.DocID == "" || p.Family == "" || p.Topic == "" {
			return nil, errors.New("invalid passage identity")
		}
		if docs[p.DocID] || (families[p.Family] && schema != "t64-p1-eval-qa-passages-v1") {
			return nil, errors.New("duplicate document or family")
		}
		docs[p.DocID] = true
		families[p.Family] = true
		i := topicCount[p.Topic] % n
		if schema == "t64-p1-eval-qa-passages-v1" {
			if prev, ok := familyPartition[p.Family]; ok {
				i = prev
			} else {
				familyPartition[p.Family] = i
				topicCount[p.Topic]++
			}
		} else {
			topicCount[p.Topic]++
		}
		groups[i] = append(groups[i], raw)
		counts[i][p.Topic]++
	}
	out := make([][]byte, n)
	for i := range out {
		if len(groups[i]) == 0 {
			return nil, errors.New("empty partition")
		}
		copyMap := map[string]json.RawMessage{}
		for k, v := range packet {
			copyMap[k] = v
		}
		copyMap["passages"], _ = json.Marshal(groups[i])
		copyMap["counts"], _ = json.Marshal(counts[i])
		b, err := json.Marshal(copyMap)
		if err != nil {
			return nil, err
		}
		out[i] = append(b, '\n')
	}
	return out, nil
}
func main() {
	if len(os.Args) != 4 {
		fmt.Fprintln(os.Stderr, "usage: qa-partition PACKET PRIVATE_OUTPUT_DIR N")
		os.Exit(2)
	}
	if err := run(os.Args[1], os.Args[2], os.Args[3]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
}
func run(input, dir, ns string) error {
	if err := factory.RequirePrivateOutput(input); err != nil {
		return err
	}
	if err := factory.RequirePrivateOutput(dir); err != nil {
		return err
	}
	var n int
	if _, err := fmt.Sscanf(ns, "%d", &n); err != nil {
		return err
	}
	data, err := os.ReadFile(input)
	if err != nil {
		return err
	}
	parts, err := partition(data, n)
	if err != nil {
		return err
	}
	if err = os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	for i, p := range parts {
		path := filepath.Join(dir, fmt.Sprintf("passages-w%d.json", i+1))
		f, e := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if e != nil {
			return e
		}
		if _, e = f.Write(p); e != nil {
			f.Close()
			return e
		}
		if e = f.Close(); e != nil {
			return e
		}
	}
	return nil
}
