package main

import (
	"encoding/json"
	"testing"
)

func TestPartition(t *testing.T) {
	data := []byte(`{"passages":[{"doc_id":"a","source_family":"1","topic_class":"x"},{"doc_id":"b","source_family":"2","topic_class":"x"},{"doc_id":"c","source_family":"3","topic_class":"y"},{"doc_id":"d","source_family":"4","topic_class":"y"}]}`)
	out, err := partition(data, 2)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range out {
		var p struct {
			Counts map[string]int `json:"counts"`
		}
		if json.Unmarshal(b, &p) != nil || p.Counts["x"] != 1 || p.Counts["y"] != 1 {
			t.Fatalf("bad partition %s", b)
		}
	}
	_, err = partition([]byte(`{"passages":[{"doc_id":"a","source_family":"1","topic_class":"x"},{"doc_id":"b","source_family":"1","topic_class":"x"}]}`), 2)
	if err == nil {
		t.Fatal("duplicate family accepted")
	}
}

func TestEvalFamilyStaysTogether(t *testing.T) {
	data := []byte(`{"schema":"t64-p1-eval-qa-passages-v1","passages":[{"doc_id":"a","source_family":"1","topic_class":"x"},{"doc_id":"b","source_family":"2","topic_class":"x"},{"doc_id":"c","source_family":"1","topic_class":"y"}]}`)
	parts, err := partition(data, 2)
	if err != nil {
		t.Fatal(err)
	}
	seen := map[string]int{}
	for i, part := range parts {
		var p struct {
			Passages []passage `json:"passages"`
		}
		if err = json.Unmarshal(part, &p); err != nil {
			t.Fatal(err)
		}
		for _, v := range p.Passages {
			if old, ok := seen[v.Family]; ok && old != i {
				t.Fatal("family split across partitions")
			}
			seen[v.Family] = i
		}
	}
}
