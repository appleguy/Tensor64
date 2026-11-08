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
