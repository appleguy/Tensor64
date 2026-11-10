package factory

import "testing"

func TestMetadataQuestion(t *testing.T) {
	tests := []struct {
		q, a string
		want bool
	}{
		{"What is the page heading?", "Hardware", true},
		{"Which commenter posted this?", "Jane", true},
		{"When was the forum post made?", "In 2011", true},
		{"What page number does the citation give?", "46", true},
		{"What SKU is listed?", "ABC", true},
		{"Which URL should I visit?", "https://example.com", true},
		{"When did the Nintendo 64 launch?", "1996", false},
		{"Who wrote the novel Frankenstein?", "Mary Shelley", false},
	}
	for _, tt := range tests {
		if got := MetadataQuestion(tt.q, tt.a); got != tt.want {
			t.Errorf("%q: got %v", tt.q, got)
		}
	}
}
