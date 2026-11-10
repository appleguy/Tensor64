package factory

import "regexp"

// MetadataQuestion identifies questions about the packaging of a source rather
// than its subject. It examines only the question and answer, not the context.
func MetadataQuestion(question, answer string) bool {
	s := question + "\n" + answer
	for _, pattern := range metadataPatterns {
		if pattern.MatchString(s) {
			return true
		}
	}
	return false
}

var metadataPatterns = func() []*regexp.Regexp {
	patterns := []string{
		`(?i)\b(?:page|article|entry|editorial|post|listing|website|site|section|page's)\b[^?\n]{0,100}\b(?:title|heading|headline|username|commenter|posted|published|publication date|edit date|timestamp|identifier|navigation)\b`,
		`(?i)\b(?:title|heading|headline|username|commenter|wiki user|forum post|word of the day|street date|sku|catalog(?:ue)?|reference code|identifier|url|web address|citation|page number|page range|volume number|issue number)\b`,
		`(?i)\b(?:date|year|month|when|who)\b[^?\n]{0,100}\b(?:post(?:ed)?|edit(?:ed)?|entry|editorial|listed as active|listed for the publication|listed for the .{1,35} source)\b`,
		`(?i)\b(?:how many|count)\b[^?\n]{0,100}\b(?:collections|records|items|ideas)\b[^?\n]{0,100}\b(?:heading|listed|catalog)\b`,
		`(?i)\b(?:https?://|www\.)`,
		`(?i)\b(?:which|what|who)\b[^?\n]{0,100}\b(?:principal|staff)\b[^?\n]{0,100}\b(?:description|page|listing)\b`,
		`(?i)\b(?:cited|citation)\b[^?\n]{0,100}\b(?:pages?|volume|issue|year)\b|\bpages?\s+[0-9]+\s+(?:to|[-–])\s*[0-9]+\b`,
		`(?i)\b(?:ask|asks|asked)\s+\w+\s+to\s+(?:source|cite)\b`,
	}
	out := make([]*regexp.Regexp, 0, len(patterns))
	for _, p := range patterns {
		out = append(out, regexp.MustCompile(p))
	}
	return out
}()
