package factory

import "regexp"

// MetadataQuestion detects questions about a source's packaging, not its subject.
// Answers are inspected only for web addresses, never for ordinary content.
func MetadataQuestion(question, answer string) bool {
	if metadataURL.MatchString(question) || metadataURL.MatchString(answer) {
		return true
	}
	for _, pattern := range metadataPatterns {
		if pattern.MatchString(question) {
			return true
		}
	}
	return false
}

var metadataURL = regexp.MustCompile(`(?i)\b(?:https?://|www\.)`)
var metadataPatterns = func() []*regexp.Regexp {
	patterns := []string{
		`(?i)\b(?:title|heading|headline)\b[^?\n]{0,100}\b(?:page|article|entry|editorial|post|website|site|section)\b|\b(?:page|article|entry|editorial|post|website|site|section)\b[^?\n]{0,100}\b(?:title|heading|headline)\b|\b(?:in|under) the (?:title|heading|headline)\b`,
		`(?i)\b(?:commenter|poster|username|wiki user|forum user)\b`,
		`(?i)\b(?:author|writer)\b[^?\n]{0,80}\b(?:page|article|entry|editorial|post|website|site)\b|\b(?:page|article|entry|editorial|post|website|site)\b[^?\n]{0,80}\b(?:author|writer)\b`,
		`(?i)\bheading\b`,
		`(?i)\b(?:year|date)\b[^?\n]{0,100}\b(?:listed|given)\b[^?\n]{0,100}\b(?:reference|source|citation)\b`,
		`(?i)\b(?:who|which|what)\b[^?\n]{0,100}\b(?:wrote|authored|posted)\b[^?\n]{0,100}\b(?:page|article|entry|editorial|post|wiki|forum)\b`,
		`(?i)\b(?:date|year|month|when)\b[^?\n]{0,100}\b(?:post(?:ed)?|edit(?:ed)?|forum|page|entry|editorial)\b|\b(?:post|edit)\s+(?:date|timestamp)\b`,
		`(?i)\b(?:citation|reference|source|cited)\b[^?\n]{0,100}\b(?:pages?|volume|issue|year|number|range)\b|\b(?:page|volume|issue)\s+(?:number|range)\b|\b(?:page|volume|issue)\b[^?\n]{0,100}\b(?:citation|reference|cited)\b`,
		`(?i)\b(?:url|web address|site navigation|navigation link|navigation menu|link text|link label)\b`,
		`(?i)\b(?:catalog(?:ue)?|sku|reference code|identifier)\b[^?\n]{0,100}\b(?:page|article|entry|listing|website|site|record|preview)\b|\b(?:page|article|entry|listing|website|site|record|preview)\b[^?\n]{0,100}\b(?:catalog(?:ue)?|sku|reference code|identifier)\b`,
	}
	out := make([]*regexp.Regexp, 0, len(patterns))
	for _, p := range patterns {
		out = append(out, regexp.MustCompile(p))
	}
	return out
}()
