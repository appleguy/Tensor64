package main

import (
	"os/exec"
	"strings"
	"testing"
)

// Fixed Python json.dumps/sha256 vector: non-ASCII key ordering, combining
// characters, supplementary Unicode, large integers and float spellings.
const sealedVector = `{"drafts":{"candidates":[{"candidate_id":"c","messages":[{"role":"user","content":"雪 😀 <&"},{"role":"assistant","content":"ok"}],"numbers":[1e-07,1e+20,-0.0,123456789012345678901234567890],"𐀀":"é","":"é","candidate_sha256":"65d46a8ce4bb21e5b18a9bdf2207682a8a7ae7ef7c9ee39b1fe27805559e4e96"}]},"reviews":[{"candidate_id":"c","candidate_sha256":"65d46a8ce4bb21e5b18a9bdf2207682a8a7ae7ef7c9ee39b1fe27805559e4e96","verdict":"accept"}],"reviewer":"historical","review_bundle_sha256":"7c18218edadee3fad0cf98b9e0da67ebbef7af7b915cd5e09e88bc1f3dae79ab"}`

// Recompute only the outer seal to distinguish candidate verification from
// bundle verification. This never modifies the candidate's recorded digest.
func resealOuter(t *testing.T, data string) string {
	t.Helper()
	cmd := exec.Command("python3", "-c", `import sys,json,hashlib
o=json.load(sys.stdin)
o.pop('review_bundle_sha256',None)
o['review_bundle_sha256']=hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
print(json.dumps(o,ensure_ascii=False))`)
	cmd.Stdin = strings.NewReader(data)
	out, err := cmd.Output()
	if err != nil {
		t.Fatal(err)
	}
	return string(out)
}

func TestVerifiedBundle(t *testing.T) {
	b, err := verifiedBundle([]byte(sealedVector))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bindAccepted(b); err != nil {
		t.Fatal(err)
	}
	if b.Drafts.Candidates[0].Messages[0].Content != "雪 😀 <&" {
		t.Fatal("Unicode changed")
	}

	for _, tc := range []struct{ name, data string }{
		{"bundle tampering", strings.Replace(sealedVector, `"reviewer":"historical"`, `"reviewer":"changed"`, 1)},
		{"candidate tampering with valid outer seal", resealOuter(t, strings.Replace(sealedVector, `"content":"ok"`, `"content":"changed"`, 1))},
		{"unmodeled candidate field", resealOuter(t, strings.Replace(sealedVector, `-0.0`, `0.0`, 1))},
		{"duplicate key", strings.Replace(sealedVector, `"reviewer":"historical"`, `"reviewer":"historical","reviewer":"historical"`, 1)},
		{"escaped duplicate key", strings.Replace(sealedVector, `"reviewer":"historical"`, `"reviewer":"historical","\u0072eviewer":"historical"`, 1)},
		{"nonfinite", strings.Replace(sealedVector, `-0.0`, `NaN`, 1)},
		{"unpaired surrogate", strings.Replace(sealedVector, `雪`, `\ud800`, 1)},
		{"invalid UTF-8", strings.Replace(sealedVector, `雪`, string([]byte{0xff}), 1)},
		{"trailing JSON", sealedVector + `{}`},
		{"missing seal", strings.Replace(sealedVector, `"review_bundle_sha256"`, `"other"`, 1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := verifiedBundle([]byte(tc.data)); err == nil {
				t.Fatal("accepted invalid bundle")
			}
		})
	}
}

func TestVerifiedBundleExactFields(t *testing.T) {
	// Go's decoder otherwise accepts Reviews as an alias for reviews.
	data := strings.Replace(sealedVector, `"reviewer":"historical"`, `"Reviews":[{"candidate_id":"evil","verdict":"accept"}],"reviewer":"historical"`, 1)
	b, err := verifiedBundle([]byte(resealOuter(t, data)))
	if err != nil {
		t.Fatal(err)
	}
	if len(b.Reviews) != 1 || b.Reviews[0].ID != "c" {
		t.Fatal("case-insensitive field alias accepted")
	}
}
