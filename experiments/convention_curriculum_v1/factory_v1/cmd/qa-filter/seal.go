package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os/exec"
)

// Python is the canonical serializer used by lineage.py: its float spelling,
// arbitrary-sized integers and Unicode ordering must not be replaced by Go's.
// The projection also ensures Go's case-insensitive struct decoding cannot
// interpret a different field from the one whose seal was checked.
const sealVerifier = `
import hashlib, hmac, json, re, sys

def pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate JSON key')
        result[key] = value
    return result

def invalid_constant(value):
    raise ValueError('invalid JSON number')

def seal(obj, key):
    if not isinstance(obj, dict):
        raise ValueError('sealed value is not an object')
    digest = obj.get(key)
    if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise ValueError('invalid seal: ' + key)
    data = json.dumps({k:v for k,v in obj.items() if k != key}, sort_keys=True,
                      separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    if not hmac.compare_digest(digest, hashlib.sha256(data).hexdigest()):
        raise ValueError('seal mismatch: ' + key)

def project(obj, keys):
    if not isinstance(obj, dict):
        raise ValueError('expected object')
    return {k: obj[k] for k in keys if k in obj}

try:
    obj = json.loads(sys.stdin.buffer.read().decode('utf-8'), object_pairs_hook=pairs,
                     parse_constant=invalid_constant)
    seal(obj, 'review_bundle_sha256')
    drafts = obj['drafts']
    if not isinstance(drafts, dict) or not isinstance(drafts.get('candidates'), list) or not isinstance(obj.get('reviews'), list):
        raise ValueError('invalid drafts or reviews')
    candidates = []
    for c in drafts['candidates']:
        seal(c, 'candidate_sha256')
        p = project(c, ('candidate_id', 'candidate_sha256'))
        messages = c.get('messages', [])
        if not isinstance(messages, list):
            raise ValueError('invalid messages')
        p['messages'] = [project(m, ('role', 'content')) for m in messages]
        candidates.append(p)
    reviews = [project(r, ('candidate_id', 'candidate_sha256', 'verdict')) for r in obj['reviews']]
    sys.stdout.write(json.dumps({'drafts': {'candidates': candidates}, 'reviews': reviews},
                                ensure_ascii=True, allow_nan=False))
except (ValueError, TypeError, KeyError, UnicodeError, RecursionError, OverflowError) as e:
    print('seal verification failed: ' + str(e), file=sys.stderr)
    sys.exit(1)
`

func verifiedBundle(data []byte) (bundle, error) {
	var b bundle
	cmd := exec.Command("python3", "-c", sealVerifier)
	cmd.Stdin = bytes.NewReader(data)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	output, err := cmd.Output()
	if err != nil {
		return b, fmt.Errorf("canonical verification: %w: %s", err, stderr.String())
	}
	if err := json.Unmarshal(output, &b); err != nil {
		return b, fmt.Errorf("verified bundle fields: %w", err)
	}
	return b, nil
}
