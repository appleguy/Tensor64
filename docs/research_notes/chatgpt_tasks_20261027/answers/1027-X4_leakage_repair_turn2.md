<!-- ChatGPT Web (GPT-6 High) output, copied UNMODIFIED 2026-10-27; a PROPOSAL; patch tested in a scratch copy (20 passed) by t64-codesign, not yet applied to main. -->

# Tensor64 leakage repair packet (2026-10-27)

**Decision: HOLD remains.** All source context lines were read from the current repo and verified; no unverified patch hunks. The patch leaves original corpus SHA-256 values and train/validation splitting unchanged. Only a scratch copy outside the repo was edited. Persistent pytest is synthetic and imports no torch.

## Apply

From canonical repo root, the training lead should review then run these commands:

    git apply --check /Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-030203-894f/leakage_v2.patch
    git apply /Volumes/NVM/AI_Agent_Runtime/state/zd/20261027-030203-894f/leakage_v2.patch
    python3 -m pytest -q experiments/t64_quality/test_leakage_regressions_v1.py experiments/t64_quality/test_audit_contamination_independent_v1.py experiments/t64_quality/test_audit_eos_document_overlap.py

Scratch verification: 13 synthetic tests passed; git apply --check passed against canonical without changes. Previous existing audit tests: 7 passed. Full old corpus-builder test collection is blocked here by missing torch in the available project venv. Run it in an authorized CPU test environment before committing.

## 1–2. Unified diffs (three scripts and one new pytest file)

~~~diff
diff --git a/experiments/t64_quality/build_document_disjoint_corpus_v2.py b/experiments/t64_quality/build_document_disjoint_corpus_v2.py
--- a/experiments/t64_quality/build_document_disjoint_corpus_v2.py
+++ b/experiments/t64_quality/build_document_disjoint_corpus_v2.py
@@ -51,6 +51,10 @@
 def canonical(s:str)->str:
  if not isinstance(s,str):raise ValueError("text content must be str")
  return unicodedata.normalize("NFC",s.replace("\r\n","\n").replace("\r","\n")).strip()
+def secondary_digest(content:str)->str:
+ """Advisory NFKC/casefold/whitespace fingerprint; never replaces corpus SHA."""
+ folded=" ".join(unicodedata.normalize("NFKC",content).casefold().split())
+ return hashlib.sha256(folded.encode("utf8")).hexdigest()
 def doc_text_spans(row:dict[str,Any])->tuple[list[tuple[str,bool]],str]:
  if "messages" in row:
   if "text" in row:raise ValueError("both text and messages supplied")
@@ -92,11 +96,13 @@
  tok_json=tokenizer_dir/"tokenizer.json"
  expected=j.get("tokenizer_sha256")
  if not expected or sha_file(tok_json)!=expected:raise ValueError("tokenizer changed")
- locked=set()
+ locked=set(); locked_secondary=set()
  if heldout_hashes:
   raw=json.loads(heldout_hashes.read_text())
   locked=set(raw.get("document_sha256",[]))
-  if not all(len(x)==64 for x in locked):raise ValueError("invalid locked hash list")
+  locked_secondary=set(raw.get("normalized_text_sha256",[]))
+  if not all(len(x)==64 for x in locked|locked_secondary):
+   raise ValueError("invalid heldout hash list")
  # Validate every pinned file before creating any output.
  for source in entries:
   p=Path(source["path"])
@@ -114,6 +120,7 @@
    spans[(family,split)]=(out/f"{split}_{family}.doc_spans.jsonl").open("x",encoding="utf8")
    streams[(family,split)]=(data,mask)
  counters=Counter(); tokens=Counter(); lengths=Counter(); hashes=set(); group_splits={}
+ secondary_seen={}
  offset=defaultdict(int)
  try:
   for source in entries:
@@ -123,10 +130,16 @@
      if not line.strip():continue
      row=json.loads(line)
      segments,h=doc_text_spans(row)
+     soft=secondary_digest("".join(chunk for chunk,_ in segments))
      if h in locked:
       counters["heldout_exact_excluded"]+=1;continue
+     if soft in locked_secondary:
+      counters["heldout_secondary_excluded"]+=1;continue
      if h in hashes:
       counters["duplicate_exact_removed"]+=1;continue
+     if soft in secondary_seen and secondary_seen[soft]!=h:
+      counters["secondary_clashes_flagged"]+=1  # Flag, do not alter split.
+     secondary_seen.setdefault(soft,h)
      hashes.add(h)
      group=row.get("source_group")
      if j.get("require_source_groups") and (not isinstance(group,str) or not group.strip()):
@@ -167,6 +180,11 @@
          "val_ppm":val_ppm,"salt_sha256":hashlib.sha256(salt.encode()).hexdigest(),
          "newly_pinned_full_documents":len(hashes),"duplicate_exact_removed":counters["duplicate_exact_removed"],
          "locked_heldout_exact_excluded":counters["heldout_exact_excluded"],
+         "locked_heldout_secondary_excluded":counters["heldout_secondary_excluded"],
+         "secondary_normalized_clashes_flagged":counters["secondary_clashes_flagged"],
+         "secondary_fingerprint":"NFKC_casefold_whitespace_SHA256_v1",
+         "secondary_heldout_list_supplied":bool(locked_secondary),
+         "secondary_heldout_screen_complete":False,  # Requires separate coverage audit.
          "docs_by_family_split":{f"{f}:{s}":counters[(f,s)] for f in families for s in ("train","val")},
          "token_counts":{f"{f}:{s}":tokens[(f,s)] for f in families for s in ("train","val")},
          "assistant_target_tokens":lengths["assistant_target_tokens"],
diff --git a/experiments/t64_quality/certify_sft_external_prompt_disjoint_v1.py b/experiments/t64_quality/certify_sft_external_prompt_disjoint_v1.py
--- a/experiments/t64_quality/certify_sft_external_prompt_disjoint_v1.py
+++ b/experiments/t64_quality/certify_sft_external_prompt_disjoint_v1.py
@@ -13,6 +13,13 @@
 from pathlib import Path
 from filter_existing_sft_no_programming_v1 import sha,canonical,content_spans
 
+def all_user_prompt_groups(messages):
+ """Exact NFC fingerprints of every nonempty user turn, not just the first."""
+ prompts={canonical(m["content"]) for m in messages
+          if m.get("role")=="user" and isinstance(m.get("content"),str)
+          and canonical(m["content"])}
+ if not prompts:raise ValueError("missing user prompt")
+ return frozenset(hashlib.sha256(p.encode("utf8")).hexdigest() for p in prompts)
 def run(source:Path,source_sha:str,compiled:Path,test_groups:Path,test_sha:str,out:Path):
  if out.exists():raise FileExistsError(out)
  if sha(source)!=source_sha or sha(test_groups)!=test_sha:raise ValueError("source/test fingerprint SHA mismatch")
@@ -31,10 +38,7 @@
    content=content_spans(row["messages"])
    if content is None:raise ValueError("source malformed")
    digest=hashlib.sha256(content.encode("utf8")).hexdigest()
-   first=next((canonical(x["content"]) for x in row["messages"] if x.get("role")=="user" and isinstance(x.get("content"),str) and canonical(x["content"])),"")
-   if not first:raise ValueError("missing user prompt")
-   group=hashlib.sha256(first.encode("utf8")).hexdigest()
-   doc_group[digest]=group
+   doc_group[digest]=all_user_prompt_groups(row["messages"])
    count+=1
  if count<300000:raise ValueError("incomplete original filtered source")
  out.mkdir(mode=0o700,parents=True,exist_ok=False)
@@ -50,7 +54,7 @@
     last=end
     group=doc_group.get(h)
     if group is None:raise ValueError("source doc hash absent")
-    if group in tests:
+    if not group.isdisjoint(tests):
      totals["heldout_prompt_documents_removed"]+=1
      totals["heldout_prompt_tokens_removed"]+=end-start
      continue
@@ -75,6 +79,7 @@
   "assistant_target_tokens":totals["train_assistant_targets"]+totals["val_assistant_targets"],
   "external_test_disjointness_screened":True,
   "external_test_exact_prompt_disjoint":True,
+  "external_test_all_user_turns_screened":True,
   "external_test_sha256":test_sha,
   "external_test_prompt_groups_count":len(tests),
   "external_test_prompt_documents_removed":totals["heldout_prompt_documents_removed"],
diff --git a/experiments/t64_quality/audit_contamination_independent_v1.py b/experiments/t64_quality/audit_contamination_independent_v1.py
--- a/experiments/t64_quality/audit_contamination_independent_v1.py
+++ b/experiments/t64_quality/audit_contamination_independent_v1.py
@@ -178,6 +178,19 @@
     return dict(stats)
 
 
+def pretrain_window_starts(n, win=60, stride=45):
+ """Cover every word, including a non-stride-aligned tail."""
+ if win<=0 or stride<=0:raise ValueError("invalid window parameters")
+ if n<=0:return []
+ starts=list(range(0,max(1,n-win+1),stride))
+ tail=max(0,n-win)
+ if starts[-1]!=tail:starts.append(tail)
+ covered=0
+ for s in starts:
+  assert s<=covered, "unscanned word gap"
+  covered=max(covered,min(n,s+win))
+ assert covered==n, "unscanned document tail"
+ return starts
 def audit_pretrain(idx, srcs, keep_filter, frac, seed, out_rows, win=60, stride=45):
     rnd = random.Random(seed)
     stats = defaultdict(int)
@@ -191,7 +204,7 @@
             stats["docs_scanned"] += 1
             ws = words(text)
             stats["words_scanned"] += len(ws)
-            for s in range(0, max(1, len(ws) - win + 1), stride):
+            for s in pretrain_window_starts(len(ws), win, stride):
                 for h in idx.check_text(ws[s:s + win], "pre", require_answer=True, use_minhash=False):
                     stats[h[0] + "|" + h[2]] += 1
                     out_rows.append({"corpus": "pretrain", "file": Path(p).name, "method": h[0], "eval_id": h[1], "eval_set": h[2],
diff --git a/experiments/t64_quality/test_leakage_regressions_v1.py b/experiments/t64_quality/test_leakage_regressions_v1.py
new file mode 100644
--- /dev/null
+++ b/experiments/t64_quality/test_leakage_regressions_v1.py
@@ -0,0 +1,117 @@
+"""SYNTHETIC-only leakage regressions. Does not import torch."""
+import hashlib
+import json
+from pathlib import Path
+import sys
+
+import pytest
+
+sys.path.insert(0, str(Path(__file__).resolve().parent))
+import build_document_disjoint_corpus_v2 as b
+import certify_sft_external_prompt_disjoint_v1 as c
+import audit_contamination_independent_v1 as a
+
+
+class FakeTokenizer:
+    eos_token_id = 0
+
+    def __len__(self):
+        return 8192
+
+    def encode(self, text, add_special_tokens=False):
+        return [3, 4]
+
+
+def prepare_build(tmp_path, monkeypatch, texts):
+    source = tmp_path / "input.jsonl"
+    source.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts))
+    tokenizer = tmp_path / "tokenizer"
+    tokenizer.mkdir()
+    (tokenizer / "tokenizer.json").write_text("synthetic")
+    monkeypatch.setattr(b, "_load_tokenizer", lambda _: FakeTokenizer())
+    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
+    manifest = tmp_path / "sources.json"
+    manifest.write_text(json.dumps({
+        "schema": "t64-raw-document-source-list-v2",
+        "tokenizer_sha256": sha(tokenizer / "tokenizer.json"),
+        "source_files": [{"family": "general", "path": str(source),
+                          "sha256": sha(source)}]}))
+    return manifest, tokenizer
+
+
+def test_s1_secondary_fingerprint_and_heldout_quarantine(tmp_path, monkeypatch):
+    original = "The Moon is bright at dusk."
+    altered = "the   moon is bright at dusk."
+    manifest, tok = prepare_build(tmp_path, monkeypatch,
+                                  [altered, "Unrelated third text."])
+    original_sha = b.doc_text_spans({"text": original})[1]
+    assert original_sha != b.doc_text_spans({"text": altered})[1]
+    assert b.secondary_digest(original) == b.secondary_digest(altered)
+    heldout = tmp_path / "heldout.json"
+    heldout.write_text(json.dumps({
+        "document_sha256": [original_sha],
+        "normalized_text_sha256": [b.secondary_digest(original)]}))
+    receipt = b.build(manifest, tok, tmp_path / "compiled", heldout)
+    assert receipt["locked_heldout_secondary_excluded"] == 1
+    assert receipt["secondary_heldout_list_supplied"] is True
+    assert receipt["secondary_heldout_screen_complete"] is False
+    assert receipt["newly_pinned_full_documents"] == 1
+
+
+def test_s1_secondary_clash_is_flag_only(tmp_path, monkeypatch):
+    manifest, tok = prepare_build(tmp_path, monkeypatch,
+                                  ["Hello  World", "hello world"])
+    receipt = b.build(manifest, tok, tmp_path / "compiled")
+    assert receipt["newly_pinned_full_documents"] == 2
+    assert receipt["secondary_normalized_clashes_flagged"] == 1
+    assert sum(receipt["docs_by_family_split"].values()) == 2
+
+
+def test_s1_legacy_heldout_hash_not_misreported_as_normalized(tmp_path, monkeypatch):
+    manifest, tok = prepare_build(tmp_path, monkeypatch, ["Another document"])
+    heldout = tmp_path / "heldout.json"
+    heldout.write_text(json.dumps({"document_sha256": ["0" * 64]}))
+    receipt = b.build(manifest, tok, tmp_path / "compiled", heldout)
+    assert receipt["secondary_heldout_screen_complete"] is False
+
+
+def test_s2_later_user_turn_blocked():
+    messages = [
+        {"role": "user", "content": "Discuss the weather."},
+        {"role": "assistant", "content": "Fine."},
+        {"role": "user", "content": "What color is the synthetic moon?"},
+    ]
+    late = hashlib.sha256(b"What color is the synthetic moon?").hexdigest()
+    first = hashlib.sha256(b"Discuss the weather.").hexdigest()
+    groups = c.all_user_prompt_groups(messages)
+    assert groups == {first, late}
+    assert not groups.isdisjoint({late})
+    assert first != late
+
+
+@pytest.mark.parametrize("n", [0, 1, 59, 60, 61, 100, 105, 106])
+def test_s3_all_window_boundaries(n):
+    starts = a.pretrain_window_starts(n, win=60, stride=45)
+    assert len(starts) == len(set(starts))
+    assert sorted(starts) == starts
+    covered = {i for s in starts for i in range(s, min(n, s + 60))}
+    assert covered == set(range(n))
+    assert (starts[-1] if starts else None) == (max(0, n - 60) if n else None)
+
+
+def test_s3_tail_reaches_audit(tmp_path):
+    text = " ".join(f"token{i:03}" for i in range(100))
+    p = tmp_path / "docs.jsonl"
+    p.write_text(json.dumps({"text": text}) + "\n")
+
+    class Index:
+        def __init__(self):
+            self.windows = []
+
+        def check_text(self, words, tag, **kwargs):
+            self.windows.append(words)
+            return []
+
+    idx = Index()
+    a.audit_pretrain(idx, [p], lambda _: True, 1.0, 1996, [])
+    assert idx.windows[-1] == a.words(text)[40:100]
~~~

The secondary fingerprint is NFKC + casefold + Unicode whitespace collapse + SHA-256. The existing heldout hash-list format gains optional normalized_text_sha256. New secondary hash collisions against heldout are excluded, but same-secondary-fingerprint collisions between otherwise admitted source documents are **flagged, not silently deduplicated or resplit**. A heldout list containing only legacy exact hashes gets secondary_heldout_screen_complete=false. A new secondary list sets secondary_heldout_list_supplied=true, but screen completeness still remains false until an independent receipt proves coverage of every heldout document. Heldout normalized hashes must be computed from the same full rendered spans as doc_text_spans, including role labels for dialogue, not raw individual messages. The SFT change checks every user turn against the original exact NFC test-group hashes, and the pretraining change asserts complete contiguous window coverage.

## 3. Mac CPU design: REAL selected Q16 versus clean panels and imatrix

Scope: 219,260 selected Q16 training documents / 900,002,942 original bytes (user-provided evidence); 499 Stage A clean; 2,499 Stage B final; all imatrix input documents. Pin SHA-256 for selection, both panels, imatrix and each source root, with matching-row coverage. Audit selected document identities, not just disjoint shard names. Exact manifest field names remain UNVERIFIED.

**Stage 0, deterministic:** NFC exact full-rendered-document hashes; independent NFKC/casefold/whitespace hashes; URL canonicalization, paragraph IDs and document boundaries. Distinguish URL collision from actual text overlap.

**Stage 1, exact subspan:** Make an evaluation-side inverted index of every 13-word overlapping shingle, after NFKC/casefold Unicode word segmentation. Store keyed HMAC-SHA256 (truncate to 128 bits), eval document ID and word offset. Stream selected training and imatrix word shingles through this index; aggregate adjacent matching offsets into contiguous match lengths, checking at least 13 and at least 30 words. Verify candidates in private local memory. Repeated boilerplate remains a candidate until adjudicated. Never persist text, unhashed shingles, public/unsalted short-string hashes, decoded documents or model logits.

**Stage 2, near-duplicate:** Five-word shingle sets, stable seeded 96-permutation MinHash, 24 bands of 4 rows. Under ideal independent permutations the theoretical collision probability at Jaccard 0.60 is 1-(1-0.6^4)^24 = 0.96425 (ANALYTIC), above the requested 0.95, not guaranteed recall. Run this on documents and overlapping paragraphs/windows, stable keyed band hashes (never Python process-randomized hash), then verify candidate 5-shingle Jaccard >=0.60 and containment. Report empirical sensitivity on deliberately injected duplicates at Jaccard bands and semantic near-duplicates separately as UNKNOWN. Stage 1 catches copied paragraphs that whole-document Jaccard misses.

**Resources:** Let N=219260, E=2998, W_T/W_E/W_I be word totals for train/eval/imatrix, C be candidate pairs. Packed full MinHash uses 8*96*(N+E) bytes = about 163 MiB (ANALYTIC), plus 12*24*N bytes = about 60 MiB for minimal uint64-band-key/uint32-document postings, plus runtime/database overhead. Eval subspan index stores roughly 24*W_E bytes (16-byte digest plus two uint32 coordinates), excluding dict overhead; use sorted files or disk-backed index on memory pressure. Naive shingle hashing across all MinHash permutations costs O(96*(W_T+W_E+W_I)+C*verification); rolling 13-gram stream scan costs O(W_T+W_E+W_I+hits), plus candidate verification. No time-per-document prediction.

**Receipt fields:** schema, source_pins, selection_sha256, stageA_sha256, stageB_sha256, imatrix_sha256, normalization_id, minhash_seed, input_counts, selected_rows_covered, missing_rows, words_scanned_by_source, candidate_pairs_by_rule, adjudicated_pairs_by_rule, confirmed_leaks_by_rule, boilerplate_only_by_rule, unresolved_by_rule, maximum_exact_subspan_words, minhash_injected_recall_by_similarity, coverage_by_root, reviewer, generated_at, freeze_gate. PASS requires full selected+imatrix coverage, zero confirmed leaks, and zero unresolved candidates; candidate counts need not be zero. Even PASS is not semantic-independence or teacher-pretraining proof.

## 4. Lightning Base cutoff strata

Vendor-reported cutoff: September 2025. Build independent tables for Stage A clean and Stage B final, each split by web-edu / books / qa / science / recent-encyclopedic and era. From provenance fields (exact names UNVERIFIED) map domain/source URL or ID/shard/revision and an authoritative page creation or original publication date. Classify PRE if date <= 2025-08-31, CUTOFF_MONTH_UNKNOWN if September 2025, POST_VERIFIED if date >= 2025-10-01, POST_RECENT_WIKI as a *nested* Wikipedia page-created >= 2026-09-15 stratum, or DATE_UNKNOWN. A crawl date, retrieval date, or dataset-build date is never first publication. A post-cutoff page can quote old text, so these bins are chronology evidence, not a clean-pretraining certificate. Report N documents, N site/book/source clusters, scored bytes, teacher BPB and paired uncertainty per panel/domain/era. Keep missing retro gaming explicit.

## 5. One-hour priorities

First fix **all-user-turn SFT disjointness (S2)**, then the **pretraining window-tail/coverage hole (S3)**. They are deterministic high-consequence misses with tiny patches and synthetic tests. S1 patch is ready too, but actual safety depends on constructing and pinning its normalized heldout fingerprint list and auditing the real selected roots. Keep HOLD until the larger audit is adjudicated.

## RESULT

Built: patch, synthetic pytest, staged near-duplicate/receipt design, teacher exposure rule. Verified: git apply --check passes, staged pytest 13/13 PASS; preexisting independent audits 7/7 PASS. UNKNOWN: actual corpus overlap and training exposures, manifest field spellings. Changes only in scratch, no repo edits/commits/pushes. Next: training lead applies/tests/commits on main with its own paths; freeze remains HOLD.

STATUS: DONE
