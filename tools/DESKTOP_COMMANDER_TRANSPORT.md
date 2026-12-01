# Compact Desktop Commander text transport, V1

The local host now has `tools/dcx.py`, a standard-library-only transport for
multi-file edits through an existing Desktop Commander command invocation.
It accepts **xz-compressed UTF-8 JSON, encoded as base64**, with atomic writes,
SHA-256 content checking and optional compare-and-swap against the previous
version. The target must be beneath an explicitly specified root. Symlink
escapes and relative `..` paths are rejected.

## Request schema

```json
{"v":1,"ops":[
  {"path":"experiments/neural_life/example.txt",
   "text":"exact UTF-8 body here",
   "sha256":"SHA256 of UTF-8 body",
   "previous_sha256":null},
  {"op":"run","task":"diff-check"}
]}
```

`previous_sha256: null` only permits initial creation. Omit it when
intentionally replacing an existing file. The command recipes available are
`status`, `diff-check` and `tests` (Neural Life unittest discovery). The
packet cannot contain arbitrary shell commands or external file paths.

1. Encode on the sender: `python3 tools/dcx.py pack request.json`.
2. Supply the resulting base64 **as a single quoted argument** to
   `python3 tools/dcx.py apply /path/to/approved/root BASE64` on the host
   through Desktop Commander.
3. Inspect the JSON operation receipts, file hashes and exit statuses.
   Git staging/commits remain separate explicit actions.

Unit tests: `python3 -m unittest discover -s tools -p test_dcx.py -q`.
Two tests currently cover deterministic roundtrip/idempotence, CAS conflicts,
large text compressibility and traversal rejection.

## When it helps

Use for many long/repetitive code or documentation files and large literal text
where shell quoting, newline normalization and command size become costly.
For ordinary commands, or one small source patch, native Desktop Commander
`start_process` and `write_file` are simpler and avoid xz overhead. The
transport does **not** create a faster network or make RSP computation faster.
It is a convenience and reliability layer around the existing authorized host
connector, not a new persistent network service.

**Security:** The receiver is opt-in; file mutations are restricted to a
supplied project root, with a decompression limit and checksum verification.
Do not run arbitrary untrusted encoded packets. Use a task-unique source root
when multiple agents share the Mac Pro.
