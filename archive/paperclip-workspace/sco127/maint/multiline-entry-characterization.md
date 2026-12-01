# Multiline text entry into the ChatGPT composer through native Computer Use — characterization (SCO-127 for SCO-201/SCO-273)

Written 2026-10-30 01:30Z. HOST analysis of a copy of the seat's own transcript plus inert local tests; **no ChatGPT, no Chrome control, no clipboard access, no seat command, no provider connection.** Read-only ssh to the M2 for plugin metadata only. UNCLEAN, no independent review.

## What is documented

| Fact | Source |
|---|---|
| `app.paste(text, {format: "text"\|"md"\|"html"})` exists on macOS apps; the macOS app `paste` "uses the system pasteboard then restores the user's previous clipboard contents"; docs say "Prefer `paste` for formatted content and multiline text"; "specify text, md, or html explicitly". | CUA docs excerpt `sco127/maint/cua_docs_from_seat.txt` lines 82, 235-238 |
| `app.typeText(text, elementIndex?)`: element index is Linux only; macOS tool output: "Typing into a specific element is only supported on Linux." How `typeText` treats `\n` is **not specified**. | docs line 85; seat tool output 2026-10-30 00:55:19Z |
| `Target.setValue(elementIndex, value)` is in the interface for every target; no platform restriction is stated. | docs line 140 area |
| The `js` tool runs `/Applications/ChatGPT.app/Contents/Resources/cua_node/bin/node` v24.22.1 (has Web Crypto and `TextEncoder`; whether the REPL sandbox exposes `globalThis.crypto` is **not verified**). | M2 `.mcp.json`, `node --version` |
| The native implementation is a compiled service (`Codex Computer Use.app`); there is no readable source for newline handling. | M2 plugin cache |

## What the seat's own history shows (rollout copy, 4,680 records; plugin build probably `computer-use 1.0.1001641`, from directory dates — an inference)

1. **2026-10-28 04:38:13Z and 04:38:34Z — two `paste(body, {format:"md"})` calls.** Both ran while the *Global search* combo box had focus (AX footer: "The focused UI element is 559 combo box (settable) Search"), so they never reached the composer. They say nothing about paste into the composer.
2. **04:38:53Z — `setValue(351, body)`, body 2,517 characters, 12 lines with blank lines.** The next full tree shows the composer element `text entry area (settable) New chat in Tensor64, Value: <the whole body, blank lines intact>`, and a `button Send` appeared (it is absent while the composer is empty). **04:39:23Z `click(358)` on Send → "You said:" heading, Stop button, ChatGPT generating.** This is the only end-to-end native multiline entry and send in the record. It is on an older plugin build; it was never repeated on the current one.
3. An empty composer reports its **own label as its value** ("Value: New chat in Tensor64", then "Value: Ask ChatGPT" after a send) followed by a blank line. "Empty" therefore means value == label.
4. `typeText` with no index and a single line has worked (e.g. 2026-10-29 18:58:34Z `SCO-201-WEB-ROUNDTRIP-20261029-OK`). **Multiline `typeText` was never run.** `paste` into a focused composer was never run.
5. `setValue` calls on 10-29 (omnibox, six calls) returned without error; their effect is unclear. **Correction to my 01:06Z note (SCO-127 `48e9740b`): I wrote that `typeText` with an element index *and `setValue`* are Linux-only. The transcript supports that only for `typeText` with an index. No `setValue` call raised that error.**
6. "Locked, opens access options / Usage limit reached" row: it was already in the model picker at 2026-10-28 04:39:11Z, 12 seconds before the send in item 2 that ChatGPT accepted. So its presence did not prevent a Pro send then. It is still not attributed to Pro or GPT-6; this does not show Pro capacity is available now.

## What was tested locally (inert: recorded trees and a fake `app`)

`sco127/maint/composer_verify/` (`node --test`, 46 tests pass). Fixtures: the composer subtree of the real 10-28 trees (empty, filled, after-send) plus a synthetic fixture with blank lines, trailing spaces, tab and four-space indentation and code fences.
- The check is character for character: the composer value must start with the task text and end at the next element line (or the focus footer). Rejected, each tested: truncation at the first blank line, last character missing, CRLF, doubled text, an extra trailing newline, leading space, interior character change, same-length word change, blank line removed or added, two lines swapped, tab→spaces, indentation stripped, trailing spaces stripped, fence changed, fence removed, zero-width space, NBSP, lookalike letter.
- The real recorded filled composer verifies exactly against the 2,517-character body that was set (the first real use of the check).
- Mutation check: replacing the check with the first draft's line-count/first/last-line rule fails 12 of the 46 tests.
- Flow tests with a fake app for both entry methods (`paste`, `setValue`): one entry call, one Send click, only after the exact check; never a Send click on a failed check; refuses a non-empty composer without writing; refuses two composer-looking elements; for `paste`, refuses to paste unless the click made the composer the focused element (a paste with search-box focus would land there); refuses 0 or 2 Send buttons; a Send click or post-click read that fails is "uncertain" with exactly one click; refuses a body whose SHA-256 or byte length differs from the values given with the task (a mistyped copy of the text).
- Cleanup of the script's own failed text happens only if the same composer still holds exactly what was just read (tested with a simulated person's edit in between: nothing is cleared). A pre-existing draft is never cleared.

## What is still unverified (none of this was tested live)

- Native `app.paste` into a text area, and into the ChatGPT composer (ProseMirror may alter pasted fences, indentation or blank lines; the exact check would stop the run, not repair it).
- That the AX `Value` of the composer is complete above 2.5 KB (a cap would make the check fail, which is the safe direction).
- `setValue` on the composer in the current plugin build; whether it avoids the clipboard (no document says so).
- That the clipboard restore works as documented (not read, not logged, not claimed).
- Whether `globalThis.crypto.subtle` exists in the seat's REPL (if not, the script stops before touching the page).
- The Send button's label ("Send") and the "You said:" heading in the current page build; the follow-up conversation composer label ("Ask ChatGPT" seen after a send).
- Anything about a dedicated browser (SCO-273): Computer Use targets applications, not tabs.

## Fresh-page authentication versus existing-tab access (separate states; times UTC, from the seat's tool output)

| State | Observation |
|---|---|
| Existing already-loaded tab | The SCO-224 conversation tab stayed rendered and signed in through 01:04:41Z ("SCO 201 Web Roundtrip", "You said:" present, picker "Pro, 5 of 5"). A tab that is already loaded says nothing about whether a fresh page request authenticates. |
| Fresh tab → the saved conversation URL | 00:56:28Z `super+l`, type `https://chatgpt.com/c/6ae3975b-…`, Return: loaded signed in at 00:56:34Z (one observation). |
| Fresh tab → `https://chatgpt.com/` | 09:50:23Z → `auth.openai.com/choose-an-account`, blank (seat stopped). 16:37:52Z → account chooser, then at 16:38:21Z the signed-in `chatgpt.com/` home page after two clicks I cannot identify. 01:04:54Z → account chooser; selecting the listed account (click 33) → `auth.openai.com/log-in/password` ("Enter your password") at 01:05:04Z; the seat typed no credentials and returned to the authenticated tab by tab search at 01:06:42Z. |
| Not established | Why the same session served the conversation URL at 00:56Z and redirected the home URL at 01:04Z (n = 1 each); whether a login in an isolated profile would persist. The tab opened by the 01:04:48Z diagnostic and left on the password page is the owner's controller's; I did not touch it. |

## Decision input for the Board (not a go)

- The v1 patch (`seat-prompt-text-entry.patch`, b396bcd) is superseded: it checked line count and first/last line (the Board's local characterization showed an altered middle passes) and assumed a new-conversation page. **Do not apply it.**
- `seat-prompt-composer-v2.patch` replaces it: the script above embedded in the seat prompt, hash-pinned text, exact comparison, empty-composer requirement, entry method `paste` (the documented candidate) with `setValue` as the one-word alternative that has the single recorded success. Unapplied; `git apply --check` is clean against the working tree with the owner's uncommitted hunks; `go test ./internal/runnerweb ./cmd/paperclip-chatgpt-web` and the 46 Node tests pass on a copy of that tree.
- The Board's inert `data:` textarea probe was **not run**: the M2 screen is locked (front application `loginwindow`, `CGSSessionScreenIsLocked` true, HID idle about 20 minutes at 01:27Z); I did not wake or unlock it, and there was no controller to coordinate with.
