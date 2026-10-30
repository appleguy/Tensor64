// ChatGPT composer: enter a task text, verify it character for character from the macOS Chrome
// accessibility tree, then click Send at most once. Plain script (no imports) so the same text can be
// run in the seat's `js` tool; under Node it also exports its functions for tests.
// The tree comes from `app.getAXState({disableDiffing: true})`. In it a settable composer reads
//   "<tabs><index> text entry area (settable) <label>, Value: <value>"
// where <value> is raw (newlines are real newlines) and the next element line follows it. An empty
// composer reports its own label as the value, so "empty" means value === label.

function axComposers(ax) {
  const out = [];
  const re = /(?:^|\n)\t*(\d+) text entry area \(settable\)(?: |(?=, Value: ))/g;
  let m;
  while ((m = re.exec(ax)) !== null) {
    const start = m.index + m[0].length;
    const nl = ax.indexOf('\n', start);
    const k = ax.indexOf(', Value: ', start);
    if (k < 0 || (nl >= 0 && k > nl)) {
      out.push({ index: Number(m[1]), label: nl < 0 ? ax.slice(start) : ax.slice(start, nl), valueStart: -1 });
    } else {
      out.push({ index: Number(m[1]), label: ax.slice(start, k), valueStart: k + 9 });
    }
  }
  return out;
}

// True when `rest` has a clean end of the composer value at position n: end of text, the focused-element
// footer, or the next element line whose index is above the composer's. `blankOk` tolerates blank lines
// in between; only the empty-composer test uses it (an empty composer prints its label and a blank line).
function valueEndsAt(rest, n, index, blankOk) {
  const tail = rest.slice(n);
  if (tail === '') return true;
  const gap = blankOk ? '\\n+' : '\\n';
  if (new RegExp('^' + gap + 'The focused UI element').test(tail)) return true;
  const e = new RegExp('^' + gap + '\\t*(\\d+) [A-Za-z]').exec(tail);
  return !!e && Number(e[1]) > index;
}

function findComposer(ax) {
  const hits = axComposers(ax).filter((c) => /^(New chat in .+|Ask ChatGPT|Ask anything)$/.test(c.label));
  return hits.length === 1 ? hits[0].index : null;
}

function checkComposer(ax, index, body) {
  const cs = axComposers(ax).filter((c) => c.index === index);
  if (cs.length !== 1) return { ok: false, state: 'missing', reason: 'composer-element-missing-or-duplicated', found: cs.length };
  const c = cs[0];
  if (c.valueStart < 0) return { ok: false, state: 'missing', reason: 'composer-has-no-value-field', label: c.label };
  const rest = ax.slice(c.valueStart);
  if (rest.startsWith(c.label) && valueEndsAt(rest, c.label.length, index, true) && body !== c.label) {
    return { ok: false, state: 'empty', reason: 'composer-empty', label: c.label };
  }
  if (rest.startsWith(body) && valueEndsAt(rest, body.length, index)) {
    return { ok: true, state: 'exact', reason: 'exact', chars: body.length, lines: body.split('\n').length };
  }
  // Mismatch: describe it. The value is cut at the first element line that follows it.
  let candidate = rest;
  const re = /\n\t*(\d+) [A-Za-z]/g;
  let m;
  while ((m = re.exec(rest)) !== null) {
    if (Number(m[1]) > index) { candidate = rest.slice(0, m.index); break; }
  }
  let p = 0;
  while (p < candidate.length && p < body.length && candidate[p] === body[p]) p++;
  let reason = 'different';
  if (candidate.length < body.length && p === candidate.length) reason = 'truncated';
  else if (candidate.length > body.length && p === body.length) reason = 'extra-text-after-body';
  return {
    ok: false, state: 'other', reason,
    bodyChars: body.length, valueChars: candidate.length, firstDifference: p,
    bodyLines: body.split('\n').length, valueLines: candidate.split('\n').length,
  };
}

// The footer of a full tree names the focused element: "The focused UI element is <index> <role> ...".
function focusedIndex(ax) {
  const m = /(?:^|\n)The focused UI element is (\d+) /.exec(ax);
  return m ? Number(m[1]) : null;
}

// The composer's current text as the tree shows it (cut at the next element line), or null.
function composerValueText(ax, index) {
  const cs = axComposers(ax).filter((c) => c.index === index);
  if (cs.length !== 1 || cs[0].valueStart < 0) return null;
  const rest = ax.slice(cs[0].valueStart);
  const re = /\n(?:\t*(\d+) [A-Za-z]|The focused UI element)/g;
  let m;
  while ((m = re.exec(rest)) !== null) {
    if (m[1] === undefined || Number(m[1]) > index) return rest.slice(0, m.index);
  }
  return rest;
}

function sendButtons(ax) {
  const out = [];
  const re = /(?:^|\n)\t*(\d+) button Send(?=$|\n|,)/g;
  let m;
  while ((m = re.exec(ax)) !== null) out.push(Number(m[1]));
  return out;
}

function userTurns(ax) {
  return (ax.match(/(?:^|\n)\t*\d+ heading You said:/g) || []).length;
}

async function sha256Hex(text) {
  const bytes = new TextEncoder().encode(text);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return { hex: Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join(''), bytes: bytes.length };
}

// Enter `body` into an empty composer and submit it once, only if the composer then holds exactly the body.
// `body` is the task text as the seat typed it into this call; `expectedSha256` and `expectedBytes` are the
// values given with the task (computed from the original text), so a mistyped `body` is refused before any
// page access. `method` is 'paste' (one native app.paste of the text, after clicking the composer and
// checking focus) or 'setValue' (one accessibility value set). An existing draft is never touched: a
// non-empty composer stops the run. Every stop before the click returns submitted:false. A failure at or
// after the click returns submitted:'uncertain': never call this again after that.
async function enterAndSubmitOnce(app, body, expectedSha256, expectedBytes, method) {
  if (typeof body !== 'string' || body.length === 0) return { submitted: false, stage: 'decode', reason: 'empty-or-non-string-body' };
  if (method !== 'paste' && method !== 'setValue') return { submitted: false, stage: 'decode', reason: 'method-must-be-paste-or-setValue' };
  let h;
  try { h = await sha256Hex(body); } catch (e) { return { submitted: false, stage: 'decode', reason: 'sha256-unavailable', error: String(e) }; }
  if (h.hex !== expectedSha256 || h.bytes !== expectedBytes) {
    return { submitted: false, stage: 'decode', reason: 'body-differs-from-the-task-text', gotSha256: h.hex, gotBytes: h.bytes, expectedSha256, expectedBytes };
  }
  const ax0 = await app.getAXState({ disableDiffing: true });
  const index = findComposer(ax0);
  if (index === null) return { submitted: false, stage: 'locate', reason: 'not-exactly-one-composer' };
  const before = checkComposer(ax0, index, body);
  if (before.state !== 'empty') return { submitted: false, stage: 'before', reason: 'composer-not-empty', detail: before };
  const turnsBefore = userTurns(ax0);
  if (method === 'paste') {
    await app.click(index);
    const axF = await app.getAXState({ disableDiffing: true });
    if (findComposer(axF) !== index || focusedIndex(axF) !== index || checkComposer(axF, index, body).state !== 'empty') {
      return { submitted: false, stage: 'focus', reason: 'composer-not-focused-or-changed', focused: focusedIndex(axF) };
    }
    await app.paste(body, { format: 'text' });
  } else {
    await app.setValue(index, body);
  }
  const ax1 = await app.getAXState({ disableDiffing: true });
  const after = checkComposer(ax1, index, body);
  if (!after.ok) {
    // Clean up only our own text, and only if the same composer still holds exactly what we just read.
    let cleanup = 'not-needed';
    if (after.state === 'other') {
      cleanup = 'skipped-composer-changed';
      try {
        const axC = await app.getAXState({ disableDiffing: true });
        const same = findComposer(axC) === index && composerValueText(axC, index) === composerValueText(ax1, index) &&
          (method !== 'paste' || focusedIndex(axC) === index);
        if (same) {
          await app.setValue(index, '');
          cleanup = checkComposer(await app.getAXState({ disableDiffing: true }), index, body).state === 'empty' ? 'cleared' : 'clear-failed';
        }
      } catch (e) { cleanup = 'clear-failed'; }
    }
    return { submitted: false, stage: 'verify', reason: after.reason, detail: after, cleanup };
  }
  const sends = sendButtons(ax1);
  if (sends.length !== 1) return { submitted: false, stage: 'send-button', reason: 'send-buttons-' + sends.length, composerIndex: index };
  try {
    await app.click(sends[0]);
    const ax2 = await app.getAXState({ disableDiffing: true });
    const turnsAfter = userTurns(ax2);
    return { submitted: true, composerIndex: index, sendIndex: sends[0], userTurnsBefore: turnsBefore, userTurnsAfter: turnsAfter, confirmed: turnsAfter === turnsBefore + 1 };
  } catch (e) {
    return { submitted: 'uncertain', stage: 'click', error: String(e) };
  }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { axComposers, valueEndsAt, findComposer, focusedIndex, composerValueText, checkComposer, sendButtons, userTurns, sha256Hex, enterAndSubmitOnce };
}
