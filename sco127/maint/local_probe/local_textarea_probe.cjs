// One inert local probe of native app.paste with multiline text. It opens a NEW tab on a data: page whose
// only content is a bare <textarea> (no form, script, network or submit action), pastes a fixed multiline
// fixture once, reads the textarea back from the accessibility tree and compares it character for
// character, then closes only that tab. It never touches ChatGPT, the clipboard (no read, no log), any
// other tab, or a composer. Plain script: paste into the seat's `js` tool; it defines
// runLocalTextareaProbe(app, nonce, verifier) where `verifier` is the exports of composer_verify.cjs
// (the same text, defined first). Returns an object; never throws.

const PROBE_FIXTURE = [
  'Probe fixture', '', 'Paragraph with two trailing spaces  ', '```js', 'function f(x) {', '\treturn x * 2;', '}', '```', '',
  '    four-space indented line', '\ttab-indented line', '', '', 'last line, no newline',
].join('\n');

function probeDataUrl(nonce) {
  return 'data:text/html,%3Ctitle%3ET64-PROBE-' + nonce + '%3C%2Ftitle%3E%3Ctextarea%20id%3Dt%20rows%3D30%20cols%3D100%3E%3C%2Ftextarea%3E';
}

// First line of a full tree: "0 standard window <title> - Google Chrome, URL: <url>", with ", Secondary Actions:
// Raise" either before or after the URL. The URL can be elided to "…".
function probeWindow(ax) {
  const m = /(?:^|\n)0 standard window (.*?) - Google Chrome(?:, Secondary Actions: [^,\n]*)?, URL: ([^\n]*?)(?:, Secondary Actions: [^\n]*)?(?=\n|$)/.exec(ax);
  return m ? { title: m[1], url: m[2] } : null;
}

async function runLocalTextareaProbe(app, nonce, verifier) {
  const out = { stages: [], fixtureChars: PROBE_FIXTURE.length, pasteCalls: 0, returnKeys: 0, tabOpened: false, tabClosed: false };
  const note = (s, extra) => out.stages.push(Object.assign({ stage: s }, extra || {}));
  const read = () => app.getAXState({ disableDiffing: true });
  const title = 'T64-PROBE-' + nonce;
  try {
    const start = probeWindow(await read());
    note('start', { window: start });
    await app.pressKey('super+t');
    let w = probeWindow(await read());
    if (!w || w.title !== 'New Tab' || !/^chrome:\/\/newtab/.test(w.url)) {
      out.result = 'stopped-no-new-tab';
      note('new-tab', { window: w });
      return out;
    }
    out.tabOpened = true;
    note('new-tab', { window: w });
    await app.pressKey('super+l');
    await app.typeText(probeDataUrl(nonce));
    out.returnKeys += 1;
    await app.pressKey('Return');
    const ax1 = await read();
    w = probeWindow(ax1);
    const composers = verifier.axComposers(ax1);
    if (!w || w.title !== title || !(/^data:/.test(w.url) || w.url === '\u2026') || composers.length !== 1) {
      out.result = 'stopped-fixture-tab-not-identified-left-open';
      note('identify', { window: w, textareas: composers.length });
      return out;
    }
    const idx = composers[0].index;
    const empty = verifier.checkComposer(ax1, idx, PROBE_FIXTURE);
    note('identify', { window: { title: w.title, urlPrefix: w.url.slice(0, 20) }, textareaIndex: idx, state: empty.state });
    if (empty.state !== 'empty') { out.result = 'stopped-textarea-not-empty-left-open'; return out; }
    await app.click(idx);
    const ax2 = await read();
    const w2 = probeWindow(ax2);
    if (verifier.focusedIndex(ax2) !== idx || !w2 || w2.title !== title) {
      out.result = 'stopped-focus-not-on-fixture-textarea-left-open';
      note('focus', { focused: verifier.focusedIndex(ax2), window: w2 });
      return out;
    }
    note('focus', { focused: idx });
    out.pasteCalls += 1;
    await app.paste(PROBE_FIXTURE, { format: 'text' });
    const ax3 = await read();
    const cmp = verifier.checkComposer(ax3, idx, PROBE_FIXTURE);
    const shown = verifier.composerValueText(ax3, idx);
    note('readback', { ok: cmp.ok, state: cmp.state, reason: cmp.reason, bodyChars: cmp.bodyChars, valueChars: cmp.valueChars, firstDifference: cmp.firstDifference, valueReadable: shown !== null, shownIsFixturePlusOneNewline: shown === PROBE_FIXTURE + '\n' });
    out.exact = cmp.ok === true;
    out.readbackAvailable = shown !== null;
    const w3 = probeWindow(ax3);
    if (!w3 || w3.title !== title || verifier.focusedIndex(ax3) !== idx) {
      out.result = 'readback-done-focus-changed-tab-left-open';
      note('close', { skipped: true, window: w3, focused: verifier.focusedIndex(ax3) });
      return out;
    }
    await app.pressKey('super+w');
    out.tabClosed = true;
    const after = probeWindow(await read());
    note('close', { windowAfter: after });
    out.result = out.exact ? 'exact' : (out.readbackAvailable ? 'differs' : 'readback-unavailable');
    return out;
  } catch (e) {
    out.result = 'error-tab-left-as-is';
    note('error', { error: String(e) });
    return out;
  }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { PROBE_FIXTURE, probeDataUrl, probeWindow, runLocalTextareaProbe };
}
