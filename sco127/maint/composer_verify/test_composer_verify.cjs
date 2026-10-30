'use strict';
// Inert tests for composer_verify.cjs: recorded accessibility-tree fixtures and a fake `app`.
// Nothing here touches ChatGPT, Chrome, the clipboard or any network.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const v = require('./composer_verify.cjs');

const real = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures', 'real-20261028T0439Z.json'), 'utf8'));
const body = real.body;
const T = (n) => '\t'.repeat(n);

// A small multiline fixture with blank lines, indentation, trailing spaces, a tab and code fences.
const FIX = [
  'Title line', '', 'Paragraph with two trailing spaces  ', '```js', 'function f(x) {', '\treturn x * 2;', '}', '```', '',
  '    four-space indented line', '\ttab-indented line', '', '', 'last line, no newline',
].join('\n');

// Renders the composer area in the shape the recorded trees have. `value === ''` renders an empty composer.
function tree({ idx = 351, label = 'New chat in Tensor64', value = '', turns = 0, sends = 1, focus = idx, noLabel = false } = {}) {
  const L = [T(3) + '349 container'];
  for (let n = 0; n < turns; n++) L.push(T(4) + (300 + n) + ' heading You said:, Value: ' + (n + 1));
  L.push(T(5) + (idx - 1) + ' button Add files and more');
  const lab = noLabel ? '' : ' ' + label;
  const shown = value === '' ? (noLabel ? '' : label) + '\n' : value;
  L.push(T(5) + idx + ' text entry area (settable)' + lab + ', Value: ' + shown);
  L.push(T(6) + (idx + 1) + ' container');
  L.push(T(5) + (idx + 2) + ' pop up button Select ChatGPT model');
  if (value !== '') for (let n = 0; n < sends; n++) L.push(T(5) + (idx + 3 + n) + ' button Send');
  L.push(T(3) + '500 combo box (settable) Search, Placeholder: Search…');
  L.push('The focused UI element is ' + focus + (focus === idx ? ' text entry area (settable) ' + label : ' combo box (settable) Search'));
  return L.join('\n');
}

// ---- recorded fixtures (seat rollout 2026-10-28T04:38-04:39Z: native setValue on the composer, then Send) ----
test('recorded empty composer: found, empty (value is the label), no Send button', () => {
  const idx = v.findComposer(real.ax_empty);
  assert.equal(idx, 351);
  const c = v.checkComposer(real.ax_empty, idx, body);
  assert.equal(c.state, 'empty');
  assert.equal(c.ok, false);
  assert.deepEqual(v.sendButtons(real.ax_empty), []);
  assert.equal(v.focusedIndex(real.ax_empty), 351);
});

test('recorded filled composer holds the exact 2,517-character, 12-line body that was set', () => {
  assert.equal(body.length, 2517);
  assert.equal(body.split('\n').length, 12);
  const idx = v.findComposer(real.ax_filled);
  assert.equal(idx, 350);
  const c = v.checkComposer(real.ax_filled, idx, body);
  assert.equal(c.ok, true, JSON.stringify(c));
  assert.deepEqual(v.sendButtons(real.ax_filled), [358]);
});

test('recorded filled composer is rejected for every one-edit variation of the body', () => {
  const idx = 350;
  const variants = {
    truncatedAtFirstBlankLine: body.split('\n\n')[0],
    lastCharMissing: body.slice(0, -1),
    crlf: body.replace(/\n/g, '\r\n'),
    doubled: body + body,
    extraTrailingNewline: body + '\n',
    leadingSpace: ' ' + body,
    lookalikeLetter: body.replace('RSP', 'RЅP'),
    nbspInsteadOfSpace: body.replace(' ', ' '),
    otherText: 'something else entirely',
  };
  for (const [name, wrong] of Object.entries(variants)) {
    assert.equal(v.checkComposer(real.ax_filled, idx, wrong).ok, false, name + ' was accepted');
  }
  assert.equal(v.checkComposer(real.ax_filled, idx, body + '\nmore').reason, 'truncated');
  assert.equal(v.checkComposer(real.ax_filled, idx, body.slice(0, -1)).reason, 'extra-text-after-body');
});

test('recorded after-send tree: one user turn, composer back to its placeholder, no Send button', () => {
  assert.equal(v.userTurns(real.ax_sent), 1);
  assert.equal(v.findComposer(real.ax_sent), 365);
  assert.equal(v.checkComposer(real.ax_sent, 365, body).state, 'empty');
  assert.deepEqual(v.sendButtons(real.ax_sent), []);
});

// ---- interior sensitivity (the first draft of the seat prompt only compared line count and first/last line) ----
test('the composer is compared character for character, including interior text, blank lines, indentation and fences', () => {
  assert.equal(v.checkComposer(tree({ value: FIX }), 351, FIX).ok, true);
  const lines = FIX.split('\n');
  const swap = lines.slice(); [swap[4], swap[5]] = [swap[5], swap[4]];
  const variants = {
    interiorCharChanged: FIX.replace('function f(x)', 'function g(x)'),
    interiorWordSameLength: FIX.replace('return', 'retorn'),
    blankLineRemoved: lines.filter((_, i) => i !== 1).join('\n'),
    extraBlankLine: lines.slice(0, 1).concat(['']).concat(lines.slice(1)).join('\n'),
    twoLinesSwapped: swap.join('\n'),
    tabBecomesSpaces: FIX.replace('\treturn', '    return'),
    fourSpacesBecomeTwo: FIX.replace('    four-space', '  four-space'),
    trailingSpacesStripped: FIX.replace('trailing spaces  ', 'trailing spaces'),
    fenceChanged: FIX.replace('```js', '~~~js'),
    closingFenceRemoved: lines.filter((_, i) => i !== 7).join('\n'),
    fenceLanguageDropped: FIX.replace('```js', '```'),
    crlf: FIX.replace(/\n/g, '\r\n'),
    zeroWidthSpace: FIX.replace('Title', 'Ti​tle'),
    nbsp: FIX.replace('last line', 'last line'),
    curlyQuoteLike: FIX.replace('last line, no newline', 'last line, no newline’'),
  };
  for (const [name, wrong] of Object.entries(variants)) {
    assert.equal(wrong === FIX, false, name + ' is not a variant');
    assert.equal(v.checkComposer(tree({ value: wrong }), 351, FIX).ok, false, name + ' was accepted');
  }
});

test('a label-less textarea (a data: page) is read the same way', () => {
  assert.equal(v.checkComposer(tree({ value: FIX, noLabel: true }), 351, FIX).ok, true);
  assert.equal(v.checkComposer(tree({ value: '', noLabel: true }), 351, FIX).state, 'empty');
  assert.equal(v.checkComposer(tree({ value: FIX.replace('f(x)', 'g(x)'), noLabel: true }), 351, FIX).ok, false);
});

// ---- fake app ----
class FakeApp {
  constructor(o = {}) {
    this.label = o.label || 'New chat in Tensor64';
    this.mode = o.mode || 'faithful';
    this.idx = o.idx || 351;
    this.value = o.draft || '';
    this.turns = o.turns || 0;
    this.sendCount = o.sendCount === undefined ? 1 : o.sendCount;
    this.throwOnClick = !!o.throwOnClick;
    this.throwAfterClick = !!o.throwAfterClick;
    this.twoComposers = !!o.twoComposers;
    this.ignoreComposerClick = !!o.ignoreComposerClick;
    this.pasteAlsoCopiesToSearch = !!o.pasteAlsoCopiesToSearch;
    this.editOnRead = o.editOnRead || 0;
    this.focus = 'search';
    this.searchBox = '';
    this.calls = [];
    this.clicks = [];
    this.reads = 0;
    this.clicked = false;
  }
  render() {
    const i = this.idx;
    const L = [T(3) + '349 container'];
    for (let n = 0; n < this.turns; n++) L.push(T(4) + (300 + n) + ' heading You said:, Value: ' + (n + 1));
    L.push(T(5) + (i - 1) + ' button Add files and more');
    const shown = this.value === '' ? this.label + '\n' : this.value;
    L.push(T(5) + i + ' text entry area (settable) ' + this.label + ', Value: ' + shown);
    L.push(T(6) + (i + 1) + ' container');
    if (this.twoComposers) L.push(T(5) + (i + 40) + ' text entry area (settable) ' + this.label + ', Value: ' + this.label);
    L.push(T(5) + (i + 2) + ' pop up button Select ChatGPT model');
    if (this.value !== '') for (let n = 0; n < this.sendCount; n++) L.push(T(5) + (i + 3 + n) + ' button Send');
    L.push(T(3) + '500 combo box (settable) Search, Placeholder: Search…');
    L.push('The focused UI element is ' + (this.focus === 'composer' ? i + ' text entry area (settable) ' + this.label : '500 combo box (settable) Search'));
    return L.join('\n');
  }
  fault(val) {
    const m = this.mode;
    if (m === 'faithful') return val;
    if (m === 'truncate-first-paragraph') return val.split('\n\n')[0];
    if (m === 'drop') return this.value;
    if (m === 'crlf') return val.replace(/\n/g, '\r\n');
    if (m === 'double') return val + val;
    if (m === 'drop-last-char') return val.slice(0, -1);
    if (m === 'cap-60') return val.slice(0, 60);
    if (m === 'interior-char') return val.replace('function', 'functoin');
    if (m === 'interior-blank-line-lost') return val.replace('\n\n', '\n');
    if (m === 'fence-rewritten') return val.replace(/```/g, '~~~');
    if (m === 'indent-stripped') return val.replace(/^[ \t]+/gm, '');
    throw new Error('bad mode');
  }
  async getAXState(opts) {
    this.calls.push('getAXState');
    assert.deepEqual(opts, { disableDiffing: true });
    this.reads++;
    if (this.clicked && this.throwAfterClick) throw new Error('state read failed after click');
    if (this.editOnRead && this.reads === this.editOnRead) this.value += ' (a person typed this)';
    return this.render();
  }
  async setValue(index, val) {
    this.calls.push('setValue');
    assert.equal(index, this.idx);
    this.value = val === '' ? '' : this.fault(val);
  }
  async paste(text, opts) {
    this.calls.push('paste');
    assert.deepEqual(opts, { format: 'text' });
    if (this.focus === 'composer') this.value = this.fault(text);
    else this.searchBox += text;
  }
  async click(index) {
    this.calls.push('click');
    this.clicks.push(index);
    if (index === this.idx) { if (!this.ignoreComposerClick) this.focus = 'composer'; return; }
    this.clicked = true;
    if (this.throwOnClick) throw new Error('click failed');
    this.turns += 1;
    this.value = '';
    this.label = 'Ask ChatGPT';
  }
  async typeText() { throw new Error('typeText must not be called'); }
  async pressKey() { throw new Error('pressKey must not be called'); }
}

let meta;
test.before(async () => { const h = await v.sha256Hex(body); meta = [h.hex, h.bytes]; });
const enter = (app, method, text) => v.enterAndSubmitOnce(app, text === undefined ? body : text, ...meta, method);
let fixMeta;
test.before(async () => { const h = await v.sha256Hex(FIX); fixMeta = [h.hex, h.bytes]; });
const enterFix = (app, method) => v.enterAndSubmitOnce(app, FIX, ...fixMeta, method);
const sendClicks = (app) => app.clicks.filter((c) => c !== app.idx);

for (const method of ['paste', 'setValue']) {
  test(method + ': faithful entry is verified, then exactly one click on the one Send button, one new user turn', async () => {
    const app = new FakeApp();
    const r = await enter(app, method);
    assert.equal(r.submitted, true);
    assert.equal(r.confirmed, true);
    assert.deepEqual(sendClicks(app), [app.idx + 3]);
    assert.equal(app.calls.filter((c) => c === (method === 'paste' ? 'paste' : 'setValue')).length, 1);
  });

  test(method + ': follow-up conversation (existing user turns, label "Ask ChatGPT") counts one new turn', async () => {
    const app = new FakeApp({ label: 'Ask ChatGPT', turns: 2 });
    const r = await enter(app, method);
    assert.equal(r.submitted, true);
    assert.equal(r.userTurnsBefore, 2);
    assert.equal(r.userTurnsAfter, 3);
    assert.equal(r.confirmed, true);
  });

  for (const mode of ['truncate-first-paragraph', 'drop', 'crlf', 'double', 'drop-last-char', 'cap-60', 'interior-char', 'interior-blank-line-lost', 'fence-rewritten', 'indent-stripped']) {
    test(method + ' fault "' + mode + '": no Send click, stops at verify, own text cleaned up when it was written', async () => {
      const app = new FakeApp({ mode });
      const r = await enterFix(app, method);
      assert.equal(r.submitted, false);
      assert.equal(r.stage, 'verify');
      assert.deepEqual(sendClicks(app), []);
      assert.equal(app.value, '');
      assert.equal(r.cleanup, mode === 'drop' ? 'not-needed' : 'cleared');
    });
  }

  test(method + ': a person edits the composer between the failed check and the cleanup: nothing is cleared', async () => {
    const app = new FakeApp({ mode: 'interior-char', editOnRead: method === 'paste' ? 4 : 3 });
    const r = await enterFix(app, method);
    assert.equal(r.submitted, false);
    assert.equal(r.cleanup, 'skipped-composer-changed');
    assert.equal(app.value.endsWith('(a person typed this)'), true);
    assert.deepEqual(sendClicks(app), []);
  });

  test(method + ': a user draft already in the composer: nothing written, nothing clicked, draft untouched', async () => {
    const app = new FakeApp({ draft: 'half a sentence the owner was typing' });
    const r = await enter(app, method);
    assert.equal(r.submitted, false);
    assert.equal(r.stage, 'before');
    assert.equal(app.calls.includes('setValue') || app.calls.includes('paste'), false);
    assert.deepEqual(app.clicks, []);
    assert.equal(app.value, 'half a sentence the owner was typing');
  });

  test(method + ': two composer-looking elements stop at locate, writing nothing', async () => {
    const app = new FakeApp({ twoComposers: true });
    const r = await enter(app, method);
    assert.equal(r.stage, 'locate');
    assert.equal(app.calls.includes('setValue') || app.calls.includes('paste'), false);
  });

  test(method + ': zero or two Send buttons after a verified entry: no click', async () => {
    for (const n of [0, 2]) {
      const app = new FakeApp({ sendCount: n });
      const r = await enter(app, method);
      assert.equal(r.submitted, false);
      assert.equal(r.stage, 'send-button');
      assert.deepEqual(sendClicks(app), []);
    }
  });

  test(method + ': a click that throws, or a read that throws after the click, is uncertain with one Send click only', async () => {
    for (const o of [{ throwOnClick: true }, { throwAfterClick: true }]) {
      const app = new FakeApp(o);
      const r = await enter(app, method);
      assert.equal(r.submitted, 'uncertain');
      assert.equal(sendClicks(app).length, 1);
    }
  });
}

test('paste: if the click does not focus the composer, nothing is pasted (the text would land in the search box)', async () => {
  const app = new FakeApp({ ignoreComposerClick: true });
  const r = await enter(app, 'paste');
  assert.equal(r.submitted, false);
  assert.equal(r.stage, 'focus');
  assert.equal(app.calls.includes('paste'), false);
  assert.equal(app.searchBox, '');
  assert.deepEqual(sendClicks(app), []);
});

test('unknown entry method, empty or non-string body: refused before any read', async () => {
  for (const [text, method] of [[body, 'typeText'], [body, undefined], ['', 'paste'], [5, 'paste'], [null, 'setValue']]) {
    const app = new FakeApp();
    const r = await v.enterAndSubmitOnce(app, text, ...meta, method);
    assert.equal(r.submitted, false);
    assert.equal(r.stage, 'decode');
    assert.equal(app.calls.length, 0);
  }
});

test('a body that differs from the task text by one character is refused before any page access', async () => {
  const variants = [body.slice(0, -1), body + ' ', body.replace('RSP', 'RSP​'), body.replace('INT4', 'INT8')];
  for (const wrong of variants) {
    for (const method of ['paste', 'setValue']) {
      const app = new FakeApp();
      const r = await enter(app, method, wrong);
      assert.equal(r.submitted, false);
      assert.equal(r.reason, 'body-differs-from-the-task-text');
      assert.equal(app.calls.length, 0);
    }
  }
  const app = new FakeApp();
  const r = await v.enterAndSubmitOnce(app, body, meta[0], meta[1] + 1, 'paste');
  assert.equal(r.submitted, false);
  assert.equal(app.calls.length, 0);
});

test('a body with ", Value: " and element-looking lines is compared exactly', async () => {
  const tricky = 'first, Value: second\n\t99 container\n\t9999 text lookalike\nlast line';
  const th = await v.sha256Hex(tricky);
  const app = new FakeApp();
  const r = await v.enterAndSubmitOnce(app, tricky, th.hex, th.bytes, 'setValue');
  assert.equal(r.submitted, true);
});

test('a body that contains a line shaped like a Send button fails closed (two Send buttons), never clicks', async () => {
  const sendLike = 'x\n\t99 button Send\ny';
  const sh = await v.sha256Hex(sendLike);
  const app = new FakeApp();
  const r = await v.enterAndSubmitOnce(app, sendLike, sh.hex, sh.bytes, 'setValue');
  assert.equal(r.submitted, false);
  assert.equal(r.stage, 'send-button');
  assert.deepEqual(sendClicks(app), []);
});

test('the script text is self-contained: no imports, no require outside the export guard', () => {
  const src = fs.readFileSync(path.join(__dirname, 'composer_verify.cjs'), 'utf8');
  assert.equal(/\bimport\s|\brequire\(/.test(src), false);
  assert.equal(/\.typeText\(|\.pressKey\(/.test(src), false);
});
