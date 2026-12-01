'use strict';
// Inert tests of the probe's control flow against a fake Chrome. Nothing real is touched.
const test = require('node:test');
const assert = require('node:assert/strict');
const v = require('../composer_verify/composer_verify.cjs');
const p = require('./local_textarea_probe.cjs');
const T = (n) => '\t'.repeat(n);
const NONCE = 'abc123';

class FakeChrome {
  constructor(o = {}) {
    this.o = o;
    this.tabs = [{ title: "Owner's tab", url: 'mail.example.com/inbox', kind: 'page', draft: 'owner draft text' }];
    this.front = 0;
    this.log = [];
    this.omnibox = '';
    this.pasted = 0;
    this.focusTextarea = false;
    this.clipboardTouched = false;
  }
  cur() { return this.tabs[this.front]; }
  fmtWindow(t) {
    const style = this.o.windowFormat || 'a';
    if (style === 'a') return '0 standard window ' + t.title + ' - Google Chrome, URL: ' + t.url;
    if (style === 'b') return '0 standard window ' + t.title + ' - Google Chrome, URL: ' + t.url + ', Secondary Actions: Raise';
    if (style === 'c') return '0 standard window ' + t.title + ' - Google Chrome, Secondary Actions: Raise, URL: ' + t.url;
    // Long URLs are elided in recorded trees ("URL: …"); short ones such as chrome://newtab/ are shown.
    return '0 standard window ' + t.title + ' - Google Chrome, URL: ' + (t.url.length > 60 ? '…' : t.url);
  }
  render() {
    const t = this.cur();
    const L = [this.fmtWindow(t), T(1) + '1 container'];
    if (t.kind === 'textarea') {
      // An empty field prints a blank line after its value (as the recorded empty composer does); a filled one does not.
      L.push(T(3) + '7 text entry area (settable), Value: ' + (t.value === '' ? '\n' : t.value + (this.o.extraNewline ? '\n' : '')));
      if (this.o.secondTextarea) L.push(T(3) + '9 text entry area (settable), Value: \n');
    } else if (t.kind === 'page') {
      L.push(T(3) + '20 text entry area (settable) Compose, Value: ' + t.draft);
    }
    L.push('The focused UI element is ' + (t.kind === 'textarea' && this.focusTextarea ? '7 text entry area (settable)' : '3 text field (settable) Address and search bar'));
    return L.join('\n');
  }
  async getAXState(opts) { assert.deepEqual(opts, { disableDiffing: true }); return this.render(); }
  async pressKey(k) {
    this.log.push('key:' + k);
    if (k === 'super+t' && !this.o.noNewTab) { this.tabs.push({ title: 'New Tab', url: 'chrome://newtab/', kind: 'blank' }); this.front = this.tabs.length - 1; }
    else if (k === 'super+l') { /* focus omnibox */ }
    else if (k === 'Return') {
      const t = this.cur();
      if (t.kind === 'blank' && this.omnibox.startsWith('data:')) {
        const mt = /ET64-PROBE-([a-z0-9]+)%3C/.exec(this.omnibox);
        t.title = this.o.wrongTitle ? 'Something else' : 'T64-PROBE-' + mt[1];
        t.url = this.omnibox; t.kind = 'textarea'; t.value = ''; this.focusTextarea = false;
      }
    } else if (k === 'super+w') {
      if (this.o.focusMovesBeforeClose) { this.front = 0; }
      if (this.cur().kind === 'textarea') { this.tabs.splice(this.front, 1); this.front = Math.min(this.front, this.tabs.length - 1); }
    }
  }
  async typeText(s) { this.log.push('type'); this.omnibox = s; }
  async click(i) { this.log.push('click:' + i); if (!this.o.clickIgnored) this.focusTextarea = true; if (this.o.focusMovesAfterClick) { this.front = 0; } }
  async paste(text, opts) {
    assert.deepEqual(opts, { format: 'text' });
    this.pasted++;
    const t = this.cur();
    if (t.kind !== 'textarea') { t.draft += text; return; }
    let val = text;
    if (this.o.fault === 'indent') val = text.replace(/^[ \t]+/gm, '');
    if (this.o.fault === 'crlf') val = text.replace(/\n/g, '\r\n');
    t.value = val;
    if (this.o.focusMovesAfterPaste) this.front = 0;
  }
  async readClipboard() { this.clipboardTouched = true; throw new Error('clipboard must not be read'); }
}

const run = (app) => p.runLocalTextareaProbe(app, NONCE, v);

test('fixture has blank lines, indentation, trailing spaces, a tab and code fences', () => {
  const f = p.PROBE_FIXTURE;
  assert.ok(f.includes('\n\n') && f.includes('\n    ') && f.includes('\n\t') && f.includes('  \n') && f.includes('```js'));
});

for (const windowFormat of ['a', 'b', 'c', 'elided']) {
  test('happy path with window line format ' + windowFormat + ': one new tab, one paste, exact readback, only that tab closed', async () => {
    const app = new FakeChrome({ windowFormat });
    const r = await run(app);
    assert.equal(r.result, 'exact', JSON.stringify(r));
    assert.equal(r.exact, true);
    assert.equal(r.pasteCalls, 1);
    assert.equal(app.pasted, 1);
    assert.equal(r.tabOpened && r.tabClosed, true);
    assert.equal(app.tabs.length, 1);
    assert.equal(app.tabs[0].draft, 'owner draft text');
    assert.equal(app.log.filter((k) => k === 'key:Return').length, 1);
    assert.equal(app.log.filter((k) => k === 'key:super+w').length, 1);
    assert.equal(app.clipboardTouched, false);
  });
}

test('no new tab appears after super+t: nothing is typed, pasted or closed (the owner tab is never navigated)', async () => {
  const app = new FakeChrome({ noNewTab: true });
  const r = await run(app);
  assert.equal(r.result, 'stopped-no-new-tab');
  assert.equal(app.log.includes('type'), false);
  assert.equal(app.log.includes('key:Return'), false);
  assert.equal(app.log.includes('key:super+w'), false);
  assert.equal(app.pasted, 0);
  assert.equal(app.tabs[0].url, 'mail.example.com/inbox');
});

test('fixture tab not positively identified (wrong title): no click, no paste, no close', async () => {
  const app = new FakeChrome({ wrongTitle: true });
  const r = await run(app);
  assert.equal(r.result, 'stopped-fixture-tab-not-identified-left-open');
  assert.equal(app.pasted, 0);
  assert.equal(app.log.includes('key:super+w'), false);
});

test('two textareas on the page: stops before any paste', async () => {
  const app = new FakeChrome({ secondTextarea: true });
  const r = await run(app);
  assert.equal(r.result, 'stopped-fixture-tab-not-identified-left-open');
  assert.equal(app.pasted, 0);
});

test('click does not focus the textarea: no paste (it would land elsewhere)', async () => {
  const app = new FakeChrome({ clickIgnored: true });
  const r = await run(app);
  assert.equal(r.result, 'stopped-focus-not-on-fixture-textarea-left-open');
  assert.equal(app.pasted, 0);
  assert.equal(app.log.includes('key:super+w'), false);
});

test('focus moves to another window after the click: no paste, no close', async () => {
  const app = new FakeChrome({ focusMovesAfterClick: true });
  const r = await run(app);
  assert.equal(r.result, 'stopped-focus-not-on-fixture-textarea-left-open');
  assert.equal(app.pasted, 0);
  assert.equal(app.log.includes('key:super+w'), false);
  assert.equal(app.tabs[0].draft, 'owner draft text');
});

test('focus moves after the paste: the readback is recorded but the tab is not closed', async () => {
  const app = new FakeChrome({ focusMovesAfterPaste: true });
  const r = await run(app);
  assert.equal(r.result, 'readback-done-focus-changed-tab-left-open');
  assert.equal(app.log.includes('key:super+w'), false);
  assert.equal(app.tabs.length, 2);
});

for (const fault of ['indent', 'crlf']) {
  test('paste that alters the text (' + fault + '): reported as differs with the first difference, tab still closed', async () => {
    const app = new FakeChrome({ fault });
    const r = await run(app);
    assert.equal(r.result, 'differs');
    assert.equal(r.exact, false);
    const rb = r.stages.find((s) => s.stage === 'readback');
    assert.equal(rb.ok, false);
    assert.equal(typeof rb.firstDifference, 'number');
    assert.equal(r.tabClosed, true);
  });
}

test('a textarea that reports one extra trailing newline is flagged as such, still a mismatch', async () => {
  const app = new FakeChrome({ extraNewline: true });
  const r = await run(app);
  assert.equal(r.result, 'differs');
  const rb = r.stages.find((s) => s.stage === 'readback');
  assert.equal(rb.shownIsFixturePlusOneNewline, true);
});

test('the script never reads the clipboard and never uses typeText except for the data URL', async () => {
  const app = new FakeChrome();
  await run(app);
  assert.equal(app.log.filter((k) => k === 'type').length, 1);
  const src = require('node:fs').readFileSync(require('node:path').join(__dirname, 'local_textarea_probe.cjs'), 'utf8');
  assert.equal(/clipboard|readClipboard|pbpaste/i.test(src.replace(/the clipboard \(no read, no log\)/, '')), false);
});
