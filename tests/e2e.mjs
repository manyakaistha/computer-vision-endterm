// node tests/e2e.mjs [local|BASE_URL] [scenario]   scenarios: widgets mock drill paper pages cards ask phone math
// Drives the installed Google Chrome. Any console error or failed request fails the run.
import { chromium } from 'playwright-core'; import assert from 'node:assert/strict'; import fs from 'node:fs';
import http from 'node:http'; import path from 'node:path';
let [, , base = 'local', only] = process.argv;
if (base === 'local') { /* serve _site from this process, so scenarios can run side by side */
  const T = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.webp': 'image/webp', '.woff2': 'font/woff2' };
  const srv = http.createServer((q, r) => { let u = decodeURIComponent(new URL(q.url, 'http://x').pathname); if (u === '/') u = '/index.html'; fs.readFile(path.join('_site', path.normalize(u)), (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': T[path.extname(u)] || 'application/octet-stream' }); r.end(e ? 'missing' : d); }); });
  await new Promise(k => srv.listen(0, '127.0.0.1', k)); base = `http://127.0.0.1:${srv.address().port}/`;
}
const shots = '.work/shots/'; fs.mkdirSync(shots, { recursive: true });
const b = await chromium.launch({ channel: 'chrome' });
let last;
async function fresh(size = { width: 1280, height: 850 }) { const c = await b.newContext({ viewport: size }), p = await c.newPage(); p.errs = []; last = p; p.on('console', m => m.type() === 'error' && p.errs.push(m.text())); p.on('pageerror', e => p.errs.push(String(e))); p.on('response', r => r.status() >= 400 && p.errs.push(r.status() + ' ' + r.url())); return p; }
const go = (p, u) => p.goto(new URL(u, base).href, { waitUntil: 'load' });
/* answer every visible question; pickRight(q) decides if it is answered correctly */
async function answer(p, right, clean = true) {
  for (const id of await p.$$eval('.q', x => x.map(e => e.id.slice(2)))) {
    const q = await p.evaluate(i => BANK.byId[i], id), ok = right(q); if (clean) { assert.ok(!q.alt, 'disputed key served: ' + id); assert.ok(q.p !== await p.evaluate(() => BANK.held), 'held paper served: ' + id); }
    if (q.t === 'txt') await p.fill(`#n-${id}`, ok ? q.a.T[0] : 'zz'); else if (q.t === 'num') await p.fill(`#n-${id}`, String(ok ? q.a.v ?? (q.a.lo + q.a.hi) / 2 : q.a.hi + 999));
    else for (const l of ok ? q.a.L : [...q.o.map(o => o[0]).filter(l => !q.a.L.includes(l)), q.a.L[0]].slice(0, 1) /* every option right: tick only one */) await p.click(`#q-${id} label:has(input[value="${l}"])`);
  }
}
const S = {
  async widgets() { /* calculators against answers worked out independently in Python */
    const p = await fresh(); await go(p, 'playground.html');
    const inIN = n => Math.round(n).toLocaleString('en-IN');
    const setF = async (w, name, val) => { const el = w.locator(`[name="${name}"]`); if (await el.evaluate(e => e.tagName) === 'SELECT') await el.selectOption(String(val)); else await el.fill(String(val)); };
    const vis = async loc => loc.evaluate(el => {
      const cl = el.cloneNode(true);
      cl.querySelectorAll('.katex').forEach(k => {
        const a = k.querySelector('annotation[encoding="application/x-tex"]');
        k.replaceWith(document.createTextNode(a ? a.textContent : k.textContent));
      });
      return cl.textContent
        .replace(/\\text\{([^}]*)\}/g, '$1')
        .replace(/\\mathbf\{([^}]*)\}/g, '$1')
        .replace(/\\times/g, 'x')
        .replace(/\{,\}/g, ',')
        .replace(/\\;/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
    });
    const clean = async label => {
      const bad = await p.evaluate(() => {
        const out = [];
        for (const w of document.querySelectorAll('.widget')) {
          if (/\bNaN\b|\bInfinity\b/.test(w.innerText)) out.push(w.dataset.w + ': NaN/Infinity');
          if (w.innerText.includes('\u2014')) out.push(w.dataset.w + ': em dash');
          if (w.querySelector('.katex-error')) out.push(w.dataset.w + ': katex-error');
        }
        return out;
      });
      assert.deepEqual(bad, [], label + ': ' + bad.join('; '));
    };
    const ids = ['conv', 'filter', 'receptive', 'iou', 'attention', 'recurrent', 'optimizer', 'vae', 'ddpm', 'infonce'];
    assert.deepEqual(await p.$$eval('.widget[data-w]', els => els.map(e => e.dataset.w)), ids);
    await clean('default');
    let nCases = 0;

    // conv
    {
      const w = p.locator('.widget[data-w="conv"]');
      for (const c of [
        { v: { H: 24, W: 24, Cin: 8, k: 3, s: 1, p: 1, d: 1, Cout: 12, b: 1 }, s: '24 x 24 x 12', has: [inIN(876), inIN(497664), inIN(80), inIN(108), inIN(188), inIN(41472), inIN(55296), inIN(96768), '0.2146', '0.1944'] },
        { v: { H: 31, W: 25, Cin: 4, k: 3, s: 2, p: 1, d: 2, Cout: 16, b: 0 }, s: '15 x 12 x 16', has: [inIN(576), inIN(103680), inIN(36), inIN(64), inIN(100), inIN(6480), inIN(11520), inIN(18000), '0.1736', '0.1736'] },
        { v: { H: 10, W: 10, Cin: 256, k: 7, s: 1, p: 3, d: 1, Cout: 512, b: 0 }, s: '10 x 10 x 512', has: [inIN(6422528), inIN(642252800), inIN(12544), inIN(131072), inIN(143616), inIN(1254400), inIN(13107200), inIN(14361600), '0.0224', '0.0224'] },
        { v: { H: 4, W: 4, Cin: 3, k: 5, s: 1, p: 0, d: 1, Cout: 8, b: 1 }, err: 1 },
      ]) {
        for (const [k, val] of Object.entries(c.v)) await setF(w, k, val);
        await clean('conv'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'conv err');
        else { const t = await vis(w.locator('output')); assert.ok(t.includes(c.s), t); for (const h of c.has) assert.ok(t.includes(h), `conv missing ${h}`); }
      }
      await setF(w, 'H', ''); await clean('conv empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // filter
    {
      const w = p.locator('.widget[data-w="filter"]');
      for (const c of [
        { preset: 'gauss', mode: 'corr', patch: [10, 20, 30, 40, 50, 60, 20, 40, 10], out: '36.875' },
        { preset: 'sobelx', mode: 'corr', patch: [10, 20, 30, 40, 50, 60, 20, 40, 10], out: '50' },
        { preset: 'sobelx', mode: 'conv', patch: [10, 20, 30, 40, 50, 60, 20, 40, 10], out: '-50' },
        { preset: 'median', mode: 'corr', patch: [10, 40, 35, 20, 30, 25, 40, 35, 15], out: '30' },
        { preset: 'custom', mode: 'conv', div: 1, patch: [1, 2, 3, 4, 5, 6, 7, 8, 9], kern: [1, 0, 2, 0, 3, 0, 4, 0, 5], out: '55' },
        { preset: 'custom', mode: 'corr', div: 0, patch: [10, 20, 30, 40, 50, 60, 20, 40, 10], kern: [1, 1, 1, 1, 1, 1, 1, 1, 1], err: 1 },
      ]) {
        await setF(w, 'preset', c.preset); await setF(w, 'mode', c.mode);
        for (let i = 0; i < 9; i++) await setF(w, 'p' + i, c.patch[i]);
        if (c.preset === 'custom') { await setF(w, 'div', c.div); for (let i = 0; i < 9; i++) await setF(w, 'k' + i, c.kern[i]); }
        await clean('filter'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'filter err');
        else assert.ok((await w.locator('output').innerText()).includes(c.out), `filter ${c.preset}/${c.mode} missing ${c.out}`);
      }
      await setF(w, 'preset', 'mean'); await setF(w, 'p4', ''); await clean('filter empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // receptive
    {
      const w = p.locator('.widget[data-w="receptive"]');
      for (const c of [
        { L: [['conv', 3, 1], ['pool', 2, 2], ['conv', 3, 1], ['off', 3, 1], ['off', 2, 2]], rf: '8 x 8', j: '2' },
        { L: [['conv', 7, 2], ['pool', 3, 2], ['conv', 3, 1], ['conv', 3, 2], ['conv', 3, 1]], rf: '43 x 43', j: '8' },
        { L: [['conv', 5, 1], ['off', 1, 1], ['off', 1, 1], ['off', 1, 1], ['off', 1, 1]], rf: '5 x 5', j: '1' },
        { L: [['off', 3, 1], ['off', 3, 1], ['off', 3, 1], ['off', 3, 1], ['off', 3, 1]], err: 1 },
      ]) {
        for (let i = 0; i < 5; i++) { await setF(w, `t${i + 1}`, c.L[i][0]); await setF(w, `k${i + 1}`, c.L[i][1]); await setF(w, `s${i + 1}`, c.L[i][2]); }
        await clean('receptive'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'receptive err');
        else { const t = await vis(w.locator('output')); assert.ok(t.includes(c.rf) && t.includes(`Final jump: ${c.j}`), t); }
      }
      await setF(w, 't1', 'conv'); await setF(w, 'k1', ''); await clean('receptive empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // iou
    {
      const w = p.locator('.widget[data-w="iou"]');
      for (const c of [
        { a: [1, 1, 7, 6], b: [4, 3, 10, 9], iou: '0.1579', inc: '16/75 = 0.2133' },
        { a: [0, 0, 8, 8], b: [4, 4, 12, 12], iou: '0.1429', inc: '25/137 = 0.1825' },
        { a: [0, 0, 4, 4], b: [4, 0, 8, 4], iou: '0', inc: '5/45 = 0.1111' },
        { a: [5, 1, 2, 6], b: [0, 0, 4, 4], err: 1 },
      ]) {
        const na = ['ax1', 'ay1', 'ax2', 'ay2'], nb = ['bx1', 'by1', 'bx2', 'by2'];
        for (let i = 0; i < 4; i++) { await setF(w, na[i], c.a[i]); await setF(w, nb[i], c.b[i]); }
        await clean('iou'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'iou err');
        else { const t = await vis(w.locator('output')); assert.ok(await w.locator('svg').count() === 1); assert.ok(t.includes(`IoU: ${c.iou}`), t); assert.ok(t.includes(`IoU = ${c.inc}`), t); }
      }
      await setF(w, 'ax1', ''); await clean('iou empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // attention
    {
      const w = p.locator('.widget[data-w="attention"]');
      for (const c of [
        { q: '1, 2', K: '1, 3; 1, 1; 3, 2', V: '3, 2; 1, 2; 2, 1', sc: 1, a: '0.4856, 0.0287, 0.4856', o: '[2.4569, 1.5144]' },
        { q: '1, 2', K: '1, 3; 1, 1; 3, 2', V: '3, 2; 1, 2; 2, 1', sc: 0, a: '0.4955, 0.0091, 0.4955', o: '[2.4864, 1.5045]' },
        { q: '2, -1, 0, 1', K: '1, 0, 2, 1; -1, 2, 0, 0', V: '4, 0; 0, 8', sc: 1, a: '0.9707, 0.0293', o: '[3.8828, 0.2345]' },
        { q: '1, 2', K: '1, 2, 3', V: '1, 2', sc: 1, err: 1 },
      ]) {
        await setF(w, 'q', c.q); await setF(w, 'K', c.K); await setF(w, 'V', c.V); await setF(w, 'sc', c.sc);
        await clean('attention'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'attention err');
        else { const t = await w.locator('output').innerText(); assert.ok(t.includes(c.a) && t.includes(c.o), t); }
      }
      await setF(w, 'q', ''); await clean('attention empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // recurrent
    {
      const w = p.locator('.widget[data-w="recurrent"]');
      for (const c of [
        { x: 6, h: 4, b: 1, r: 44, g: 132, l: 176 },
        { x: 12, h: 8, b: 0, r: 160, g: 480, l: 640 },
        { x: 20, h: 16, b: 1, r: 592, g: 1776, l: 2368 },
        { x: 0, h: 4, b: 1, err: 1 },
      ]) {
        await setF(w, 'x', c.x); await setF(w, 'h', c.h); await setF(w, 'b', c.b);
        await clean('recurrent'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'recurrent err');
        else { const t = await w.locator('output').innerText(); assert.ok(t.includes(inIN(c.r)) && t.includes(inIN(c.g)) && t.includes(inIN(c.l)), t); }
      }
      await setF(w, 'x', ''); await clean('recurrent empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // optimizer
    {
      const w = p.locator('.widget[data-w="optimizer"]');
      for (const c of [
        { theta: 1, grads: '0.4, 0.4, -0.2, 0.1', lr: 0.2, gamma: 0.9, v0: 0, sgd: '0.86', v: '0.1071', mom: '0.5641', adam: '0.3944' },
        { theta: 0.5, grads: '0.2', lr: 0.75, gamma: 0.8, v0: 0.7, sgd: '0.35', v: '0.71', mom: '-0.21', adam: '-0.25' },
        { theta: 1.2, grads: '-0.05', lr: 0.1, gamma: 0.9, v0: 0.3, sgd: '1.205', v: '0.265', mom: '0.935', adam: '1.3' },
        { theta: 1, grads: '0.5', lr: 0, gamma: 0.9, v0: 0, err: 1 },
      ]) {
        await setF(w, 'theta', c.theta); await setF(w, 'grads', c.grads); await setF(w, 'lr', c.lr); await setF(w, 'gamma', c.gamma); await setF(w, 'v0', c.v0);
        await clean('optimizer'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'optimizer err');
        else { const t = await w.locator('output').innerText(); assert.ok(t.includes(`SGD ${c.sgd}`) && t.includes(`Mom ${c.mom}`) && t.includes(`Adam ${c.adam}`) && t.includes(c.v), t); }
      }
      await setF(w, 'grads', ''); await clean('optimizer empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // vae
    {
      const w = p.locator('.widget[data-w="vae"]');
      for (const c of [
        { mode: 'sigma', mu: '0.4, -0.2', sc: '1.2, 0.6', eps: '0.5, -1', kl: '0.3285', z: '[1, -0.8]' },
        { mode: 'sigma', mu: '0, 0', sc: '1, 1', eps: '0.3, -0.7', kl: '0', z: '[0.3, -0.7]' },
        { mode: 'logvar', mu: '0, 1', sc: '0, -1.3862943611', eps: '1, 2', kl: '0.8181', z: '[1, 2]' },
        { mode: 'sigma', mu: '0', sc: '0', eps: '1', err: 1 },
      ]) {
        await setF(w, 'mode', c.mode); await setF(w, 'mu', c.mu); await setF(w, 'sc', c.sc); await setF(w, 'eps', c.eps);
        await clean('vae'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'vae err');
        else { const t = await w.locator('output').innerText(); assert.ok(t.includes(`Total KL: ${c.kl}`) && t.includes(c.z), t); }
      }
      await setF(w, 'mu', ''); await clean('vae empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // ddpm
    {
      const w = p.locator('.widget[data-w="ddpm"]');
      for (const c of [
        { betas: '0.05, 0.1, 0.2', x0: 1.5, eps: 0.5, eu: 0.2, ec: 1, g: 2.5, ab: '0.684', mf: '0.827', nf: '0.5621', xt: '1.5216', cfg: '2.2' },
        { betas: '0.36', x0: 2, eps: -1, eu: 0.5, ec: 1.5, g: 1, ab: '0.64', mf: '0.8', nf: '0.6', xt: '1', cfg: '1.5' },
        { betas: '0.1, 0.1', x0: 0, eps: 1, eu: -0.3, ec: 2, g: 0, ab: '0.81', mf: '0.9', nf: '0.4359', xt: '0.4359', cfg: '-0.3' },
        { betas: '0.1, 1', x0: 1, eps: 0, eu: 0, ec: 1, g: 1, err: 1 },
      ]) {
        await setF(w, 'betas', c.betas); await setF(w, 'x0', c.x0); await setF(w, 'eps', c.eps); await setF(w, 'eu', c.eu); await setF(w, 'ec', c.ec); await setF(w, 'g', c.g);
        await clean('ddpm'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'ddpm err');
        else { const t = await w.locator('output').innerText(); const bigs = await w.locator('output .big').allInnerTexts(); assert.ok(bigs[0] === c.xt && bigs[1] === c.cfg && t.includes(c.ab) && t.includes(c.mf) && t.includes(c.nf) && t.includes(`= ${c.cfg}`), t); }
      }
      await setF(w, 'betas', ''); await clean('ddpm empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }

    // infonce
    {
      const w = p.locator('.widget[data-w="infonce"]');
      for (const c of [
        { pos: 1.6, neg: '0.8, -0.2, 0.4', tau: 1, pr: '0.522', loss: '0.6501' },
        { pos: 2, neg: '1, 0', tau: 1, pr: '0.6652', loss: '0.4076' },
        { pos: 1, neg: '0.5, 0', tau: 0.2, pr: '0.9184', loss: '0.0851' },
        { pos: -5, neg: '5', tau: 0.01, pr: '0', loss: '1000' },
        { pos: 1, neg: '0', tau: 0, err: 1 },
      ]) {
        await setF(w, 'pos', c.pos); await setF(w, 'neg', c.neg); await setF(w, 'tau', c.tau);
        await clean('infonce'); nCases++;
        if (c.err) assert.ok(await w.locator('.w-err').count() > 0, 'infonce err');
        else { const t = await w.locator('output').innerText(); assert.ok(t.includes(`Positive probability: ${c.pr}`) && t.includes(`Loss: ${c.loss}`), t); }
      }
      await setF(w, 'pos', ''); await clean('infonce empty'); assert.ok(await w.locator('.w-err').count() > 0);
    }
    await p.locator('.widget[data-w="iou"]').screenshot({ path: shots + 'iou.png' });
    return [p, `10 widgets, ${nCases} cases + empty checks`];
  },
  async mock(size) {
    const p = await fresh(size); await go(p, 'practice.html?mode=sim'); await p.screenshot({ path: `${shots}builder-${size?.width || 1280}.png` }); await p.click('[data-act=start]'); assert.ok(await p.textContent('#clk')); let k = 0, want = 0, max = 0, types = new Set(), seen = [];
    for (;;) { await answer(p, q => { const ok = k++ % 3 !== 0 || q.a.L?.length === q.o?.length && !!q.o; /* no wrong option exists when every option is right */ max += q.m; if (ok) want += q.m; types.add(q.t === 'txt' ? 'num' : q.t); seen.push(q.id); return ok; }); if (k < 6) await p.screenshot({ path: `${shots}quiz-${size?.width || 1280}-${k}.png` }); if (!await p.$('[data-act=next]')) break; await p.click('[data-act=next]'); }
    assert.deepEqual([...types].sort(), ['mcq', 'msq', 'num']); assert.ok(await p.evaluate(ids => { const s = new Set(ids), gs = new Set(ids.map(i => BANK.byId[i].g).filter(Boolean)); return BANK.questions.every(q => !gs.has(q.g) || s.has(q.id)); }, seen), 'a group was split'); await p.reload(); await p.click('[data-act=resume]'); await p.click('.runbar [data-act=finish]');
    const got = parseFloat(await p.textContent('.score')); assert.ok(Math.abs(got - want) < .02, `score ${got}, expected ${want}`); await p.screenshot({ path: `${shots}result-${size?.width || 1280}.png` });
    assert.equal(await p.$$eval('.katex-error', x => x.length), 0); await p.click('.ask-btn'); assert.ok((await p.inputValue('#ask-prompt')).includes('Official answer')); await p.keyboard.press('Escape');
    await p.click('[data-act=retry]'); await answer(p, () => true); for (const c of await p.$$('[data-check]:not([data-skip])')) { const x = await p.$('[data-check]:not([data-skip])'); if (x) await x.click(); } assert.ok(await p.$('.verdict.ok')); assert.ok(!await p.$('.verdict.no'));
    await go(p, 'practice.html'); assert.ok(!(await p.$eval('[name=mode][value=fix]', e => e.disabled))); return [p, `${k} questions, ${got} of ${max}`];
  },
  async drill() {
    const p = await fresh(); await go(p, 'practice.html?topic=cnnsize'); await p.click('[data-act=start]'); const id = await p.$eval('.q', e => e.id.slice(2)); await answer(p, () => false); await p.click(`[data-check="${id}"]:not([data-skip])`); assert.ok(await p.$(`#q-${id} .verdict.no`)); await p.screenshot({ path: shots + 'drill.png', fullPage: true });
    await go(p, 'practice.html'); await p.click('label:has([name=mode][value=topic])'); for (const t of await p.$$eval('[name=topics]', x => x.map(e => e.value))) { await p.click('[data-act=none]'); await p.click(`label:has([name=topics][value=${t}])`); for (const m of [10, 25]) { await p.click(`label:has([name=marks][value="${m}"])`); assert.ok(await p.$('#pv [data-act=start]'), `${t} ${m}: nothing to practise`); } } await p.click('[data-act=none]'); assert.ok(await p.$('#pv .empty'));
    return [p, 'feedback, all topic drills'];
  },
  async paper() {
    const p = await fresh(); await go(p, 'practice.html'); await p.click('label:has([name=mode][value=paper])'); const n = await p.$$eval('#paper option', x => x.map(e => [e.value, e.textContent])); const etCount = await p.evaluate(() => BANK.papers.filter(x => x.exam === 'End term').length); assert.equal(n.length, etCount); for (const [v, t] of n) { await p.selectOption('#paper', v); assert.equal(parseFloat(await p.textContent('#pv .score')), parseFloat(t.match(/, ([\d.]+) marks/)[1]), v); }
    assert.ok(n.some(([, t]) => t.includes(', 100 marks,')), 'missing 100-mark paper'); assert.ok(n.some(([, t]) => t.includes(', 19 marks,')), 'missing 19-mark paper');
    await go(p, 'papers.html'); const tot = await p.$$eval('.item', x => x.length), bankTotal = await p.evaluate(() => BANK.questions.length); assert.equal(tot, bankTotal); for (const i of [0, 5, 11, 40]) { const d = (await p.$$('.item'))[i]; await d.$eval('summary', s => s.click()); await (await d.waitForSelector('[data-rev]')).click(); await d.waitForSelector('.sol'); }
    await p.selectOption('[name=topic]', 'cnnsize'); const c = await p.$$eval('.item', x => x.length), cnnCount = await p.evaluate(() => BANK.questions.filter(q => q.top === 'cnnsize').length); assert.equal(c, cnnCount); assert.ok(c > 5 && c < tot);
    assert.equal(await p.$$eval('.ttl .katex-error', x => x.length), 0, 'title katex-error');
    const t0 = await p.evaluate(() => performance.now()); await p.selectOption('[name=topic]', ''); const filterMs = await p.evaluate(t => performance.now() - t, t0);
    assert.ok(await p.$$eval('.ttl .katex', x => x.length) > 50, 'expected KaTeX in titles');
    await p.fill('[name=find]', 'beta'); const betaCount = await p.$$eval('.item', x => x.length); assert.ok(betaCount > 0, 'search for beta found nothing');
    await p.fill('[name=find]', 'zzzz'); assert.ok(await p.$('#list .empty')); return [p, `${n.length} papers, ${tot} questions listed, reset filter ${filterMs.toFixed(1)}ms, beta=${betaCount}`];
  },
  async pages(size) {
    const p = await fresh(size), w = size?.width || 1280; await go(p, 'index.html');
    if (!size) { await p.setViewportSize({ width: 1280, height: 800 }); const end = p.locator('.side a').last(), h = await end.getAttribute('href'); await end.click(); await p.waitForURL(u => u.href.endsWith(h)); await go(p, 'index.html'); } /* the last sidebar link can be reached */
    const links = [...new Set(await p.$$eval('.side a', a => a.map(x => x.getAttribute('href'))))]; let n = 0;
    for (const l of links) { await go(p, l); const o = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth); if (o > 1) assert.fail(`${l} scrolls sideways by ${o}px at ${w}: ` + await p.evaluate(() => { const bad = [...document.querySelectorAll('main *')].filter(e => e.getBoundingClientRect().right > innerWidth + 1); return bad.slice(0, 6).map(e => e.tagName + '.' + (e.className.baseVal ?? e.className) + ' ' + e.textContent.slice(0, 60)).join(' | '); })); assert.ok(await p.$('h1'), l); for (const d of await p.$$('details > summary.btn')) await d.click(); await p.waitForTimeout(150); assert.ok(await p.evaluate(() => [...document.images].filter(i => i.complete && !i.naturalWidth).length) === 0, l + ' broken image'); assert.equal(await p.evaluate(() => /\bNaN\b(?! *\))|undefined(?! at)/.test([...document.querySelectorAll('.widget, .q')].map(x => x.innerText).join(' '))), false, l + ' shows NaN'); for (const f of await p.$$('.widget input[type=number]')) { await f.fill('3'); } if (await p.$('.widget')) assert.ok(await p.$eval('.widget', x => x.innerText.length > 40), l); await p.screenshot({ path: `${shots}${l.replace('.html', '')}-${w}.png`, fullPage: true }); n++; }
    return [p, `${n} pages at ${w}px`];
  },
  async ask() { /* lesson button, selected text and mistakes; the link that would open is captured, not opened */
    const p = await fresh(); await p.addInitScript(() => { window.open = u => { window.__u = u; }; Object.defineProperty(navigator, 'clipboard', { value: { writeText: async t => { window.__c = t; } } }); });
    await go(p, 'learn-cnnsize.html'); await p.click('.h2row:nth-of-type(1) .ask-btn, .h2row .ask-btn'); assert.ok((await p.inputValue('#ask-prompt')).includes('<material>')); await p.click('label:has([name=ask-provider][value=claude])'); await p.click('.ask-go');
    const sent = await p.evaluate(() => window.__u || window.__c); assert.ok(sent && decodeURIComponent(sent.replace(/%(?![0-9A-F]{2})/g, '%25')).toLowerCase().includes('output')); await p.reload();
    await p.evaluate(() => { const r = document.createRange(); r.selectNodeContents(document.querySelector('article p')); getSelection().removeAllRanges(); getSelection().addRange(r); }); await p.click('.ask-pop'); assert.ok((await p.inputValue('#ask-prompt')).includes('selected text')); assert.ok(await p.$eval('[name=ask-provider][value=claude]', e => e.checked), 'choice remembered'); await p.keyboard.press('Escape');
    await go(p, 'practice.html?mode=sim'); await p.click('[data-act=start]'); for (;;) { await answer(p, () => false); if (!await p.$('[data-act=next]')) break; await p.click('[data-act=next]'); } await p.click('.runbar [data-act=finish]'); await p.click('[data-act=coach]'); const m = await p.inputValue('#ask-prompt'); assert.ok(m.includes('My mistakes') && m.includes('Mine: ')); await p.click('.ask-go'); await p.waitForTimeout(200); const long = await p.evaluate(() => window.__c); assert.ok(long ? long === m : (await p.evaluate(() => window.__u)).includes('claude.ai'));
    /* the held paper joins the pool once one of its questions has been attempted */
    await go(p, 'practice.html'); const n = async seen => { await p.evaluate(s => { const k = 'computer-vision-endterm.v1', v = JSON.parse(localStorage.getItem(k)); const id = BANK.questions.find(q => q.p === BANK.held).id; if (s) v.q[id] = { n: 1, ok: 1, last: 1, t: 1 }; else delete v.q[id]; v.settings = null; v.quiz = null; localStorage.setItem(k, JSON.stringify(v)); }, seen); let hit = 0; await go(p, 'practice.html?mode=sim'); for (let i = 0; i < 8 && !hit; i++) { await go(p, 'practice.html?mode=sim'); await p.click('[data-act=start]'); hit = await p.evaluate(() => JSON.parse(localStorage.getItem('computer-vision-endterm.v1')).quiz && JSON.stringify(JSON.parse(localStorage.getItem('computer-vision-endterm.v1')).quiz).match(/\d{12,}/g).some(i => BANK.byId[i]?.p === BANK.held) ? 1 : 0); } return hit; };
    assert.equal(await n(false), 0, 'held paper leaked'); assert.equal(await n(true), 1, 'held paper never unlocks'); return [p, 'lesson, selection, mistakes; held paper unlocks only after an attempt'];
  },
  async cards() { /* every question and solution, drawn at phone width: no maths errors, nothing wider than the screen */
    const p = await fresh({ width: 390, height: 844 }); await go(p, 'papers.html');
    const r = await p.evaluate(() => { const m = document.querySelector('main'), bad = []; for (const q of BANK.questions) { const d = document.createElement('div'); d.innerHTML = (q.g ? QCard.shared(q.g) : '') + QCard.html(q, { label: 'Q', reveal: true, answer: null }); m.append(d); if (d.querySelector('.katex-error')) bad.push(q.id + ' maths error'); if (q.alt?.L) for (const [l] of q.o) { const a = q.a.L.includes(l), b = q.alt.L.includes(l), w = d.querySelector(`input[value="${l}"]`).closest('.opt').querySelector('.why').textContent; if (a !== b && !w.startsWith(a ? 'Official key only. ' : 'Our working only. ')) bad.push(q.id + l + ' disputed label'); } for (const w of d.querySelectorAll('.opt.right .why')) if (/^[^.]+\. (Wrong|Incorrect|Right|Correct)\b/.test(w.textContent)) bad.push(q.id + ' contradicts itself: ' + w.textContent.slice(0, 50)); if (d.scrollWidth > d.clientWidth + 1) bad.push(`${q.id} ${q.p} Q${q.n} too wide by ${d.scrollWidth - d.clientWidth}`); if (/undefined|\bNaN\b/.test(d.querySelector('.q-head').innerText)) bad.push(q.id + ' header'); d.remove(); } return [BANK.questions.length, bad]; });
    assert.deepEqual(r[1], []); return [p, `${r[0]} questions with solutions at 390px`];
  },
  async phone() { const a = await S.mock({ width: 390, height: 844 }); assert.deepEqual(a[0].errs, []); const x = await S.pages({ width: 390, height: 844 }); await go(x[0], 'index.html'); await x[0].click('#menu'); await x[0].click('.side a[href="practice.html"]'); assert.ok(await x[0].$('#pv')); return [x[0], a[1] + '; ' + x[1]]; },
  async math() { /* walk visible text nodes outside KaTeX/code on every page, widgets (default + changed), all drawn cards, and papers.html title widths at 390px */
    const p = await fresh({ width: 1280, height: 850 });
    const scanFn = rootSel => {
      const SKIP = '.katex, code, pre, script, style, svg, textarea, option, noscript';
      const RE = [
        ['dollar', /\$/],
        ['cmd', /\\[a-zA-Z]{2,}/],
        ['sub', /\b[a-zA-Z]+_[a-zA-Z0-9]+\b/],
        ['sup', /[a-zA-Z0-9)\]]\^[a-zA-Z0-9({-]/],
        ['greek', /[\u0370-\u03FF]/],
        ['scripts', /[\u00B2\u00B3\u00B9\u2070-\u209F\u00BC-\u00BE\u2150-\u215E\u221A]/],
        ['bold', /\*\*/],
        ['mul', /\d\s?[x×*]\s?\d/],
        ['sym', /[×≤≥≈→−√∑±]/],
        ['eq', /\b[a-zA-Z]{1,2}\s*[=<>]\s*-?\d/]
      ];
      // Tiny justified allow-list (empty: no false positives needed yet).
      const ALLOW = [];
      const root = rootSel ? document.querySelector(rootSel) : document.body;
      if (!root) return [];
      const hits = [], tw = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let node;
      while ((node = tw.nextNode())) {
        const el = node.parentElement;
        if (!el || el.closest(SKIP)) continue;
        const cs = getComputedStyle(el);
        if (cs.display === 'none' || cs.visibility === 'hidden' || el.closest('[hidden]')) continue;
        const t = node.nodeValue;
        if (!t || !t.trim() || ALLOW.some(a => a.test(t.trim()))) continue;
        const why = [];
        for (const [k, re] of RE) { const m = t.match(re); if (m) why.push(`${k}:${m[0]}`); }
        if (why.length) hits.push({ why, tag: el.tagName.toLowerCase() + (el.className ? '.' + String(el.className).trim().replace(/\s+/g, '.') : ''), text: t.trim().slice(0, 120) });
      }
      return hits;
    };
    const pages = fs.readdirSync('_site').filter(f => f.endsWith('.html')).sort();
    const found = [];
    for (const f of pages) {
      await go(p, f);
      if (f !== 'papers.html') await p.evaluate(() => document.querySelectorAll('details').forEach(d => d.open = true));
      for (const h of await p.evaluate(scanFn, null)) found.push(`[${f}] (${h.why.join(',')}) <${h.tag}> ${h.text}`);
      if (f === 'playground.html') {
        const wids = await p.$$eval('.widget[data-w]', els => els.map(e => e.dataset.w));
        for (const wn of wids) {
          const sel = `.widget[data-w="${wn}"]`;
          const info = await p.evaluate(s => {
            const inp = document.querySelector(s)?.querySelector('input[type=number]:not(:disabled), input[type=range]:not(:disabled), select:not(:disabled), input[type=text]:not(:disabled)');
            if (!inp) return null;
            return { tag: inp.tagName, type: inp.type, name: inp.name, val: inp.value, min: inp.min, max: inp.max, step: inp.step, opts: inp.tagName === 'SELECT' ? [...inp.options].map(o => o.value) : null };
          }, sel);
          if (!info) continue;
          const loc = p.locator(`${sel} [name="${info.name}"]`);
          if (info.tag === 'SELECT' && info.opts.length > 1) await loc.selectOption(info.opts.find(v => v !== info.val));
          else if (info.type === 'number' || info.type === 'range') {
            const cur = Number(info.val), step = Number(info.step) || 1;
            const max = info.max !== '' ? Number(info.max) : Infinity, min = info.min !== '' ? Number(info.min) : -Infinity;
            await loc.fill(String(cur + step <= max ? cur + step : cur - step >= min ? cur - step : cur));
          } else await loc.fill(info.val + ', 1');
          for (const h of await p.evaluate(scanFn, sel)) found.push(`[${f}#${wn}:changed] (${h.why.join(',')}) <${h.tag}> ${h.text}`);
        }
      }
    }
    await go(p, 'papers.html');
    const qHits = await p.evaluate(() => {
      const m = document.querySelector('main'), out = [];
      const list = document.getElementById('list'); if (list) list.hidden = true;
      const SKIP = '.katex, code, pre, script, style, svg, textarea, option, noscript';
      const RE = [['dollar', /\$/], ['cmd', /\\[a-zA-Z]{2,}/], ['sub', /\b[a-zA-Z]+_[a-zA-Z0-9]+\b/], ['sup', /[a-zA-Z0-9)\]]\^[a-zA-Z0-9({-]/], ['greek', /[\u0370-\u03FF]/], ['scripts', /[\u00B2\u00B3\u00B9\u2070-\u209F\u00BC-\u00BE\u2150-\u215E\u221A]/], ['bold', /\*\*/], ['mul', /\d\s?[x×*]\s?\d/], ['sym', /[×≤≥≈→−√∑±]/], ['eq', /\b[a-zA-Z]{1,2}\s*[=<>]\s*-?\d/]];
      for (const q of BANK.questions) {
        const d = document.createElement('div');
        d.innerHTML = (q.g ? QCard.shared(q.g) : '') + QCard.html(q, { label: 'Q', reveal: true, answer: null });
        m.append(d);
        const tw = document.createTreeWalker(d, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = tw.nextNode())) {
          const el = node.parentElement; if (!el || el.closest(SKIP)) continue;
          const t = node.nodeValue; if (!t || !t.trim()) continue;
          const why = []; for (const [k, re] of RE) { const mm = t.match(re); if (mm) why.push(`${k}:${mm[0]}`); }
          if (why.length) out.push(`[Q ${q.id} ${q.p} Q${q.n}] (${why.join(',')}) <${el.tagName.toLowerCase()}> ${t.trim().slice(0, 120)}`);
        }
        d.remove();
      }
      if (list) list.hidden = false;
      return out;
    });
    found.push(...qHits);
    await p.setViewportSize({ width: 390, height: 844 });
    await go(p, 'papers.html');
    const over = await p.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    assert.ok(over <= 1, `papers.html overflows by ${over}px at 390px`);
    const badTtl = await p.evaluate(() => [...document.querySelectorAll('.ttl')].filter(el => el.scrollWidth > el.clientWidth + 1).map(el => `${el.closest('.item')?.dataset?.id}: ${el.scrollWidth}>${el.clientWidth} "${el.textContent.replace(/\s+/g, ' ').trim().slice(0, 60)}"`));
    assert.deepEqual(badTtl, [], `titles wider than box at 390px: ${badTtl.join('; ')}`);
    if (found.length) {
      console.log(`MATH_HITS (${found.length}):\n` + found.join('\n'));
      assert.fail(`${found.length} plain/stripped maths text hits found`);
    }
    return [p, `${pages.length} pages + widgets + all bank cards clean`];
  }
};
let bad = 0; await Promise.all((only ? [only] : Object.keys(S)).map(async k => { try { const [p, m] = await S[k](); assert.deepEqual(p.errs, []); console.log('PASS', k, m); } catch (e) { bad = 1; console.log('FAIL', k, String(e.stack).slice(0, 900), last?.errs); } })); await b.close(); process.exit(bad);
