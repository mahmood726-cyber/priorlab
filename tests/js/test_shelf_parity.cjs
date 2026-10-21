// SHELF parity regression test for app/priorlab.html.  Run: node tests/js/test_shelf_parity.cjs
// Reference values: SHELF 1.13.0 on R 4.6.0, from the package's own examples (?fitdist, ?plinearpool):
//   fitdist(vals = c(20, 30, 50), probs = c(.25, .5, .75), lower = 0)
//   fitdist(vals = matrix(c(30,40,50,20,25,35),3,2), probs = c(.25,.5,.75), lower = 0, upper = 100); qlinearpool(fit, c(.05,.5,.95))
'use strict';
const path = require('path');
const assert = require('assert');
const { loadPage } = require('./load_page.cjs');
const page = loadPage(path.join(__dirname, '..', '..', 'app', 'priorlab.html'));
const rel = (a, b) => Math.abs(a - b) / Math.max(1, Math.abs(b));
let failures = 0;
function check(name, fn) { try { fn(); console.log('ok   ' + name); } catch (e) { failures++; console.log('FAIL ' + name + ': ' + e.message); } }

check('engine exposes shelfFitdist', () => assert.strictEqual(typeof page.shelfFitdist, 'function'));
check('?fitdist example: normal, t, gamma, lognormal parameters and best fit', () => {
  const fit = page.shelfFitdist([20, 30, 50], [0.25, 0.5, 0.75], 0, Infinity, 3);
  assert.ok(fit.ok, fit.error);
  const want = { normal: [32.86316849722701, 23.031352147335678], t: [32.57106835652279, 20.225525620956738],
                 gamma: [2.35520408011112, 0.06446470479135209], lognormal: [3.430736982093475, 0.6819691728466469] };
  for (const f in want) want[f].forEach((v, i) => assert.ok(rel(fit.families[f].params[i], v) <= 1e-6, f + '[' + i + '] ' + fit.families[f].params[i] + ' vs ' + v));
  assert.ok(rel(fit.families.gamma.ssq, 0.0014110166390460083) <= 1e-6, 'gamma ssq');
  assert.strictEqual(fit.families.beta.fitted, false);
  assert.strictEqual(fit.best, 'logt');
});
check('?plinearpool example: qlinearpool(fit, c(.05,.5,.95)) with best fits', () => {
  const e1 = page.shelfFitdist([30, 40, 50], [0.25, 0.5, 0.75], 0, 100, 3);
  const e2 = page.shelfFitdist([20, 25, 35], [0.25, 0.5, 0.75], 0, 100, 3);
  const experts = [e1, e2].map(f => page.shelfExpert(f, f.best));
  assert.deepStrictEqual(experts.map(e => e.family), ['normal', 'logt']);
  const q = page.shelfQlinearpool(experts, [0.05, 0.5, 0.95], [1, 1]);
  [12.255688997763416, 32.07108055654255, 63.777157526070546].forEach((v, i) => assert.ok(rel(q[i], v) <= 1e-6, 'q' + i + ' ' + q[i] + ' vs ' + v));
});
check('refuses inputs SHELF refuses (descending probabilities)', () => {
  const fit = page.shelfFitdist([1, 2, 3], [0.75, 0.5, 0.25], -Infinity, Infinity, 3);
  assert.strictEqual(fit.ok, false);
});
check('pooled density is Inf (not NaN) where one expert density is infinite', () => {
  // SHELF: an expert Beta(0.8, 0.8) on [0, 1] has density Inf at 0; the weighted sum with a finite density is Inf.
  const a = { family: 'beta', params: [0.8, 0.8], lower: 0, upper: 1, tdf: 3 };
  const b = { family: 'beta', params: [30, 70], lower: 0, upper: 1, tdf: 3 };
  const d = page.shelfDlinearpool([a, b], [0, 0.5], [1, 1]);
  assert.strictEqual(d[0], Infinity);
  assert.ok(isFinite(d[1]));
});
check('page loads no external script (works offline)', () => {
  const html = require('fs').readFileSync(path.join(__dirname, '..', '..', 'app', 'priorlab.html'), 'utf8');
  assert.ok(!/<script[^>]+src=/i.test(html), 'external <script src> present');
});
console.log(failures ? failures + ' failure(s)' : 'all passed');
process.exitCode = failures ? 1 : 0;
