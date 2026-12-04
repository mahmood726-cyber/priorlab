// node tests/js/test_advanced_theta.cjs [page]
// Requirement: the Advanced tab (Run Sensitivity, Score Experts) uses the observed effect and SE exactly as
// entered in the Prior-Posterior Preview tab. An observed theta of 0 (a null effect) is a valid value and must be
// used as 0; a blank or non-numeric theta, or an SE that is blank, non-numeric or <= 0, is refused with a message
// and nothing is drawn. Before this test `parseFloat(x) || 0.5` turned theta = 0 into 0.5 (and SE 0 / blank into
// 0.2) without saying so: the sweep printed "theta=0.5" and scoring evaluated CRPS and log score at 0.5
// (bug hunt row N9, 4 Dec 2026).
'use strict';
const path = require('path');
const assert = require('assert');
const { loadPage } = require('./load_page.cjs');
const pagePath = path.resolve(process.argv[2] || path.join(__dirname, '..', '..', 'app', 'priorlab.html'));
const page = loadPage(pagePath);
const $ = id => page.document.getElementById(id);
const plots = [];
page.Plotly = { newPlot: (id, traces, layout) => plots.push({ id, traces, layout }), react() {}, purge() {}, relayout() {} };

// An example with >= 2 experts, fitted, so both Sensitivity (fitted Normal) and Scoring (experts) can run.
let ex = null;
for (const key of ['treatment_effect', 'heterogeneity', 'baseline_risk']) {
  page.loadExample(key); page.switchTab('fit');
  if (page.appState.experts.length >= 2) { ex = key; break; }
}
assert.ok(ex, 'no example with >= 2 experts');
page.__alerts.length = 0;
const normal = page.appState.fittedDistributions.filter(f => f.key === 'normal')[0];
assert.ok(normal && isFinite(normal.params.mu) && normal.params.sigma > 0, 'fitted Normal');

let passed = 0, total = 0;
function test(name, fn) {
  total++; plots.length = 0; page.__alerts.length = 0;
  try { fn(); passed++; console.log('PASS ' + name); } catch (e) { console.log('FAIL ' + name + ': ' + e.message); }
}
function sweepExpected(theta, se) {
  const mu0 = normal.params.mu, s0 = normal.params.sigma, n = 30, out = [];
  const pp = 1 / (s0 * s0), pd = 1 / (se * se);
  for (let i = 0; i < n; i++) { const m = mu0 - 2 * s0 + i * (4 * s0) / (n - 1); out.push((pp * m + pd * theta) / (pp + pd)); }
  return out;
}

test('sensitivity: theta = 0 is used as 0 (posterior means = conjugate update with theta = 0)', () => {
  $('dataTheta').value = '0'; $('dataSE').value = '0.2';
  page.runAdvancedSensitivity();
  assert.deepStrictEqual(page.__alerts, [], 'unexpected alert');
  const p = plots.filter(x => x.id === 'advSensitivityChart')[0]; assert.ok(p, 'no sensitivity chart drawn');
  const got = p.traces[2].y, exp = sweepExpected(0, 0.2);
  got.forEach((v, i) => assert.ok(Math.abs(v - exp[i]) < 1e-12, `point ${i}: page ${v} vs theta=0 update ${exp[i]}`));
  assert.match($('advSensitivitySummary').innerHTML, /theta=0, SE=0\.2/);
});
test('scoring: theta = 0 is used as 0 (CRPS and log score at 0)', () => {
  $('dataTheta').value = '0';
  page.runAdvancedScoring();
  assert.deepStrictEqual(page.__alerts, [], 'unexpected alert');
  const p = plots.filter(x => x.id === 'advScoringChart')[0]; assert.ok(p, 'no scoring chart drawn');
  assert.match(p.layout.title.text, /theta=0\)/);
  page.appState.experts.forEach((e, i) => {
    const crps = +page.computeCRPS(e.bestFit.pdf, e.bestFit.grid, 0).toFixed(4);
    const logS = +page.computeLogScore(e.bestFit.pdf, e.bestFit.grid, 0).toFixed(4);
    assert.strictEqual(p.traces[0].y[i], crps, 'CRPS of expert ' + i);
    assert.strictEqual(p.traces[1].y[i], -logS, '-log score of expert ' + i);
  });
});
test('sensitivity: negative theta (-0.3) used as entered (control)', () => {
  $('dataTheta').value = '-0.3'; $('dataSE').value = '0.15';
  page.runAdvancedSensitivity();
  const p = plots.filter(x => x.id === 'advSensitivityChart')[0]; assert.ok(p, 'no chart');
  const exp = sweepExpected(-0.3, 0.15); p.traces[2].y.forEach((v, i) => assert.ok(Math.abs(v - exp[i]) < 1e-12, 'point ' + i));
});
test('sensitivity: default inputs (theta 0.5, SE 0.2) unchanged (control)', () => {
  $('dataTheta').value = '0.5'; $('dataSE').value = '0.2';
  page.runAdvancedSensitivity();
  const p = plots.filter(x => x.id === 'advSensitivityChart')[0]; assert.ok(p, 'no chart');
  const exp = sweepExpected(0.5, 0.2); p.traces[2].y.forEach((v, i) => assert.ok(Math.abs(v - exp[i]) < 1e-12, 'point ' + i));
});
const refusals = [
  ['sensitivity', 'blank theta', '', '0.2', /theta/i],
  ['sensitivity', 'non-numeric theta', 'abc', '0.2', /theta/i],
  ['sensitivity', 'blank SE', '0.1', '', /standard error/i],
  ['sensitivity', 'SE = 0', '0.1', '0', /standard error/i],
  ['sensitivity', 'negative SE', '0.1', '-0.2', /standard error/i],
  ['scoring', 'blank theta', '', '0.2', /theta/i],
  ['scoring', 'non-numeric theta', '0.5x', '0.2', /theta/i],
];
for (const [which, what, th, se, re] of refusals) {
  test(`${which}: ${what} is refused with a message and nothing is drawn`, () => {
    $('dataTheta').value = th; $('dataSE').value = se;
    if (which === 'sensitivity') page.runAdvancedSensitivity(); else page.runAdvancedScoring();
    assert.strictEqual(page.__alerts.length, 1, 'expected one refusal message, got ' + JSON.stringify(page.__alerts));
    assert.match(page.__alerts[0], re);
    assert.strictEqual(plots.length, 0, 'a chart was drawn from a substituted value');
  });
}
$('dataTheta').value = '0.5'; $('dataSE').value = '0.2';
console.log(`${passed}/${total} passed (example ${ex})`);
process.exit(passed === total ? 0 : 1);
