// UI smoke test: drives every tab's handlers through the simulated document and fails on any exception or alert.
'use strict';
const path = require('path');
const assert = require('assert');
const { loadPage } = require('./load_page.cjs');
const page = loadPage(path.join(__dirname, '..', '..', 'app', 'priorlab.html'));
const $ = id => page.document.getElementById(id);
let failures = 0;
function step(name, fn) { try { fn(); assert.deepStrictEqual(page.__alerts, [], 'alerts: ' + page.__alerts.join(' | ')); console.log('ok   ' + name); } catch (e) { failures++; console.log('FAIL ' + name + ': ' + (e.stack || e.message).split('\n').slice(0, 3).join(' ')); } page.__alerts.length = 0; }

step('default quantiles are valid', () => assert.match($('quantileValidation').innerHTML, /Valid/));
step('fit tab', () => { page.switchTab('fit'); assert.ok(page.appState.fittedDistributions.length >= 2); assert.match($('feedbackTables').innerHTML, /Fitted quantiles/); });
step('preview tab', () => { page.switchTab('preview'); assert.ok($('posteriorSummary').innerHTML.length > 0); });
for (const ex of ['treatment_effect', 'heterogeneity', 'baseline_risk']) {
  step('example ' + ex, () => {
    page.loadExample(ex);
    page.switchTab('fit');
    assert.ok(page.appState.bestFit, 'best fit');
    page.switchTab('export');
    assert.match(page.appState.lastExport.r, /prior_density <- function\(x\)/);
    if (page.appState.experts.length >= 2) {
      page.updateAggregation();
      assert.ok(page.appState.aggregated && page.appState.aggregated.quantiles.length === 5);
      page.switchTab('advanced');
    }
  });
}
step('log pool and forced family', () => {
  page.loadExample('baseline_risk');
  $('aggMethod').value = 'log'; page.updateAggregation(); assert.ok(page.appState.aggregated.pdf.length > 10);
  $('aggMethod').value = 'linear'; $('aggDist').value = 'beta'; page.updateAggregation(); assert.strictEqual(page.appState.aggregated.dist, 'beta');
  $('aggDist').value = 'best';
});
step('pool with family not fitted is refused with a message', () => {
  page.loadExample('treatment_effect');
  $('aggDist').value = 'gamma'; page.updateAggregation();
  assert.strictEqual(page.appState.aggregated, null); assert.match($('aggSummary').innerHTML, /not fitted/);
  $('aggDist').value = 'best';
});
step('weights all zero are refused', () => {
  page.loadExample('baseline_risk');
  page.updateExpertWeight(0, '0'); page.updateExpertWeight(1, '0');
  assert.strictEqual(page.appState.aggregated, null); assert.match($('aggSummary').innerHTML, /non-negative/);
});
step('roulette', () => {
  $('elicitMethod').value = 'roulette'; $('rouletteMin').value = '0'; $('rouletteMax').value = '100'; $('rouletteBins').value = '10';
  page.toggleElicitMethod(); page.rebuildRoulette();
  page.appState.rouletteChips = [1, 2, 3, 4, 5, 4, 3, 2, 1, 0];
  page.onQuantileChange();
  const q = page.getQuantiles();
  $('elicitMethod').value = 'quantile';
  assert.strictEqual(JSON.stringify(q.vals), JSON.stringify([10, 20, 30, 40, 50, 60, 70, 80]));
  $('elicitMethod').value = 'roulette';
  page.switchTab('fit'); assert.ok(page.appState.bestFit);
  $('elicitMethod').value = 'quantile'; page.toggleElicitMethod();
});
step('trailing text in a number is rejected', () => {
  $('qMedian').value = '.4oops'; page.onQuantileChange();
  assert.match($('quantileValidation').innerHTML, /finite numbers/);
  $('qMedian').value = '-0.2'; page.onQuantileChange();
});
step('sha256 matches a known vector', () => assert.strictEqual(page.sha256Hex('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'));
console.log(failures ? failures + ' failure(s)' : 'all passed');
process.exitCode = failures ? 1 : 0;
