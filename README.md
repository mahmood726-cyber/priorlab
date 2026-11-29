# PriorLab - Interactive Bayesian Prior Elicitation Studio

A browser-based interactive tool for Bayesian prior elicitation using SHELF (Sheffield Elicitation Framework) methods.

## Quick Start

### Browser App (no installation needed)
Open `app/priorlab.html` in any modern browser. No server, no network: the page loads no external scripts.

The browser app fits distributions as SHELF's `fitdist()` does (SHELF 1.13.0): each family's parameters minimise the sum of
squared differences between fitted and elicited probabilities, using a port of R's `optim()` Nelder-Mead from SHELF's
starting values; feedback quantiles/probabilities and the linear pool (`plinearpool`, `qlinearpool`) follow SHELF.
Families: normal, Student-t, gamma, log-normal, log Student-t, beta and the three mirror families (SHELF's skew-normal and
histogram fits are not offered). Regression tests: `node tests/js/test_shelf_parity.cjs`, `node tests/js/test_ui_smoke.cjs`.
The Python engine below still uses the earlier method-of-moments fitting.

### Python Engine
```bash
pip install -e .
python -c "from priorlab.pipeline import run_priorlab; from priorlab.models import ElicitedQuantiles; \
  q = ElicitedQuantiles(-0.8, -0.4, -0.2, 0.0, 0.3); \
  r = run_priorlab([q], ['Expert 1']); print(r.export_json)"
```

### Run Tests
```bash
python -m pytest tests/ -v
```

## Features

- **SHELF Methods**: Quantile elicitation and roulette (chip placement) method
- **9 Distribution Families (browser)**: as SHELF fitdist, with lower/upper limits and Student-t degrees of freedom
- **Fitting (browser)**: least squares on elicited probabilities, best fit = smallest sum of squares (as SHELF)
- **Fitting (Python engine)**: method-of-moments with KS distance ranking (6 families incl. Half-Cauchy)
- **Multi-Expert Aggregation**: Linear pool (SHELF plinearpool/qlinearpool) and logarithmic pool (geometric mean)
- **Prior-Posterior Preview**: Conjugate Normal-Normal update and numerical grid posterior
- **Export**: JSON, R code, Python code, TruthCert provenance bundle
- **3 Built-in Examples**: Treatment effect (log OR), heterogeneity (tau-squared), baseline risk
- **Dark Mode**: Full dark mode support with WCAG AA contrast
- **Accessibility**: ARIA roles, keyboard navigation, screen reader support

## Browser App Tabs

1. **Elicitation**: Enter quantiles or place chips via roulette method, live density preview
2. **Distribution Fit**: Compare 6 fitted distributions with KS distance and AIC
3. **Prior-Posterior Preview**: See how prior updates with hypothetical data
4. **Multi-Expert**: Add multiple experts, adjust weights, aggregate priors
5. **Export**: Download JSON, copy R/Python code, TruthCert bundle

## Compatibility

The exported JSON format is compatible with:
- [BayesianMA](../BayesianMA/) browser tool (import as informative prior)
- R packages: bayesmeta, brms, rstanarm
- Python: scipy.stats, PyMC, Stan

## Validation

- Python engine validated with scipy.stats against known distributions
- KS distance < 0.02 for quantiles generated from known distributions
- Conjugate posterior matches analytical Normal-Normal formula
- 145 pytest tests covering all modules

## License

MIT License. See LICENSE file.
