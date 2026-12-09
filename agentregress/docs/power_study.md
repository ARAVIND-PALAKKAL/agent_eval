# Planted-regression study

Baseline pass rate 88.1%, 16 scenarios, margin 5 points, one-sided alpha 0.05, 400 mock experiments per cell. Cells show the share of experiments ending in **FAIL / INCONCLUSIVE / PASS**.

A drop smaller than the margin is *acceptable*, so FAIL there is a false alarm; a drop larger than the margin is a real regression, so PASS there is a miss.

| planted regression | true drop | n=5 | n=10 | n=20 | n=40 | n=80 |
|---|---:|---:|---:|---:|---:|---:|
| identical agent | 0.0 pts | 0% / 74% / 26% | 0% / 56% / 44% | 0% / 35% / 65% | 0% / 15% / 85% | 0% / 2% / 98% |
| severity_drift x0.15 | -1.9 pts | 0% / 88% / 11% | 0% / 72% / 28% | 0% / 64% / 36% | 0% / 53% / 47% | 0% / 26% / 74% |
| severity_drift x0.35 | -4.3 pts | 1% / 92% / 6% | 2% / 91% / 7% | 2% / 86% / 11% | 2% / 90% / 8% | 1% / 84% / 15% |
| severity_drift x1.0 | -11.2 pts | 16% / 83% / 0% | 40% / 60% / 0% | 62% / 38% / 0% | 93% / 7% / 0% | 100% / 0% / 0% |
| dropped_verification x0.25 | -9.6 pts | 12% / 87% / 1% | 23% / 76% / 1% | 45% / 55% / 0% | 70% / 30% / 0% | 90% / 10% / 0% |
| dropped_verification x1.0 | -37.7 pts | 100% / 0% / 0% | 100% / 0% / 0% | 100% / 0% / 0% | 100% / 0% / 0% | 100% / 0% / 0% |

n = runs per scenario, per version.

## Compared with a naive single-run gate

One run per scenario, fail if the candidate is worse. Same mock experiments.

| planted regression | true drop | fails if any scenario newly fails | fails if fewer scenarios pass |
|---|---:|---:|---:|
| identical agent | 0.0 pts | 82% | 38% |
| severity_drift x0.15 | -1.9 pts | 90% | 51% |
| severity_drift x0.35 | -4.3 pts | 91% | 51% |
| severity_drift x1.0 | -11.2 pts | 97% | 73% |
| dropped_verification x0.25 | -9.6 pts | 98% | 67% |
| dropped_verification x1.0 | -37.7 pts | 100% | 99% |

## Does the Binomial shortcut match the real simulator?

The grid above draws per-scenario counts from Binomial(n, p). A subset was re-run with the real simulator end to end. z is a two-proportion test on the FAIL share (simulator trials vs 400 shortcut trials); |z| above about 2 would mean the shortcut is not equivalent.

| configuration | n | trials | simulator FAIL/INC/PASS | shortcut FAIL/INC/PASS | z |
|---|---:|---:|---|---|---:|
| identical agent | 10 | 250 | 0% / 60% / 40% | 0% / 56% / 44% | +0.0 |
| severity_drift x1.0 | 10 | 250 | 38% / 62% / 0% | 40% / 60% / 0% | -0.5 |
