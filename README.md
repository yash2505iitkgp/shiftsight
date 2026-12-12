# ShiftSight

[Run the live demo](https://yash2505iitkgp.github.io/portfolio-lab/shiftsight.html). This repository contains the editable source, fixtures and tests for this project.

A reproducible visual-inspection lab for synthetic machined parts. The project asks how well a simple model transfers across changes in brightness, lighting, noise and brushing. It does **not** claim to detect defects on real manufactured parts.

**Try it:** open `dist/ShiftSight-Demo.html` in any modern browser. It works offline and runs inference on the six included held-out specimens. Pick a part, inspect the ground truth and change the review threshold. The test metrics stay locked to the original validation threshold.

## Reproduce

Use Python 3.11+ and Node.js 18+ (Node is only for demo tests):

```sh
python -m venv .venv
# Activate the environment for your shell, then:
python -m pip install -r requirements.txt
python shiftsight.py
python -m unittest discover -s tests -v
node tests/demo.cjs
```

`shiftsight.py` builds the test report and the self-contained HTML, including saved model parameters, generated thumbnails and exact grayscale pixels. `demo/template.html` is the editable front end. `dist/results.json` is the machine-readable report. No network, credentials, external images or trained weights are needed at runtime.

## Method

- **Dataset:** 4,000 images of aligned 48×48 metal-like parts, across ten simulated batches. Each batch has 100 clean parts, 100 scratches, 100 pits and 100 edge notches. Lighting, brushing, contrast and noise are explicit generator parameters; benign surface and edge marks are independent of label. The 75% defect rate is deliberately synthetic, not representative of a factory.
- **Split by batch:** train A–D (1,600), select threshold on E–F (800), exploratory stress test G–H (800), final reported test I–J (800). Batches G–H exposed noise and lighting sensitivity during the pilot. The final model was fixed before evaluating the newly reserved I–J; those share the same simulator.
- **Baseline:** standard deviation of interior intensity. **Trained model:** logistic regression over nine features that capture robust texture, local dark residuals and edge variation. Row medians remove striping, a median gradient scales noise, and per-side centering removes common edge variation.
- Each model gets its own threshold chosen on E–F to maximize balanced accuracy. The fixed gallery includes one held-out specimen per class, plus the largest-score false alarm and the lowest-score missed defect if present. It illustrates behavior, not a sample for score estimation.

## Results on I–J

| Model | ROC AUC | Average precision | Precision | Recall | False alarms | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Interior contrast | 0.744 | 0.899 | 75.0% | 100.0% | 200 / 200 clean | 0 / 600 defects |
| Normalized logistic model | 0.814 | 0.937 | 97.1% | 50.2% | 9 / 200 clean | 299 / 600 defects |

The trained model ranked parts better, but the locked threshold still missed roughly half of all defects. Pits were the hardest: 23 of 200 flagged, versus 111 of 200 scratches and 167 of 200 edge notches. Batch-level ROC AUC varied (I: 0.753, J: 0.871). The 95% percentile-bootstrap AUC interval (0.783–0.843; 400 within-batch resamples) is conditional on the two tested batches and does not quantify transfer to unseen factories. Scores were not calibrated.

**What I'd test next:** detect small low-contrast pits using multiscale filters, check scores across more independent batch configurations, and collect a consented real dataset with quantified defect prevalence and labeling before claiming operational performance.

**Browser parity:** the dependency-free scoring implementation is checked against Python for all six demo specimens. The demo intentionally does not score arbitrary uploads; its fixed alignment and intensity assumptions do not support that claim.
