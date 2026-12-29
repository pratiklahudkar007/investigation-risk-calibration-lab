# Investigation Risk Calibration Lab

AI-assisted independent synthetic demonstration. A model can rank review cases accurately yet systematically exaggerate the probability of an adverse event. This workbench separates ranking, calibrated probabilities, population shift and limited review capacity. No private or real investigator data; no actual risk decision or client result.

## Run locally
Python 3.12, one local web service and browser. No keys, remote APIs, model downloads or cloud dependencies at runtime.

```sh
python -m venv .venv
# Activate virtual environment for your operating system, then:
pip install -r requirements.txt
python -m unittest -v
python calibration.py > benchmark.json
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000. Adjust scenario, review cost, hypothetical missed-positive cost and maximum reviews. Inspect overall and segment reliability and download a 100-row synthetic queue preview.

## Architecture and statistical design

```
Independent fictional calibration cohort (seed 40, n=5000)
  -> raw distorted upstream probability -> frozen Platt / isotonic models
Distinct holdout (seed 94, n=4000) and 24 repeats per scenario (n=2500 each)
  -> raw / calibrated probability / simulation-only oracle
  -> reliability bins, Brier, log loss, ECE, AUC, AP, cost and review metrics
  -> FastAPI JSON & CSV -> responsive local browser workbench
```

Truth follows a sigmoid of a normal signal plus a synthetic operational group effect. Raw scores preserve the original ranking but use deliberately distorted logits. The historical calibration models use outcomes only in the independent calibration cohort. Platt uses logistic regression of raw log-odds; isotonic uses monotone piecewise mapping. Neither is refitted on holdout or scenario changes. Prior shift lowers conditional log odds by 0.9; segment shift changes only Group 2 log odds by -1.5. Oracle uses the generator's true probability and is solely a simulation reference. Bins are ten fixed-width intervals; ECE is a sample-weighted absolute bin difference, not a calibration guarantee.

Default policy: select descending probabilities at least review cost / miss cost, capped at capacity; deterministic tie ordering. Realized loss = selected count × review cost + unreviewed positives × miss cost. Expected cost substitutes estimated probabilities. Assumes review always prevents a miss and has constant cost; no causal effect or real operational ROI inferred. Simulated outcomes are available only for retrospective evaluation, not selection. Segment labels are fictional operating groups.

## Measured synthetic results

Frozen historical models; independent 4,000-case holdout, cost 15/100 and cap 1,000:

| Population | Raw AUC | Platt AUC | Raw Brier | Platt Brier | Raw ECE | Platt ECE |
|---|---:|---:|---:|---:|---:|---:|
| Stable | .8103 | .8103 | .1782 | .1291 | .1580 | .0123 |
| Lower prevalence | .8026 | .8026 | .2039 | .1019 | .2482 | .1056 |
| Segment relationship shift | .7619 | .7619 | .2127 | .1131 | .2357 | .0931 |

Platt preserves rank and fills the same default capacity, so realized losses remain identical to raw. The model's predicted probabilities improve substantially on stable holdout, but residual shift miscalibration persists. Under a cost threshold of 30/100 and no binding capacity, stable raw reviews 1,835 and costs 71,950 units; Platt reviews 1,116, costing 65,580. Under segment shift Platt costs 53,780 versus oracle 43,750; the oracle can rank cases differently, which score-only calibration cannot reproduce. Single-cohort outcomes are noisy; oracle need not win every realized draw.

Across 24 repeats of 2,500 observations per scenario, stable mean Brier raw .18013 vs Platt .13331; mean ECE .15295 vs .01684. Shifted lower-prevalence Platt ECE averages .10287; segment shift .08388. Repeats use frozen historical calibration, not repeated training. Exact numbers and all methods in benchmark.json.

## API examples

```sh
curl 'http://127.0.0.1:8000/api/evaluate?scenario=segment_shift&review_cost=30&miss_cost=100&capacity=4000'
curl 'http://127.0.0.1:8000/api/queue.csv?scenario=stable&method=platt&capacity=100' -o preview.csv
```

Validation rejects unknown scenarios, invalid costs and out-of-range capacities. Oracle cannot export operational queue. UI charts display bins and separate segment ECE; CSV only includes first 100 selected rows. All generated IDs and values are fictional.

## Limits and governance

Scores intentionally built from a known distorted logistic model, favoring Platt under stable conditions. Results do not establish superiority in real use; test group-specific calibration, temporal and out-of-domain validation, uncertainty intervals, monitoring and review effectiveness on authorized data before use. Isotonic ties affect ranking; calibration does not fix changed conditional relationships. Real decisions require evidence and human judgment. Review outcomes here are simulated and complete; real selective verification can invalidate calibration. Local demonstration has no authentication or production data handling. Unit/API and static assets tested; live browser interaction not verified.

Public technical demonstration: no license or commercial reuse grant is supplied. Third-party libraries retain their separate terms.
