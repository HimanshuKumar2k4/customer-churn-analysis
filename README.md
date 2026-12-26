# Customer Churn Analysis

Explore churn by contract and support tickets, and evaluate a logistic regression baseline.

AI-assisted portfolio case study using deterministic synthetic data. No client or employer records.

## Reproduce

```bash
pip install -r requirements.txt
python run.py
python -m unittest discover -s tests -v
```

## Preview

![Analysis chart](outputs/churn_contract.png)

## Results

See [report](outputs/churn.html), [metrics](outputs/metrics.json), and the CSV outputs. The HTML is the packaged report snapshot; the Python script regenerates analytical outputs.

The holdout ROC-AUC is only a demonstration on simulated data, not evidence of real-world predictive performance.

Originally developed in the [analytics portfolio lab](https://github.com/HimanshuKumar2k4/portfolio/tree/main/analytics-lab).

## Validation

1 project-specific automated test passed locally.
