# Label-budget experiment: scratch vs CutPaste-pretrained backbone

Test split of the default 2,000-image set; mean +/- sd over 3 seeds (different labelled subsets). Pretrained runs fine-tune with the first conv block frozen. Pretext val macro F1 0.787; pretraining took 49 s, the whole experiment 3.8 min on CPU. Regenerate with `python -m defectdet experiment --write`.

| Labelled per class | Init | Macro F1 | Defect PR-AUC |
|---|---|---|---|
| 10 | pretrained | 0.291 +/- 0.085 | 0.632 +/- 0.064 |
| 10 | scratch | 0.115 +/- 0.083 | 0.522 +/- 0.115 |
| 25 | pretrained | 0.334 +/- 0.062 | 0.641 +/- 0.077 |
| 25 | scratch | 0.510 +/- 0.032 | 0.820 +/- 0.014 |
| 50 | pretrained | 0.444 +/- 0.051 | 0.779 +/- 0.058 |
| 50 | scratch | 0.596 +/- 0.034 | 0.861 +/- 0.010 |
| 100 | pretrained | 0.594 +/- 0.019 | 0.844 +/- 0.004 |
| 100 | scratch | 0.604 +/- 0.122 | 0.835 +/- 0.100 |
