# Product Defect Detection from Images (Deep Learning)

Detects and classifies surface defects (scratch, spot, crack) in product
images with a small PyTorch CNN, sets a reject threshold for a target defect
recall, and shows where each defect was found with Grad-CAM. It also tests
transfer learning: a backbone pretrained without defect labels, fine-tuned on a
few labelled images.

**My role:** Deep Learning Engineer

## What it does

1. **Generates** 64x64 grayscale surface patches (brushed, grain, weave,
   speckle finishes under varying light) with drawn-in defects and their pixel
   masks. All images are synthetic; no dataset is downloaded.
2. **Trains** a 3-block CNN (72k parameters, average + max pooling head) with
   class weights, flip/transpose augmentation and early stopping.
3. **Evaluates** per-class precision and recall, the confusion matrix, and the
   defect-vs-ok PR-AUC.
4. **Sets the reject threshold** on validation to catch 95% of defects.
5. **Localizes** with Grad-CAM and checks the heatmaps against the true
   defect masks (pointing game).
6. **Transfer learning**: self-supervised CutPaste pretraining of the backbone,
   then fine-tuning with the first block frozen, compared with training from
   scratch at 10-100 labelled images per class.

The plan named a pretrained ResNet/EfficientNet. Pretrained weights cannot be
downloaded in this environment, so the "pretrained" backbone here is pretrained
locally on a self-supervised task. Details in [`docs/method.md`](docs/method.md).

## Run it

Python 3.9+ with numpy, scikit-learn and torch (CPU); matplotlib for the heatmap PNG.

```bash
python -m defectdet generate             # out/images.npz (2,000 images)
python -m defectdet train                # out/model.pt + threshold, about a minute on CPU
python -m defectdet evaluate             # report on the test split
python -m defectdet inspect              # Grad-CAM pointing game + out/gradcam.png
python -m defectdet pretrain             # CutPaste backbone -> out/backbone.pt
python -m defectdet train --backbone out/backbone.pt --per-class 10
python -m defectdet experiment --write   # scratch vs pretrained, 3 seeds -> docs/results.md (~4 min)
python -m pytest -q
```

## Layout

```
defectdet/synth.py        textures, defects and masks
defectdet/data.py         stratified splits, label budgets, standardization, augmentation
defectdet/model.py        backbone + head, block freezing
defectdet/train.py        training loop, early stopping
defectdet/evaluate.py     metrics and recall-targeted threshold
defectdet/pretrain.py     CutPaste pretext task and fine-tuning setup
defectdet/gradcam.py      Grad-CAM and pointing game
defectdet/experiment.py   label-budget comparison
tests/                    pytest suite (14 tests)
docs/                     method notes and results
```

## Results on the synthetic data

Default run (2,000 images, 1,400 for training, test split of 300):

| | |
|---|---|
| Accuracy / macro F1 | 0.847 / 0.823 |
| Recall: scratch, spot, crack | 0.89, 0.59, 0.91 |
| Defect vs ok PR-AUC | 0.954 |
| At the 95%-recall threshold (set on validation) | test recall 0.927, precision 0.738: 10 defects missed, 45 of 163 good parts rejected |
| Grad-CAM peak on the defect (within 3 px) | 88% of test defects (random: 9%) |

Spots are the weak class: a faint dark blob is easy to confuse with the grain
and speckle finishes, and most errors are spot <-> ok.

Transfer learning ([`docs/results.md`](docs/results.md), mean of 3 seeds):

| Labelled per class | Scratch macro F1 | Pretrained macro F1 |
|---|---|---|
| 10 | 0.12 | 0.29 |
| 25 | 0.51 | 0.33 |
| 50 | 0.60 | 0.44 |
| 100 | 0.60 | 0.59 |

The locally pretrained backbone only helps at 10 labels per class and is worse
at 25 and 50. That is the measured result; it is not the large gain one would
expect from real ImageNet weights, which were not available here.

## Next steps

- Try ImageNet-pretrained weights where they can be downloaded, and compare with the table above
- A pretext task closer to real defects, or full fine-tuning at a lower learning rate
- Train on real labelled line images; tune the threshold on the cost of a miss vs a false reject
- Per-finish thresholds (spots on grain need a different operating point)
