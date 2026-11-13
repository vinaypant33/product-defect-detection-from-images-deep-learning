# Method notes

## Images

`defectdet/synth.py` draws 64x64 grayscale surface patches. Four finishes:
brushed (streaks along x), grain (isotropic correlated noise), weave (a
sinusoidal lattice) and speckle (sparse bright dots). Brightness, contrast and
a lighting gradient vary per patch, and pixel noise is added.

Defects, with their pixel masks:

| Class | Share | Shape |
|---|---|---|
| ok | 55% | none |
| scratch | 15% | straight line, 16-40 px, brighter or darker |
| spot | 15% | soft dark blob, radius 2-4.5 px |
| crack | 15% | jagged dark polyline (random walk) |

A defect covers roughly 1-2% of the patch. At the original contrast
(`defect_strength=1.0`) the CNN needed about 30 epochs, two minutes on CPU, to
pass 0.75 macro F1. The default is now 1.4: defects are still faint on the
grain and speckle finishes, but a run finishes in about a minute.

## Model

Three conv blocks (two 3x3 conv + BatchNorm + ReLU, then 2x2 max pool;
16/32/64 channels) and a linear head on concatenated global average and global
max pooling, 72k parameters in all. The max pool was added because an average
over 64 cells dilutes a defect that lights up one or two of them. Images are
standardized per patch so the network sees local contrast, not lighting.
Training: AdamW, cosine schedule, inverse-frequency class weights, random
flips and transposes, early stopping on validation macro F1.

## Transfer learning without downloaded weights

The original plan was to fine-tune an ImageNet ResNet or EfficientNet. No
pretrained weights can be downloaded here, so the backbone is pretrained on a
self-supervised pretext task instead (CutPaste, simplified): defect-free
patches, half of them with a rectangle cut out and pasted elsewhere with a
brightness change. The network predicts finish x pasted (8 classes). Then the
backbone is kept, the first conv block frozen, and a new head trained on the
labelled defects.

Frozen blocks are kept in eval mode during fine-tuning. Without that, their
BatchNorm running statistics kept updating on the new data even though their
weights were fixed.

## Result of the transfer experiment

[`results.md`](results.md): pretraining clearly helps with 10 labelled
images per class (macro F1 0.29 vs 0.12), is level at 100, and is worse at 25
and 50. The pretext task teaches the backbone to tell finishes apart and to
notice pasted rectangles, which seems to transfer to "something is off" but not
well to which defect it is. With this little compute, a pretext task built
closer to the real defects, or unfreezing everything with a lower learning rate,
are the next things to try. This is reported as measured; it is not the result
the plan expected.

## Operating threshold and localization

The defect score is 1 - P(ok). The reject threshold is the highest one that
still catches 95% of defects on validation; on test it gave 92.7% recall.

Grad-CAM on the last conv block shows where the network looked. Because the
generator records each defect's pixels, this can be scored: the heatmap peak is
within 3 px of the defect for 88% of test defects, against 9% for a random
peak.
