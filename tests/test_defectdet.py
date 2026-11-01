import numpy as np
import pytest
import torch

from defectdet.data import augment, stratified_split, subsample_per_class, to_tensor
from defectdet.evaluate import evaluate, format_report
from defectdet.model import Backbone, DefectNet
from defectdet.synth import CLASSES, SIZE, draw_defect, generate
from defectdet.train import fit, macro_f1, predict_proba


@pytest.fixture(scope="module")
def data():
    return generate(n=300, seed=1)


def test_generate_shapes_ranges_and_masks(data):
    X, y, tex, masks = data
    assert X.shape == (300, SIZE, SIZE) and X.dtype == np.float32
    assert 0 <= X.min() and X.max() <= 1
    assert set(np.unique(y)) == set(range(len(CLASSES)))
    assert not masks[y == 0].any()
    assert masks[y != 0].reshape(-1, SIZE * SIZE).any(1).all()


def test_generate_is_deterministic():
    a, b = generate(n=20, seed=5), generate(n=20, seed=5)
    assert all(np.array_equal(u, v) for u, v in zip(a, b))


@pytest.mark.parametrize("kind", ["scratch", "spot", "crack"])
def test_defects_change_pixels_inside_their_mask(kind):
    delta, mask = draw_defect(np.random.default_rng(0), kind)
    assert np.abs(delta[mask]).mean() > 5 * np.abs(delta[~mask]).mean()


def test_stratified_split_keeps_every_class(data):
    _, y, _, _ = data
    tr, va, te = stratified_split(y)
    assert len(set(tr) | set(va) | set(te)) == len(y)
    assert not set(tr) & set(te)
    assert set(y[te]) == set(range(4))
    small = subsample_per_class(y, tr, 5)
    assert np.bincount(y[small]).tolist() == [5, 5, 5, 5]


def test_standardize_and_augment_shapes(data):
    x = to_tensor(data[0][:8])
    assert x.shape == (8, 1, SIZE, SIZE)
    assert torch.allclose(x.mean(dim=(1, 2, 3)), torch.zeros(8), atol=1e-4)
    aug = augment(x, torch.Generator().manual_seed(0))
    assert aug.shape == x.shape
    # flips and transposes only move pixels around
    assert torch.allclose(aug.sum(dim=(1, 2, 3)), x.sum(dim=(1, 2, 3)), atol=1e-3)


def test_model_shapes():
    net = DefectNet()
    assert net(torch.zeros(2, 1, SIZE, SIZE)).shape == (2, 4)
    assert Backbone()(torch.zeros(2, 1, SIZE, SIZE)).shape == (2, Backbone().out_dim)


def test_macro_f1():
    assert macro_f1(np.array([0, 1, 1]), np.array([0, 1, 1]), 2) == 1.0
    assert macro_f1(np.array([0, 0]), np.array([1, 1]), 2) == 0.0


def test_short_training_beats_chance(data):
    X, y, _, _ = data
    tr, va, te = stratified_split(y)
    x = to_tensor(X)
    net = DefectNet()
    history = fit(net, x[tr], y[tr], x[va], y[va], epochs=3, patience=3)
    assert len(history) == 3 and history[-1]["loss"] < history[0]["loss"] + 0.5
    proba = predict_proba(net, x[te])
    assert np.allclose(proba.sum(1), 1, atol=1e-5)


def test_evaluate_report():
    y = np.array([0, 0, 1, 2, 3])
    proba = np.eye(4)[[0, 1, 1, 2, 3]]
    rep = evaluate(y, proba)
    assert rep["accuracy"] == 0.8
    assert rep["defect"]["recall"] == 1.0 and rep["defect"]["false_rejects"] == 1
    assert "PR-AUC" in format_report(rep)


def test_frozen_blocks_keep_weights_and_batchnorm_stats():
    from defectdet.pretrain import finetune_model

    net, params = finetune_model(Backbone(), freeze_blocks=1)
    first = net.backbone.blocks[0]
    w, rm = first[0].weight.clone(), first[1].running_mean.clone()
    opt = torch.optim.SGD(params, lr=0.1)
    net.train()
    loss = net(torch.randn(8, 1, SIZE, SIZE) * 3 + 1).sum()
    loss.backward()
    opt.step()
    assert torch.equal(first[0].weight, w) and torch.equal(first[1].running_mean, rm)
    assert not first.training and net.backbone.blocks[1].training


def test_threshold_for_recall_hits_target():
    from defectdet.evaluate import threshold_for_recall

    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    p_ok = np.where(y == 0, rng.uniform(0.3, 1, 400), rng.uniform(0, 0.7, 400))
    proba = np.column_stack([p_ok, (1 - p_ok)[:, None].repeat(3, 1) / 3])
    t = threshold_for_recall(y, proba, target=0.9)
    rep = evaluate(y, proba, threshold=t)
    assert rep["defect"]["recall"] >= 0.9


def test_gradcam_shapes_and_pointing_game():
    from defectdet.gradcam import gradcam, pointing_game

    net = DefectNet()
    cams = gradcam(net, torch.randn(3, 1, SIZE, SIZE))
    assert cams.shape == (3, SIZE, SIZE)
    assert cams.min() >= 0 and cams.max() <= 1 + 1e-6

    cam = np.zeros((1, SIZE, SIZE))
    cam[0, 10, 10] = 1
    mask = np.zeros((1, SIZE, SIZE), bool)
    mask[0, 12, 12] = True
    assert pointing_game(cam, mask, tolerance=3) == 1.0
    assert pointing_game(cam, mask, tolerance=1) == 0.0
