"""CPU/GPU comparison for the quantum torch path vs the NumPy reference.

Licensed under the Apache License, Version 2.0.  See ``LICENSE``.
"""
import os
import sys

import numpy as np
import pytest
import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)  # saved-weight paths are repo-relative

import quantum_device as qd
from quantum_discrete import quantum_features
from quantum_efficient import LAYERS, forward as efficient_forward

rng = np.random.default_rng(0)
ANG = rng.uniform(-3, 3, (64, 8))
SCALE = rng.normal(size=(4, 8))
SHIFT = rng.normal(scale=0.3, size=(4, 8))


def test_resolve_cpu_and_auto():
    assert qd.resolve_device("cpu").type == "cpu"
    assert qd.resolve_device("auto").type in ("cpu", "cuda")


def test_cuda_explicit_without_gpu():
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            qd.resolve_device("cuda")


def test_precision_baseline():
    psi = qd.statevector_torch(ANG, device="cpu")
    assert psi.dtype == torch.complex64
    feats = qd.quantum_features_torch(ANG, device="cpu")
    assert feats.dtype == torch.float32 and feats.shape == (64, 36)


def test_fixed_circuit_matches_numpy():
    got = qd.quantum_features_torch(ANG, measurement="ring",
                                    device="cpu").numpy()
    # NumPy reference is complex128/float64; torch path is complex64/float32.
    assert np.allclose(got, quantum_features(ANG), rtol=1e-4, atol=2e-5)


def test_trained_angles_match_numpy():
    got = qd.quantum_features_torch(ANG, SCALE, SHIFT, "pairwise",
                                    "cpu").numpy()
    assert np.allclose(got, efficient_forward(ANG, SCALE, SHIFT)[0],
                       rtol=1e-4, atol=2e-5)


def test_gradient_wrt_scale_shift():
    scale = torch.tensor(SCALE, dtype=torch.float32, requires_grad=True)
    shift = torch.tensor(SHIFT, dtype=torch.float32, requires_grad=True)
    qd.quantum_features_torch(ANG, scale, shift, "pairwise", "cpu").sum().backward()
    assert torch.isfinite(scale.grad).all() and torch.isfinite(shift.grad).all()


def test_generative_logits_match_numpy_reference():
    ids = rng.integers(0, 81, (16, 8))
    with np.load("quantum_generative_weights.npz") as w:
        readout, vocab = w["W"], len(w["vocab"])
    scale = np.tile(np.arange(1, LAYERS + 1, dtype=float)[:, None], (1, 8))
    ang = (ids / vocab) * 2 * np.pi - np.pi
    feats = efficient_forward(ang, scale, np.zeros((LAYERS, 8)))[0]
    one_hot = np.eye(vocab)[ids].reshape(len(ids), -1)
    xf = np.concatenate([feats, feats ** 2, one_hot,
                         np.ones((len(ids), 1))], axis=1)
    reference = xf @ readout
    got = qd.generative_logits_torch(
        ids, "quantum_generative_weights.npz", "cpu").numpy()
    assert got.shape == (16, vocab)
    assert np.allclose(got, reference, rtol=1e-4, atol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no NVIDIA GPU")
def test_cpu_gpu_output_match():
    cpu = qd.quantum_features_torch(ANG, SCALE, SHIFT, "pairwise", "cpu")
    gpu = qd.quantum_features_torch(ANG, SCALE, SHIFT, "pairwise", "cuda")
    assert gpu.is_cuda and gpu.dtype == torch.float32
    assert torch.allclose(cpu, gpu.cpu(), rtol=1e-4, atol=1e-5)
    ids = rng.integers(0, 81, (8, 8))
    a = qd.generative_logits_torch(ids, "quantum_generative_weights.npz", "cpu")
    b = qd.generative_logits_torch(ids, "quantum_generative_weights.npz", "cuda")
    assert torch.allclose(a, b.cpu(), rtol=1e-4, atol=1e-5)
