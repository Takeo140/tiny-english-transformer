# tiny-english-transformer

A small open-weight character-level causal Transformer for English text.

This is the Transformer counterpart of tiny-english-lm, fine-tuned separately
for language from the joint TAKEO-ATTN checkpoint.

## Included open weights

- Checkpoint: `takeo-attn-language.pt` (682,581 parameters)
- Architecture: causal Transformer, d_model 128, 4 heads, 3 layers
- Vocabulary: 81 characters
- Training data: 2,670,557 characters (original English show scripts plus
  five public-domain Project Gutenberg works)
- Validation loss: 1.316

## Run

```bash
python -m pip install torch numpy
python run_dual.py --checkpoint takeo-attn-language.pt --prompt "The " --length 200
```

## Fine-tune

```bash
python train_single.py --task language --corpus corpus.txt \
  --init takeo-attn-language.pt --steps 3000 --out my-language.pt
```

## GPU support

CPU / NVIDIA CUDA auto-switch on a single GPU, FP32 baseline
(no autocast or half precision). `--device auto` (default) uses
`cuda:0` when available, otherwise CPU; `--device cuda` errors
explicitly when no NVIDIA GPU is present. Applies to generation
(`run_dual.py`), training (`train_single.py`), and benchmarking:

```bash
python run_dual.py --checkpoint takeo-attn-language.pt --prompt "The " --length 200 --device auto
python train_single.py --task language --corpus corpus.txt \
  --init takeo-attn-language.pt --steps 3000 --out my-language.pt --device auto
python benchmark.py --device auto --batches 1 8 32 128 512 --out benchmark.json
```

`benchmark.py` reports per-batch inference speed and, on CUDA,
GPU memory (allocated / reserved / peak). CPU/GPU output
comparison is covered by `tests/test_device.py` (skipped without
a GPU).

### Virtual GPU benchmark (estimate, not measured)

> **Virtual estimate only — not measured on real NVIDIA hardware.**
> CPU anchor measured on a shared VM (batch 32, seq 128: about
> 81 samples/sec); GPU figures are theoretical estimates assuming
> FP32 eager execution, inputs resident on GPU, ~150 MFLOP per
> 128-token sequence, and kernel-launch overhead at small batches.
> Run `python benchmark.py --device cuda` on a GPU machine for
> real numbers.

| Batch (seq 128) | RTX 4060-class est. samples/sec | RTX 4090-class est. samples/sec |
|---:|---:|---:|
| 1 | 500–2,000 | 500–2,000 |
| 8 | 3,200–11,000 | 3,200–11,000 |
| 32 | 4,600–16,000 | 5,000–18,000 |
| 128 | 4,900–18,000 | 6,000–25,000 |
| 512 | 5,000–20,000 | 10,000–40,000 |

Estimated GPU memory for inference: about 0.5–1.0 GiB total
(weights ~2.6 MiB; CUDA context and activations dominate).

## Limitations

The checkpoint is small and its generated text is fragmentary, not fluent.
It is a seed for customization and education, not a general-purpose assistant.

## License

Apache License 2.0. See `LICENSE`.

`quantum_generative.py` is the generative-only version of the
discrete quantum form: character generation with the same circuit
(next-character accuracy 0.336). Weights:
`quantum_generative_weights.npz`; metrics and sample:
`quantum_generative_metrics.json`. Circuit code:
`quantum_discrete.py`, `quantum_efficient.py`.

## Quantum generative model: CPU / GPU (auto-switch)

**Both CPU and GPU are supported, with automatic switching.** The
quantum generative model above (`quantum_generative.py`, circuit code
in `quantum_discrete.py` / `quantum_efficient.py`) also runs through
`quantum_device.py`, a PyTorch implementation of exactly the same
circuit (8 qubits, Ry data re-uploading, CNOT ring, pairwise ZZ
measurement) and the same saved weights
(`quantum_generative_weights.npz`). The NumPy modules remain the
unchanged reference implementation.

- `--device auto` (default): uses a single NVIDIA GPU (`cuda:0`) when
  CUDA is available, and **falls back to CPU automatically** when it
  is not. The same code runs on both; no code change is needed.
- `--device cpu` forces CPU; `--device cuda` forces the GPU and
  errors explicitly when no NVIDIA GPU is present.
- Baseline precision: `complex64` statevector, FP32
  angles/features/readout (no autocast or half precision). The NumPy
  reference uses `complex128`/`float64`, so CPU/GPU outputs agree
  with it to float32 tolerance.

```bash
python quantum_benchmark.py --device auto \
  --batches 1 8 32 128 512 --out quantum_benchmark.json
```

`quantum_benchmark.py` reports per-batch speed and, on CUDA, GPU
memory (allocated / reserved / peak); memory fields are `null` on
CPU. CPU/GPU output comparison against the NumPy reference is covered
by `tests/test_quantum_device.py` (GPU case skipped without CUDA).

### Virtual GPU benchmark, quantum model (estimate, not measured)

> **Virtual estimate only — not measured on real NVIDIA hardware.**
> CPU anchor measured on a shared VM (same circuit, batch 512: about
> 5,000 samples/sec; load-dependent). GPU figures are theoretical
> estimates assuming FP32/complex64 eager execution, inputs resident
> on GPU, a 256-amplitude statevector per sample, and kernel-launch
> overhead dominating at small batches (the circuit is a few hundred
> small kernels per forward pass). Run
> `python quantum_benchmark.py --device cuda` on a GPU machine for
> real numbers.

| Batch | RTX 4060-class est. samples/sec | RTX 4090-class est. samples/sec |
|---:|---:|---:|
| 1 | 200–500 | 200–500 |
| 8 | 1,600–4,000 | 1,600–4,000 |
| 32 | 6,000–16,000 | 6,000–16,000 |
| 128 | 20,000–50,000 | 25,000–60,000 |
| 512 | 40,000–120,000 | 60,000–180,000 |

Estimated GPU memory for inference: about 0.4–0.9 GiB total
(weights under 1 MiB; CUDA context dominates).

## Proof
Machine-checked invariants of the arithmetic core are in [proof/](proof/README.md). Learning and accuracy are measured, not proved.




## Maintenance Status & Disclaimer

This repository is published **as-is for archival and reference purposes only**. It is not actively maintained and will not receive future updates.

- **Issues & Pull Requests:** Not accepted. Bug reports, feature requests, and PRs will not be reviewed or merged.
- **Provenance & Verification:** Code and documentation in this repository include AI-generated content. Real-world physical behavior and safety constraints have not been verified.
- **Liability:** Provided "AS IS" without warranty of any kind. Use, modify, and redistribute at your own risk. You are free to fork this repository and continue development independently.
- **License:** Apache License 2.0
