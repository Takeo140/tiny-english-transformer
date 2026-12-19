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
