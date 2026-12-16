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
