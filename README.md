# Replicating Matryoshka Sparse Autoencoders

A from-scratch replication of **Bussmann, Nabeshima, Karvonen & Nanda (2025),
"Learning Multi-Level Features with Matryoshka Sparse Autoencoders"**
([arXiv:2503.17547](https://arxiv.org/abs/2503.17547)).

The paper's central claim: when features are *hierarchically organized*, a vanilla
SAE **absorbs and splits** them, while a Matryoshka SAE — nested prefix dictionaries —
recovers the hierarchy cleanly. This repo reproduces that claim in two settings:

1. **Toy model** — a synthetic feature hierarchy, run locally.
2. **TinyStories transformer** — real residual-stream activations, trained on Modal.

> The official repo [`noanabeshima/matryoshka-saes`](https://github.com/noanabeshima/matryoshka-saes)
> ships only the toy experiment. The LLM-scale pipeline here was rebuilt from the
> paper on top of the shared `sae.py`.

## Layout

| Path | What |
|------|------|
| `sae.py` | The Matryoshka SAE implementation (`n_prefixes=1` recovers a vanilla SAE) |
| `toy_model.py` | Synthetic hierarchical feature generator |
| `tree.json`, `tree.schema.json` | The feature hierarchy definition + schema |
| `train_toy.py` | Headless toy-model training + evaluation driver |
| `modal_tinystories.py` | Modal app: cache activations, then train SAEs on a TinyStories transformer |
| `heatmap.py` | Plotly heatmap helper for the figures |
| `figures/` | Output heatmaps (`.png` / interactive `.html`) + toy checkpoint |
| `writeup/` | Replication write-up and the blog "Reproduction" section |

## Setup

```bash
pip install -r requirements.txt
pip install "kaleido==0.2.1"   # PNG export (pin for plotly 5.x)
```

## Run the toy model (local, ~15 min on CPU)

```bash
python train_toy.py                # full 40k-step run
python train_toy.py --n_steps 4000 # quick look
```

Writes heatmaps + `toy_checkpoint.pt` to `figures/`.

## Run TinyStories (Modal, multi-GPU)

```bash
# Cheap smoke test first — validates image build, dataset format, residual hook
modal run modal_tinystories.py --tokens 5000000 --n-steps 3000

# Healthy comparison run (activation cache is reused automatically)
modal run modal_tinystories.py --n-latents 3072 --target-l0 30 --lr 0.001
```

## Results

See [`writeup/REPRODUCTION.md`](writeup/REPRODUCTION.md) for the full methodology,
parameters, and result tables, and
[`writeup/blog_reproduction_section.md`](writeup/blog_reproduction_section.md) for
the blog-prose version.

In short: on the toy model the Matryoshka SAE cleanly recovers **20/20**
ground-truth features versus **11/20** for vanilla; on TinyStories the
reconstruction/sparsity trade-off holds at matched sparsity, with both SAEs healthy.

**Practical lesson:** the toy config's `lr=3e-2` collapses SAEs on real
residual-stream activations (most latents die). Dropping to `lr=1e-3` fixes it.
