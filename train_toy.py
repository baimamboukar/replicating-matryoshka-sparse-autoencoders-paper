"""Train Matryoshka vs. vanilla SAE on the synthetic hierarchical toy model.

Faithful reconstruction of the upstream `train_saes_on_toy.ipynb`
(noanabeshima/matryoshka-saes), turned into a headless script for the blog
reproduction. The toy uses `d_model == n_features` orthonormal ground-truth
features, so the comparison isolates *hierarchy-driven* feature
splitting/absorption rather than superposition.

Outputs cosine-similarity heatmaps (learned decoder/encoder vs. ground truth)
to the figures/ directory as both .html and .png.

Usage:
    python train_toy.py                 # full 40k-step run (paper settings)
    python train_toy.py --n_steps 4000  # quick run
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from tqdm import tqdm

from toy_model import Tree, TreeDataset
from sae import MatryoshkaSAE
from heatmap import heatmap

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def get_latent_perm(sae, tree_ds, include_all_latents=False):
    """Assign each SAE latent to its closest-matching ground-truth feature.

    Uses a linear sum assignment over (latent, true-feature) activation
    correlations on a fresh sample. H.T. Julian D'Costa for the idea.
    """
    sample = tree_ds.tree.sample(1000).to(DEVICE)
    x = sample @ tree_ds.true_feats.to(DEVICE)

    feat_norms = tree_ds.true_feats.norm(dim=-1).to(DEVICE)
    scaled_sample = sample * feat_norms[None, :]

    true_acts = scaled_sample
    true_acts = true_acts / true_acts.max(dim=0, keepdim=True).values.clamp(min=1e-10)

    sae_acts = sae.get_acts(x)
    sae_acts = sae_acts / sae_acts.max(dim=0, keepdim=True).values.clamp(min=1e-10)
    sims = (sae_acts.T @ true_acts).cpu()

    cost_matrix = sims.max() - sims
    row_ind, col_ind = linear_sum_assignment(cost_matrix.detach().cpu().numpy().T)

    leftover_features = np.array(
        list(
            {i for i in range(sims.shape[0]) if sae_acts.max(dim=0).values[i] > 0}
            - set(col_ind)
        )
    ).astype(int)

    if include_all_latents:
        return torch.tensor(np.concatenate([col_ind, leftover_features]))
    return torch.tensor(col_ind)


@torch.no_grad()
def final_fvu(sae, ref_x):
    """Fraction of variance unexplained of the full-dictionary reconstruction."""
    x = sae.normalizer.normalize(ref_x, update=False)
    acts = F.relu(x @ sae.W_enc + sae.b_enc)
    pred = acts @ sae.W_dec + sae.b_dec
    tot_var = ((x - x.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean()
    err = ((pred - x) ** 2).sum(dim=-1).mean()
    l0 = (acts > 0).float().sum(dim=-1).mean()
    return (err / tot_var).item(), l0.item()


def feature_recovery(cosine):
    """How cleanly do learned latents recover the true features?

    `cosine` is (latent x true_feature), Hungarian-matched so the diagonal is
    each true feature's best-matching latent. For each true feature we take the
    best |cosine| over latents (column max). Clean 1:1 recovery -> all ~1.0;
    absorption/splitting -> the affected features drop well below 1.
    """
    col_max = cosine.abs().max(dim=0).values
    return {
        "mean_recovery": col_max.mean().item(),
        "min_recovery": col_max.min().item(),
        "n_clean@0.9": int((col_max > 0.9).sum().item()),
        "n_features": cosine.shape[1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_steps", type=int, default=40_000)
    parser.add_argument("--batch_size", type=int, default=200)
    parser.add_argument("--n_prefixes", type=int, default=10)
    parser.add_argument("--target_l0", type=float, default=1.2338)
    parser.add_argument("--lr", type=float, default=3e-2)
    parser.add_argument("--num_workers", type=int, default=0,
                        help="DataLoader workers; bump to 4-6 for faster CPU sampling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="figures")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    tree = Tree(tree_dict=json.load(open("./tree.json")))
    d_model = tree.n_features
    print(f"Device: {DEVICE} | d_model = n_features = {d_model} | steps = {args.n_steps}")

    matryoshka_config = {
        "n_latents": tree.n_features,
        "target_l0": args.target_l0,
        "n_prefixes": args.n_prefixes,
        "d_model": d_model,
        "n_steps": args.n_steps,
        "lr": args.lr,
        "permute_latents": True,
        "sparsity_type": "l1",
        "starting_sparsity_loss_scale": 0.2,
    }
    vanilla_config = matryoshka_config | {"n_prefixes": 1, "permute_latents": False}

    # Ground-truth features: random orthonormal directions, lightly rescaled.
    Q, _ = torch.linalg.qr(torch.randn(d_model, d_model))
    true_feats = Q[: tree.n_features].to(DEVICE)
    random_scaling = 1 + torch.randn(tree.n_features, device=DEVICE) * 0.05
    true_feats *= random_scaling[:, None]

    dataset = TreeDataset(tree, true_feats.cpu(), batch_size=args.batch_size,
                          num_batches=args.n_steps)
    dataloader = DataLoader(dataset, batch_size=None, num_workers=args.num_workers,
                            pin_memory=(DEVICE == "cuda"))

    # Held-out batch for final metrics.
    ref_x = (dataset.tree.sample(2000).to(DEVICE)) @ true_feats

    vanilla_sae = MatryoshkaSAE(**vanilla_config).to(DEVICE)
    matryoshka_sae = MatryoshkaSAE(**matryoshka_config).to(DEVICE)

    for step, batch in tqdm(enumerate(dataloader), total=args.n_steps, desc="train"):
        batch = batch.to(DEVICE)
        matryoshka_sae.step(batch)
        vanilla_sae.step(batch)

    m_fvu, m_l0 = final_fvu(matryoshka_sae, ref_x)
    v_fvu, v_l0 = final_fvu(vanilla_sae, ref_x)
    print(f"\nMatryoshka: FVU={m_fvu:.4f}  L0={m_l0:.3f}")
    print(f"Vanilla:    FVU={v_fvu:.4f}  L0={v_l0:.3f}")

    # --- Cosine-similarity heatmaps: learned vs. ground-truth features ---
    matryoshka_perm = get_latent_perm(matryoshka_sae, dataset)
    vanilla_perm = get_latent_perm(vanilla_sae, dataset)
    tf_n = F.normalize(true_feats, dim=1)

    figs = {}
    figs["gt_feature_cosine"] = heatmap(
        (tf_n @ tf_n.T).cpu(), title="Ground-Truth Feature Cosine Similarity")

    m_dec = F.normalize(matryoshka_sae.W_dec.data, dim=1)[matryoshka_perm] @ tf_n.T
    v_dec = F.normalize(vanilla_sae.W_dec.data, dim=1)[vanilla_perm] @ tf_n.T
    figs["matryoshka_decoder_gt_cosine"] = heatmap(
        m_dec.cpu(), title="Matryoshka Decoder vs Ground-Truth",
        dim_names=("Matryoshka", "True Feature"))
    figs["vanilla_decoder_gt_cosine"] = heatmap(
        v_dec.cpu(), title="Vanilla Decoder vs Ground-Truth",
        dim_names=("Vanilla", "True Feature"))

    m_enc = F.normalize(matryoshka_sae.W_enc.data.T, dim=1)[matryoshka_perm] @ tf_n.T
    v_enc = F.normalize(vanilla_sae.W_enc.data.T, dim=1)[vanilla_perm] @ tf_n.T
    figs["matryoshka_encoder_gt_cosine"] = heatmap(
        m_enc.cpu(), title="Matryoshka Encoder vs Ground-Truth",
        dim_names=("Latent", "True Feature"))
    figs["vanilla_encoder_gt_cosine"] = heatmap(
        v_enc.cpu(), title="Vanilla Encoder vs Ground-Truth",
        dim_names=("Latent", "True Feature"))

    for name, fig in figs.items():
        fig.write_html(os.path.join(args.out, f"{name}.html"))
        try:
            fig.write_image(os.path.join(args.out, f"{name}.png"), scale=4)
        except Exception as e:  # noqa: BLE001
            print(f"  PNG export failed for {name}: {e}")
    print(f"\nSaved {len(figs)} figures (html+png) to {args.out}/")

    # Quantitative feature-recovery (decoder), the headline reproduction number.
    m_rec = feature_recovery(m_dec.cpu())
    v_rec = feature_recovery(v_dec.cpu())
    print("\n=== Feature recovery (decoder vs ground truth) ===")
    print(f"Matryoshka: mean={m_rec['mean_recovery']:.3f}  min={m_rec['min_recovery']:.3f}"
          f"  clean@0.9={m_rec['n_clean@0.9']}/{m_rec['n_features']}")
    print(f"Vanilla:    mean={v_rec['mean_recovery']:.3f}  min={v_rec['min_recovery']:.3f}"
          f"  clean@0.9={v_rec['n_clean@0.9']}/{v_rec['n_features']}")

    # Save artifacts so figures/metrics are reproducible without retraining.
    torch.save(
        {
            "true_feats": true_feats.cpu(),
            "matryoshka": {k: v.cpu() for k, v in matryoshka_sae.state_dict().items()},
            "vanilla": {k: v.cpu() for k, v in vanilla_sae.state_dict().items()},
            "matryoshka_perm": matryoshka_perm,
            "vanilla_perm": vanilla_perm,
            "metrics": {
                "matryoshka": {"fvu": m_fvu, "l0": m_l0, **m_rec},
                "vanilla": {"fvu": v_fvu, "l0": v_l0, **v_rec},
            },
            "config": {"matryoshka": matryoshka_config, "vanilla": vanilla_config,
                       "seed": args.seed},
        },
        os.path.join(args.out, "toy_checkpoint.pt"),
    )
    print(f"Saved checkpoint -> {args.out}/toy_checkpoint.pt")


if __name__ == "__main__":
    main()
