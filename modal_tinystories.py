"""Reproduce the TinyStories Matryoshka-vs-vanilla SAE comparison on Modal.

Paper: Bussmann, Nabeshima, Karvonen & Nanda (2025),
"Learning Multi-Level Features with Matryoshka Sparse Autoencoders".

Exact paper setup used here:
  - Model:   `tinymodel` (noanabeshima/tinymodel) - 4-layer, d_model=768, ReLU,
             no layernorm, 10k vocab, trained 3 epochs on TinyStories V2.
             Requires Python 3.11/3.12, so the image pins 3.11.
  - Site:    residual stream at layer 3 (`forward(return_idx=3)` = resid pre-attn,
             the "Ra3" site; this is the layer the paper uses in its TinyStories
             residual examples). Configurable via --layer.
  - Data:    noanabeshima/TinyModelTokIds (pre-tokenized; the README recommends
             this exact dataset for collecting SAE activations).
  - SAE:     25k latents (the paper's TinyStories Matryoshka dictionary size),
             compared against a 25k vanilla SAE (n_prefixes=1). Shared sae.py.

Pipeline (all on Modal, 3xH100 available):
  1. cache_activations  -> writes an fp16 memmap of residual activations to a Volume
  2. train_sae          -> trains one SAE config; fanned out (one per GPU) by `main`
  3. main               -> caches once, trains Matryoshka + vanilla in parallel,
                           prints the reconstruction/sparsity comparison.

Usage:
  modal run modal_tinystories.py                  # full default run
  modal run modal_tinystories.py --tokens 5000000 # quick smoke-scale run
  modal run modal_tinystories.py --only-cache     # just build the activation cache
"""

import os

import modal

# ---------------------------------------------------------------------------
# Image / volume
# ---------------------------------------------------------------------------
image = (
    modal.Image.debian_slim(python_version="3.11")
    # Pin tinymodel exactly and let it pull its own compatible deps (torch>=2.3.1,
    # datasets<3.0, huggingface-hub<0.24, transformers, einops, numpy<2, unidecode).
    # Unpinned `datasets`/`huggingface_hub` float to majors that conflict with
    # tinymodel and make pip silently fall back to the empty 0.1 stub. scipy is the
    # only extra dep our code needs on top of tinymodel's.
    .pip_install(
        "tinymodel==0.1.2.2.post9",
        "scipy",
    )
    # sae.py is the shared Matryoshka implementation from the toy repro.
    .add_local_file(
        os.path.join(os.path.dirname(__file__), "sae.py"), "/root/sae.py"
    )
)

app = modal.App("matryoshka-tinystories")
vol = modal.Volume.from_name("matryoshka-acts", create_if_missing=True)
VOL_PATH = "/cache"

D_MODEL = 768
SEQ_LEN = 256
ACTS_FILE = "resid_acts.fp16.npy"  # memmap of shape (n_tokens, D_MODEL)
META_FILE = "resid_acts.meta.json"


# ---------------------------------------------------------------------------
# 1. Activation caching
# ---------------------------------------------------------------------------
@app.function(image=image, gpu="H100", volumes={VOL_PATH: vol}, timeout=60 * 60 * 4)
def cache_activations(layer: int = 3, tokens: int = 30_000_000, batch_seqs: int = 256):
    """Collect residual-stream activations and write them to a memmap on the Volume."""
    import json

    import numpy as np
    import torch
    from datasets import load_dataset
    from tinymodel import TinyModel
    from tqdm import tqdm

    meta_path = os.path.join(VOL_PATH, META_FILE)
    acts_path = os.path.join(VOL_PATH, ACTS_FILE)
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        if meta.get("layer") == layer and meta.get("n_tokens", 0) >= tokens:
            print(f"Cache already has {meta['n_tokens']:,} tokens at layer {layer}; skipping.")
            return meta

    device = "cuda"
    lm = TinyModel().to(device).eval()

    # Pre-tokenized TinyStories ids (recommended by the tinymodel README).
    ds = load_dataset("noanabeshima/TinyModelTokIds", split="train", streaming=True)

    def detect_col(example):
        for k, v in example.items():
            if isinstance(v, (list, tuple)) and len(v) > 0 and isinstance(v[0], int):
                return k
        raise RuntimeError(f"Could not find a token-id column in {list(example.keys())}")

    first = next(iter(ds))
    col = detect_col(first)
    print(f"Using dataset column '{col}'. Caching ~{tokens:,} tokens from layer {layer}.")

    # Pre-allocate the memmap (slightly oversized; we trim in metadata).
    acts_mm = np.lib.format.open_memmap(
        acts_path, mode="w+", dtype=np.float16, shape=(tokens + SEQ_LEN * batch_seqs, D_MODEL)
    )

    written = 0
    buf, buf_lens = [], []
    pbar = tqdm(total=tokens, desc="cache acts")

    def flush(buf, buf_lens):
        nonlocal written
        # Right-pad sequences to a common length, run model, keep real tokens only.
        maxlen = max(buf_lens)
        toks = torch.zeros(len(buf), maxlen, dtype=torch.long)
        for i, s in enumerate(buf):
            toks[i, : len(s)] = torch.tensor(s[:maxlen])
        toks = toks.to(device)
        with torch.no_grad():
            acts = lm.forward(toks, return_idx=layer)  # (b, seq, d_model)
        acts = acts.float().cpu().numpy().astype(np.float16)
        for i, n in enumerate(buf_lens):
            n = min(n, maxlen)
            chunk = acts[i, :n]
            acts_mm[written : written + n] = chunk
            written += n

    for ex in ds:
        seq = ex[col][:SEQ_LEN]
        if len(seq) == 0:
            continue
        buf.append(seq)
        buf_lens.append(len(seq))
        if len(buf) >= batch_seqs:
            before = written
            flush(buf, buf_lens)
            pbar.update(written - before)
            buf, buf_lens = [], []
        if written >= tokens:
            break
    if buf:
        flush(buf, buf_lens)
    pbar.close()

    acts_mm.flush()
    meta = {"layer": layer, "n_tokens": int(written), "d_model": D_MODEL,
            "dtype": "float16", "file": ACTS_FILE}
    json.dump(meta, open(meta_path, "w"))
    vol.commit()
    print(f"Wrote {written:,} token activations -> {acts_path}")
    return meta


# ---------------------------------------------------------------------------
# 2. SAE training (one config; fanned out across GPUs by `main`)
# ---------------------------------------------------------------------------
@app.function(image=image, gpu="H100", volumes={VOL_PATH: vol}, timeout=60 * 60 * 6)
def train_sae(config: dict, n_steps: int = 30_000, batch_size: int = 4096,
              eval_tokens: int = 500_000):
    """Train a single SAE (Matryoshka or vanilla) on the cached residual activations."""
    import json

    import numpy as np
    import torch

    import sys
    sys.path.insert(0, "/root")
    from sae import MatryoshkaSAE

    meta = json.load(open(os.path.join(VOL_PATH, META_FILE)))
    n_tokens, d_model = meta["n_tokens"], meta["d_model"]
    acts = np.load(os.path.join(VOL_PATH, ACTS_FILE), mmap_mode="r")
    acts = acts[:n_tokens]
    device = "cuda"

    train_n = n_tokens - eval_tokens
    name = config.pop("name")
    print(f"[{name}] training on {train_n:,} tokens, dict={config['n_latents']}, "
          f"n_prefixes={config['n_prefixes']}, {n_steps} steps")

    sae = MatryoshkaSAE(d_model=d_model, n_steps=n_steps, **config).to(device)

    def get_batch(lo, hi):
        idx = np.random.randint(lo, hi, size=batch_size)
        return torch.from_numpy(np.array(acts[idx])).float().to(device)

    from tqdm import tqdm
    for step in tqdm(range(n_steps), desc=name):
        sae.step(get_batch(0, train_n))

    # --- Eval on held-out tokens: FVU, L0, dead-feature fraction ---
    @torch.no_grad()
    def evaluate():
        import torch.nn.functional as F
        tot_var = err = l0 = seen = 0.0
        alive = torch.zeros(config["n_latents"], device=device, dtype=torch.bool)
        for lo in range(train_n, n_tokens, batch_size):
            hi = min(lo + batch_size, n_tokens)
            x = torch.from_numpy(np.array(acts[lo:hi])).float().to(device)
            xn = sae.normalizer.normalize(x, update=False)
            a = F.relu(xn @ sae.W_enc + sae.b_enc)
            pred = a @ sae.W_dec + sae.b_dec
            err += ((pred - xn) ** 2).sum().item()
            tot_var += ((xn - xn.mean(0, keepdim=True)) ** 2).sum().item()
            l0 += (a > 0).float().sum().item()
            alive |= (a > 0).any(0)
            seen += x.shape[0]
        return {
            "fvu": err / tot_var,
            "l0": l0 / seen,
            "dead_frac": 1 - alive.float().mean().item(),
        }

    metrics = evaluate()
    print(f"[{name}] FVU={metrics['fvu']:.4f}  L0={metrics['l0']:.2f}  "
          f"dead={metrics['dead_frac']:.3f}")

    ckpt = os.path.join(VOL_PATH, f"sae_{name}.pt")
    torch.save({"state_dict": {k: v.cpu() for k, v in sae.state_dict().items()},
                "config": config, "metrics": metrics, "n_steps": n_steps}, ckpt)
    vol.commit()
    return {"name": name, **metrics}


# ---------------------------------------------------------------------------
# 3. Orchestrator
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(layer: int = 3, tokens: int = 30_000_000, n_steps: int = 30_000,
         n_latents: int = 25_000, target_l0: float = 30.0, lr: float = 1e-3,
         only_cache: bool = False):
    print(f"== Caching residual activations (layer {layer}, ~{tokens:,} tokens) ==")
    cache_activations.remote(layer=layer, tokens=tokens)
    if only_cache:
        return

    base = {
        "n_latents": n_latents,
        "target_l0": target_l0,
        "lr": lr,  # ~1e-3 for real activations; the 3e-2 toy default kills features
        "sparsity_type": "l1",
        "starting_sparsity_loss_scale": 0.2,
    }
    configs = [
        {**base, "name": "matryoshka", "n_prefixes": 10, "permute_latents": True},
        {**base, "name": "vanilla", "n_prefixes": 1, "permute_latents": False},
    ]

    print(f"== Training {len(configs)} SAEs in parallel (one H100 each) ==")
    results = list(train_sae.starmap([(c, n_steps) for c in configs]))

    print("\n=== TinyStories SAE comparison (layer %d residual) ===" % layer)
    print(f"{'model':<12}{'FVU':>10}{'L0':>10}{'dead_frac':>12}")
    for r in results:
        print(f"{r['name']:<12}{r['fvu']:>10.4f}{r['l0']:>10.2f}{r['dead_frac']:>12.3f}")
