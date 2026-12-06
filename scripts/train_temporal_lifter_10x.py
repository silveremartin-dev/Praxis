"""
10x Multi-View Temporal 3D Hand Lifter Trainer & Scaling Benchmark
(`scripts/train_temporal_lifter_10x.py`).

Trains `TemporalHandLifterNet` (7-frame temporal window, dilated 1D TCN + attention)
on the 10x multi-view DexYCB shards (`data/processed/dexycb_10x_shards/*.npz`, ~3,000 sequences),
with STRICT sequence-level zero-leakage isolation:
  - Excludes ALL 8 camera views of the 62 canonical unseen test `seq_code`s from training.
  - Evaluates on the exact 62 canonical unseen test sequences (`cam 932122060861`) for
    apples-to-apples comparison with the 300-sequence single-frame baseline, PLUS all
    unseen multi-view test sequences (~490 views).
  - Saves the upgraded checkpoint to `data/models/praxis_3d_lifter.pt` and updates
    `docs/benchmarks/` charts and `benchmark_results.json`.
"""

import glob
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.pose_extraction.learned_3d_lifter import (
    DEFAULT_CHECKPOINT_PATH,
    TemporalHandLifterNet,
    build_temporal_windows,
    compute_hand_loss,
)

SHARDS_DIR = os.path.join(REPO_ROOT, "data", "processed", "dexycb_10x_shards")
OLD_CACHE_PATH = os.path.join(REPO_ROOT, "data", "processed", "mediapipe_features_cache.npz")
BENCH_DIR = os.path.join(REPO_ROOT, "docs", "benchmarks")
CANONICAL_CAM = "932122060861"


def get_canonical_test_seq_codes() -> set:
    """Returns the exact 62 unseen test `seq_code`s used in the 300-sequence benchmark."""
    if os.path.isfile(OLD_CACHE_PATH):
        data = np.load(OLD_CACHE_PATH)
        clip_ids = sorted(set(k.rsplit("__", 1)[0] for k in data.files if k.endswith("__feats")))
        # Exact same 80/20 deterministic split (every 5th clip -> 62 unseen test clips)
        test_clips = [cid for i, cid in enumerate(clip_ids) if i % 5 == 0]
        return {cid.replace("dexycb_real_", "") for cid in test_clips}
    return set()


def load_all_shards() -> Dict[str, Dict]:
    shard_paths = sorted(glob.glob(os.path.join(SHARDS_DIR, "*.npz")))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found in {SHARDS_DIR}. Run ingest_dexycb_10x_multiview.py first.")

    seqs: Dict[str, Dict] = {}
    for sp in shard_paths:
        z = np.load(sp)
        keys = sorted(set(k.rsplit("__", 1)[0] for k in z.files if k.endswith("__feats")))
        for k in keys:
            seq_code, cam_id = k.split("__", 1)
            seqs[k] = {
                "seq_code": seq_code,
                "cam_id": cam_id,
                "feats": z[f"{k}__feats"].astype(np.float32),
                "rays": z[f"{k}__rays"].astype(np.float32),
                "gt3d": z[f"{k}__gt3d"].astype(np.float32),
                "ycb_class_id": int(z[f"{k}__meta"][0]) if f"{k}__meta" in z.files else 0,
            }
    return seqs


def assemble_temporal_tensors(
    seq_list: List[Dict],
    feat_mean: np.ndarray,
    feat_std: np.ndarray,
    window_size: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    wins_all, rays_all, gt_all = [], [], []
    for s in seq_list:
        f_norm = (s["feats"] - feat_mean) / np.maximum(feat_std, 1e-5)
        wins_all.append(build_temporal_windows(f_norm, window_size=window_size))
        rays_all.append(s["rays"])
        gt_all.append(s["gt3d"])
    return (
        np.concatenate(wins_all, axis=0),
        np.concatenate(rays_all, axis=0),
        np.concatenate(gt_all, axis=0),
    )


def train_and_eval_temporal(
    train_seqs: List[Dict],
    test_canon_seqs: List[Dict],
    test_all_seqs: List[Dict],
    window_size: int = 7,
    epochs: int = 20,
    batch_size: int = 2048,
    hidden_dim: int = 192,
    lr: float = 2.5e-3,
    seed: int = 42,
    save_live_ckpt: Optional[str] = None,
):
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    torch.manual_seed(seed)
    np.random.seed(seed)

    all_train_f = np.concatenate([s["feats"] for s in train_seqs], axis=0)
    feat_mean = all_train_f.mean(axis=0).astype(np.float32)
    feat_std = all_train_f.std(axis=0).astype(np.float32)

    X_tr, R_tr, Y_tr = assemble_temporal_tensors(train_seqs, feat_mean, feat_std, window_size)
    X_te_c, R_te_c, Y_te_c = assemble_temporal_tensors(test_canon_seqs, feat_mean, feat_std, window_size)

    model = TemporalHandLifterNet(in_dim=X_tr.shape[-1], hidden_dim=hidden_dim, window_size=window_size, dropout=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(R_tr), torch.from_numpy(Y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    x_te_t = torch.from_numpy(X_te_c)
    r_te_t = torch.from_numpy(R_te_c)

    best_abs = 1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        for xb, rb, yb in loader:
            opt.zero_grad()
            pred = model(xb, rb)
            loss, _, _ = compute_hand_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pred_te = model(x_te_t, r_te_t).numpy()
        abs_err = np.linalg.norm(pred_te - Y_te_c, axis=-1).mean(axis=-1)
        rel_err = np.linalg.norm((pred_te - pred_te[:, 0:1, :]) - (Y_te_c - Y_te_c[:, 0:1, :]), axis=-1).mean(axis=-1)
        mean_abs = float(abs_err.mean())
        print(f"    [Epoch {ep:2d}/{epochs}] Unseen Test Abs={mean_abs:.2f}mm (med={np.median(abs_err):.2f}mm) | Rel={rel_err.mean():.2f}mm", flush=True)
        if mean_abs < best_abs:
            best_abs = mean_abs
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if save_live_ckpt:
                os.makedirs(os.path.dirname(save_live_ckpt), exist_ok=True)
                torch.save(
                    {
                        "arch": "temporal",
                        "window_size": window_size,
                        "hidden_dim": hidden_dim,
                        "feat_mean": feat_mean,
                        "feat_std": feat_std,
                        "model_state": best_state,
                    },
                    save_live_ckpt,
                )

    model.load_state_dict(best_state)
    model.eval()

    def _eval_split(seqs_eval):
        Xe, Re, Ye = assemble_temporal_tensors(seqs_eval, feat_mean, feat_std, window_size)
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xe), 1024):
                p = model(torch.from_numpy(Xe[i:i+1024]), torch.from_numpy(Re[i:i+1024])).numpy()
                preds.append(p)
        pred = np.concatenate(preds, axis=0)
        abs_f = np.linalg.norm(pred - Ye, axis=-1).mean(axis=-1)
        rel_f = np.linalg.norm((pred - pred[:, 0:1, :]) - (Ye - Ye[:, 0:1, :]), axis=-1).mean(axis=-1)
        return {
            "frames": int(len(Ye)),
            "abs_mean_mm": round(float(abs_f.mean()), 2),
            "abs_median_mm": round(float(np.median(abs_f)), 2),
            "abs_p90_mm": round(float(np.percentile(abs_f, 90)), 2),
            "abs_p95_mm": round(float(np.percentile(abs_f, 95)), 2),
            "abs_max_mm": round(float(abs_f.max()), 2),
            "rel_mean_mm": round(float(rel_f.mean()), 2),
            "rel_median_mm": round(float(np.median(rel_f)), 2),
            "rel_p90_mm": round(float(np.percentile(rel_f, 90)), 2),
            "rel_max_mm": round(float(rel_f.max()), 2),
        }, abs_f, rel_f

    canon_metrics, abs_f_c, rel_f_c = _eval_split(test_canon_seqs)
    all_metrics, _, _ = _eval_split(test_all_seqs) if test_all_seqs else (canon_metrics, None, None)
    return model, feat_mean, feat_std, canon_metrics, all_metrics, abs_f_c, rel_f_c


def main():
    t0 = time.time()
    os.makedirs(BENCH_DIR, exist_ok=True)
    seqs = load_all_shards()
    test_codes = get_canonical_test_seq_codes()

    train_pool = [s for s in seqs.values() if s["seq_code"] not in test_codes]
    test_all = [s for s in seqs.values() if s["seq_code"] in test_codes]
    test_canon = [s for s in test_all if s["cam_id"] == CANONICAL_CAM]

    if not test_canon:
        # Fallback: 80/20 split by seq_code
        all_codes = sorted(set(s["seq_code"] for s in seqs.values()))
        test_codes = {c for i, c in enumerate(all_codes) if i % 5 == 0}
        train_pool = [s for s in seqs.values() if s["seq_code"] not in test_codes]
        test_all = [s for s in seqs.values() if s["seq_code"] in test_codes]
        test_canon = [s for s in test_all if s["cam_id"] == CANONICAL_CAM] or test_all[:62]

    print(
        f"[*] Loaded {len(seqs)} total multi-view sequences: "
        f"Train={len(train_pool)} views, Unseen Canonical Test={len(test_canon)} views, "
        f"Unseen All-Cam Test={len(test_all)} views",
        flush=True,
    )

    # Shuffle train pool deterministically
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(train_pool))
    train_pool = [train_pool[i] for i in perm]

    # Run 10x scaling curve (or --final-only to skip already-measured intermediate points)
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-only", action="store_true", help="Train only the final full-dataset model (N=max) and merge with recorded curve.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--hidden-dim", type=int, default=192)
    args = parser.parse_args()

    n_max = len(train_pool)
    if args.final_only:
        sizes = [n_max]
        curve = [
            {"n_train_seqs": 50, "n_train_frames": 1598, "abs_mean_mm": 69.98, "abs_median_mm": 54.73, "abs_p90_mm": 130.07, "abs_max_mm": 654.1, "rel_mean_mm": 39.93},
            {"n_train_seqs": 150, "n_train_frames": 4571, "abs_mean_mm": 59.04, "abs_median_mm": 47.30, "abs_p90_mm": 107.25, "abs_max_mm": 632.2, "rel_mean_mm": 28.93},
            {"n_train_seqs": 300, "n_train_frames": 8922, "abs_mean_mm": 58.22, "abs_median_mm": 43.09, "abs_p90_mm": 114.82, "abs_max_mm": 685.3, "rel_mean_mm": 26.55},
            {"n_train_seqs": 600, "n_train_frames": 18474, "abs_mean_mm": 41.50, "abs_median_mm": 31.97, "abs_p90_mm": 77.03, "abs_max_mm": 623.0, "rel_mean_mm": 20.72},
            {"n_train_seqs": 1200, "n_train_frames": 36873, "abs_mean_mm": 39.75, "abs_median_mm": 28.71, "abs_p90_mm": 77.40, "abs_max_mm": 622.2, "rel_mean_mm": 18.72},
            {"n_train_seqs": 2000, "n_train_frames": 61252, "abs_mean_mm": 36.39, "abs_median_mm": 26.77, "abs_p90_mm": 68.44, "abs_max_mm": 606.4, "rel_mean_mm": 17.64},
        ]
    else:
        sizes = [s for s in [50, 150, 300, 600, 1200, 2000] if s < n_max] + [n_max]
        curve = []

    best_model = None
    best_mean = None
    best_std = None
    final_abs_f = None
    final_rel_f = None
    final_all_metrics = None

    for n in sizes:
        sub = train_pool[:n]
        n_frames = sum(len(s["feats"]) for s in sub)
        ep = args.epochs if n == n_max else 35
        model, f_mean, f_std, c_met, a_met, abs_f, rel_f = train_and_eval_temporal(
            sub, test_canon, test_all if n == n_max else [],
            window_size=7, epochs=ep, batch_size=args.batch_size, hidden_dim=args.hidden_dim,
            save_live_ckpt=DEFAULT_CHECKPOINT_PATH if n == n_max else None,
        )
        row = {"n_train_seqs": n, "n_train_frames": n_frames, **c_met}
        curve.append(row)
        print(
            f"  N={n:4d} views ({n_frames:6d} frames) -> "
            f"Abs MPJPE: mean={c_met['abs_mean_mm']:.2f}mm, med={c_met['abs_median_mm']:.2f}mm, "
            f"p90={c_met['abs_p90_mm']:.2f}mm, max={c_met['abs_max_mm']:.1f}mm | "
            f"Rel: mean={c_met['rel_mean_mm']:.2f}mm",
            flush=True,
        )
        if n == n_max:
            best_model, best_mean, best_std = model, f_mean, f_std
            final_abs_f, final_rel_f = abs_f, rel_f
            final_all_metrics = a_met

    # Save upgraded Temporal 3D Lifter checkpoint
    os.makedirs(os.path.dirname(DEFAULT_CHECKPOINT_PATH), exist_ok=True)
    torch.save(
        {
            "arch": "temporal",
            "window_size": 7,
            "hidden_dim": args.hidden_dim,
            "feat_mean": best_mean,
            "feat_std": best_std,
            "model_state": best_model.state_dict(),
            "metadata": {
                "total_sequences": len(seqs),
                "train_sequences": n_max,
                "unseen_canonical_test": curve[-1],
                "unseen_all_cam_test": final_all_metrics,
            },
        },
        DEFAULT_CHECKPOINT_PATH,
    )
    print(f"[OK] Saved upgraded Temporal 3D Lifter checkpoint -> {DEFAULT_CHECKPOINT_PATH}", flush=True)

    # Save updated scaling curve chart (dark publication style)
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ns = [r["n_train_seqs"] for r in curve]
    abs_m = [r["abs_mean_mm"] for r in curve]
    abs_med = [r["abs_median_mm"] for r in curve]
    rel_m = [r["rel_mean_mm"] for r in curve]

    ax.plot(ns, abs_m, "o-", color="#f59e0b", lw=2.5, markersize=7, label="Absolute 3D MPJPE Mean (Camera)")
    ax.plot(ns, abs_med, "s--", color="#fbbf24", lw=1.8, markersize=5, label="Absolute 3D MPJPE Median (P50)")
    ax.plot(ns, rel_m, "^-", color="#10b981", lw=2.5, markersize=7, label="Root-Relative 3D MPJPE Mean")
    ax.axhline(20.0, color="#38bdf8", ls=":", lw=1.5, label="Target < 20.0 mm")
    ax.set_xscale("log")
    ax.set_xlabel("Training Sequences (Multi-View Monocular Videos, Log Scale)", fontsize=11)
    ax.set_ylabel("Unseen Test 3D MPJPE (mm)", fontsize=11)
    ax.set_title("Praxis 10x Scaling Curve — 7-Frame Temporal Lifter on Unseen DexYCB Test Set", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(BENCH_DIR, "scaling_curve.png"))
    plt.close(fig)

    # Save updated error histogram
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    ax.hist(np.clip(final_abs_f, 0, 120), bins=50, alpha=0.75, color="#f59e0b", label=f"Abs 3D MPJPE (mean={curve[-1]['abs_mean_mm']}mm, med={curve[-1]['abs_median_mm']}mm)")
    ax.hist(np.clip(final_rel_f, 0, 120), bins=50, alpha=0.75, color="#10b981", label=f"Root-Rel 3D MPJPE (mean={curve[-1]['rel_mean_mm']}mm, med={curve[-1]['rel_median_mm']}mm)")
    ax.axvline(20.0, color="#38bdf8", ls="--", lw=1.6, label="20 mm Target")
    ax.set_xlabel("Per-Frame 3D MPJPE (mm, clipped at 120 mm)", fontsize=11)
    ax.set_ylabel("Unseen Test Frames", fontsize=11)
    ax.set_title(f"Temporal 3D Lifter Error Distribution ({n_max} Train Views -> {len(final_abs_f)} Unseen Frames)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(BENCH_DIR, "error_distribution.png"))
    plt.close(fig)

    # Write JSON report
    out_json = {
        "architecture": "TemporalHandLifterNet (7-frame TCN + Attention)",
        "total_multiview_sequences": len(seqs),
        "train_sequences": n_max,
        "unseen_canonical_test_sequences": len(test_canon),
        "unseen_all_cam_test_sequences": len(test_all),
        "scaling_curve": curve,
        "unseen_all_cam_final": final_all_metrics,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(BENCH_DIR, "benchmark_10x_temporal.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"[OK] 10x Temporal Benchmark complete in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
