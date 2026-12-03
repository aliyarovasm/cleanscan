"""Does training on more data beat zero-shot? Sink, bin and head-covering probes; glove check.

    uv run --project edge python ml/fetch_data.py          # once: download images
    uv run --project edge python ml/probe_experiments.py [--recordings data/recordings]

Method: a residual linear probe on frozen SigLIP 2 image embeddings,
    P(bad) = sigmoid(a * zero_shot_logit + w . embedding + b)
where zero_shot_logit = log P(bad prompts) - log P(good prompts). The weights
w are L2-regularised towards 0, so with little data the probe stays close to
(calibrated) zero-shot, and with more data it corrects zero-shot's mistakes.

Every number printed is on images the probe was not trained on: k-fold
cross-validation within a dataset, or a different dataset altogether. The
optional --recordings are handheld test videos from a home kitchen, labelled
below by frame number; they show the tester, so they are private and not part
of the repo.

Result (ml/EVAL.md): the probes do not beat zero-shot on kitchen footage, so
CleanScan ships zero-shot. Results are written to ml/results.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from eval_head_cover import collect_crops

from cleanscan_edge.detectors.person_checks import BARE, BARE_HANDS, COVERED, GLOVED, HANDS_HIDDEN
from cleanscan_edge.detectors.zero_shot import ZeroShotModel
from cleanscan_edge.detectors.zone_state import PROMPTS

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LAMBDAS = [0.01, 0.1, 1.0, 10.0]  # L2 strengths tried by inner cross-validation


# Hand labels for the handheld recordings: frame ranges (inclusive) at 5 fps.
# Frames where the camera swings between scenes are left out ("skip").
RECORDING_LABELS = {
    "handheld_1.mp4": {
        "sink_dishes": [(150, 182), (278, 342)],
        "bin_full": [(382, 510)],
        "skip": [(136, 149), (183, 189), (266, 277), (343, 349), (370, 381), (511, 517)],
    },
    "handheld_2.mp4": {
        "sink_dishes": [(88, 112), (160, 208), (344, 376)],
        "bin_full": [(272, 296)],
        "skip": [
            (80, 87),
            (113, 119),
            (152, 159),
            (209, 223),
            (264, 271),
            (297, 303),
            (336, 343),
            (377, 383),
        ],
    },
}


def recording_label(name: str, i: int) -> str:
    for label, ranges in RECORDING_LABELS[name].items():
        if any(lo <= i <= hi for lo, hi in ranges):
            return label
    return "other"


class Embedder:
    def __init__(self) -> None:
        self.model = ZeroShotModel()
        self.text = {kind: self.model.embed_text(bad + good) for kind, (bad, good) in PROMPTS.items()}
        self.n_bad = {kind: len(bad) for kind, (bad, _) in PROMPTS.items()}

    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(images), 32):
            out.append(self.model.embed_images(images[i : i + 32]).float().cpu().numpy())
        return np.concatenate(out)

    def zero_shot_logit(self, emb: np.ndarray, kind: str) -> np.ndarray:
        probs = self.model.probs_from_embeddings(torch.from_numpy(emb).to(self.model.device), self.text[kind])
        probs = probs.double().numpy()
        bad = probs[:, : self.n_bad[kind]].sum(1)
        return np.log(bad + 1e-9) - np.log(1 - bad + 1e-9)


def load_images(paths: list[Path]) -> list[np.ndarray]:
    images = []
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(p)
        images.append(im)
    return images


def fit(emb: np.ndarray, zs: np.ndarray, y: np.ndarray, lam: float) -> dict:
    """Class-balanced logistic regression on [zs, emb] with L2 on the embedding weights only."""
    x = torch.from_numpy(emb).double()
    z = torch.from_numpy(zs).double()
    t = torch.from_numpy(y).double()
    pos = t.mean().clamp(0.05, 0.95)
    weight = torch.where(t > 0, 0.5 / pos, 0.5 / (1 - pos))
    w = torch.zeros(x.shape[1], dtype=torch.double, requires_grad=True)
    a = torch.ones(1, dtype=torch.double, requires_grad=True)
    b = torch.zeros(1, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([w, a, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logit = a * z + x @ w + b
        loss = (
            weight * torch.nn.functional.binary_cross_entropy_with_logits(logit, t, reduction="none")
        ).mean()
        loss = loss + lam * (w @ w) / len(t)
        loss.backward()
        return loss

    opt.step(closure)
    return {"w": w.detach().numpy(), "a": a.item(), "b": b.item(), "lambda": lam}


def predict(probe: dict, emb: np.ndarray, zs: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(probe["a"] * zs + emb @ probe["w"] + probe["b"])))


def folds(n: int, k: int, seed: int = 0) -> list[np.ndarray]:
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return [np.array(idx[i::k]) for i in range(k)]


def fit_cv(emb: np.ndarray, zs: np.ndarray, y: np.ndarray) -> dict:
    """Pick the L2 strength by inner 4-fold CV (balanced accuracy), then fit on everything."""
    best, best_lam = -1.0, LAMBDAS[-1]
    for lam in LAMBDAS:
        scores = []
        for test in folds(len(y), 4, seed=1):
            train = np.setdiff1d(np.arange(len(y)), test)
            if len(set(y[train])) < 2:
                continue
            p = predict(fit(emb[train], zs[train], y[train], lam), emb[test], zs[test])
            scores.append(balanced_accuracy(y[test], p >= 0.5))
        if scores and np.mean(scores) > best:
            best, best_lam = float(np.mean(scores)), lam
    return fit(emb, zs, y, best_lam)


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    accs = [float((pred[y == c] == bool(c)).mean()) for c in (0, 1) if (y == c).any()]
    return float(np.mean(accs))


def report(name: str, y: np.ndarray, p_zero: np.ndarray, p_probe: np.ndarray | None) -> dict:
    row = {"test": name, "n": int(len(y)), "positives": int(y.sum())}
    for method, p in (("zero_shot", p_zero), ("probe", p_probe)):
        if p is None:
            continue
        pred = p >= 0.5
        row[method] = {
            "accuracy": round(float((pred == y.astype(bool)).mean()), 3),
            "balanced_accuracy": round(balanced_accuracy(y, pred), 3),
            "caught": f"{int((pred & (y > 0)).sum())}/{int(y.sum())}",
            "false_alarms": f"{int((pred & (y == 0)).sum())}/{int((y == 0).sum())}",
        }
    zs, pr = row.get("zero_shot", {}), row.get("probe", {})
    print(
        f"  {name:52} n={len(y):3}  zero-shot acc {zs.get('accuracy', 0):.0%} "
        f"(caught {zs.get('caught')}, false alarms {zs.get('false_alarms')})"
        + (
            f"  | probe acc {pr['accuracy']:.0%} (caught {pr['caught']}, false alarms {pr['false_alarms']})"
            if pr
            else ""
        )
    )
    return row


def cross_validate(emb: np.ndarray, zs: np.ndarray, y: np.ndarray, k: int = 5) -> np.ndarray:
    p = np.zeros(len(y))
    for test in folds(len(y), k):
        train = np.setdiff1d(np.arange(len(y)), test)
        p[test] = predict(fit_cv(emb[train], zs[train], y[train]), emb[test], zs[test])
    return p


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def recording_frames(folder: Path, step: int = 2) -> tuple[list[np.ndarray], list[str]]:
    images, labels = [], []
    for name in RECORDING_LABELS:
        cap = cv2.VideoCapture(str(folder / name))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            label = recording_label(name, i)
            if i % step == 0 and label != "skip":
                images.append(frame)
                labels.append(label)
            i += 1
    return images, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recordings", type=Path, help="Folder with the private handheld test videos.")
    args = parser.parse_args()
    emb = Embedder()
    results: dict = {"bin": [], "sink": [], "gloves": []}
    rec = recording_frames(args.recordings) if args.recordings else None
    rec_emb = emb.embed(rec[0]) if rec else None

    # ---- Bins: akirsch1/waste-bin-dataset (simulated + real), full vs empty/half-full.
    rows = [r for r in csv.DictReader((DATA / "manifest.csv").open()) if r["topic"] == "bin"]
    real = [r for r in rows if r["detail"].startswith("real/")]
    sim = [r for r in rows if r["detail"].startswith("simulated/")]
    print("\nBin full? (positive = full)")
    e_real, e_sim = (emb.embed(load_images([DATA / r["path"] for r in rs])) for rs in (real, sim))
    y_real = np.array([r["label"] == "full" for r in real], dtype=float)
    y_sim = np.array([r["label"] == "full" for r in sim], dtype=float)
    z_real, z_sim = emb.zero_shot_logit(e_real, "bin"), emb.zero_shot_logit(e_sim, "bin")
    sim_probe = fit_cv(e_sim, z_sim, y_sim)
    results["bin"].append(
        report(
            "real bins, probe trained on simulated only",
            y_real,
            sigmoid(z_real),
            predict(sim_probe, e_real, z_real),
        )
    )
    p_cv = np.zeros(len(y_real))
    for test in folds(len(y_real), 5):
        train = np.setdiff1d(np.arange(len(y_real)), test)
        probe = fit_cv(
            np.concatenate([e_sim, e_real[train]]),
            np.concatenate([z_sim, z_real[train]]),
            np.concatenate([y_sim, y_real[train]]),
        )
        p_cv[test] = predict(probe, e_real[test], z_real[test])
    results["bin"].append(
        report("real bins, 5-fold CV (simulated + 4/5 real)", y_real, sigmoid(z_real), p_cv)
    )
    bin_probe = fit_cv(
        np.concatenate([e_sim, e_real]), np.concatenate([z_sim, z_real]), np.concatenate([y_sim, y_real])
    )
    if rec:
        mask = np.array([lab == "bin_full" for lab in rec[1]])
        z = emb.zero_shot_logit(rec_emb[mask], "bin")
        results["bin"].append(
            report(
                "handheld recordings: full bins",
                np.ones(mask.sum()),
                sigmoid(z),
                predict(bin_probe, rec_emb[mask], z),
            )
        )

    # ---- Sinks: hand-labelled Commons photos, dishes vs clear.
    rows = list(csv.DictReader((ROOT / "ml" / "labels" / "sink.csv").open()))
    e_sink = emb.embed(load_images([DATA / r["path"] for r in rows]))
    y_sink = np.array([r["label"] == "dishes" for r in rows], dtype=float)
    z_sink = emb.zero_shot_logit(e_sink, "sink")
    print("\nSink not cleared? (positive = dishes left)")
    results["sink"].append(
        report("Commons sinks, 5-fold CV", y_sink, sigmoid(z_sink), cross_validate(e_sink, z_sink, y_sink))
    )
    sink_probe = fit_cv(e_sink, z_sink, y_sink)  # trained on all Commons sinks, tested on the recordings
    if rec:
        mask = np.array([lab == "sink_dishes" for lab in rec[1]])
        z = emb.zero_shot_logit(rec_emb[mask], "sink")
        results["sink"].append(
            report(
                "handheld recordings: sink with food left (probe: Commons only)",
                np.ones(mask.sum()),
                sigmoid(z),
                predict(sink_probe, rec_emb[mask], z),
            )
        )

    # ---- Gloves: zero-shot check on hand-labelled Commons photos (no training).
    rows = list(csv.DictReader((ROOT / "ml" / "labels" / "gloves.csv").open()))
    e_gl = emb.embed(load_images([DATA / r["path"] for r in rows]))
    text = emb.model.embed_text(BARE_HANDS + GLOVED + HANDS_HIDDEN)
    probs = emb.model.probs_from_embeddings(torch.from_numpy(e_gl).to(emb.model.device), text).numpy()
    p_bare = probs[:, : len(BARE_HANDS)].sum(1)
    y_gl = np.array([r["label"] == "bare" for r in rows], dtype=float)
    print("\nGloves: bare hands flagged? (positive = bare hands)")
    results["gloves"].append(report("Commons close-ups of hands (zero-shot only)", y_gl, p_bare, None))

    # ---- Head covering: leave-one-clip-out on the hand-labelled CCTV head crops.
    labels = yaml.safe_load((ROOT / "ml" / "head_cover_labels.yaml").read_text())
    crops = collect_crops(labels)
    e_head = emb.embed([c[3] for c in crops])
    text = emb.model.embed_text(BARE + COVERED)
    probs = (
        emb.model.probs_from_embeddings(torch.from_numpy(e_head).to(emb.model.device), text).double().numpy()
    )
    p_bare = probs[:, : len(BARE)].sum(1)
    z_head = np.log(p_bare + 1e-9) - np.log(1 - p_bare + 1e-9)
    y_head = np.array([c[2] for c in crops], dtype=float)
    clips = np.array([c[0] for c in crops])
    p_loco = np.zeros(len(y_head))
    for clip in sorted(set(clips)):
        test = clips == clip
        p_loco[test] = predict(
            fit_cv(e_head[~test], z_head[~test], y_head[~test]), e_head[test], z_head[test]
        )
    print("\nHead bare? (positive = bare head)")
    results["head"] = [report("demo CCTV head crops, leave-one-clip-out", y_head, p_bare, p_loco)]

    (ROOT / "ml" / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
