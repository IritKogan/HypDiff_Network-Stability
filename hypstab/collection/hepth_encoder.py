"""HepTh pilot: encoder trained for the recovery task (students + second chat 2026-12-11). No diffusion here.

The same encoder is (a) the "encoder only" baseline and (b) later the frozen encoder of the conditional diffusion.

EXAMPLES (hypstab.collection.hepth): one example = one centre (a window paper with >= 1 removed citation) in one
damaged window. Everything is built from the window itself, i.e. from data up to the END OF THAT WINDOW (labels
included; the citation time is the month of the citing paper - documented assumption). Full-data checks are only
reported, never used.
  - train: every TRAINING window x encoder_training.train_series damages; each damage alternates the attacks
    (series s -> attacks[s % len(attacks)]) and draws its level uniformly from damage.levels
    (SeedSequence([example_seed, window, series])); at most max_centres_per_damage centres, drawn uniformly from the
    centres with a removed citation (the same knowledge as m).
  - validation (early stopping and report): every VALIDATION window x val_series x attacks x report_levels;
    at most val_max_centres_per_damage centres per damage. Early stopping uses primary_level only.
LOSS: BCE over the centre's candidates only - positives = label 1 (its removed citations inside the neighbourhood),
negatives = label 0; NEUTRAL candidates (label -1) are never in the loss; each group's BCE is its own mean over the
batch (as Decision 14). Examples without a covered positive are left out of the loss (counted).
EVALUATION per example: score = Fermi-Dirac logit; add k = min(m, candidates) pairs. Reported: expected hits under
uniform tie-breaking (exact) AND one real repair with a recorded tie seed (the added pairs are saved, neutral ones
flagged). Recovery = hits / ALL removed citations (uncovered ones count as not recovered), pooled over centres and
windows, also per window. The same examples / candidates / k go to every baseline (Adamic-Adar, common neighbours,
random).
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from hypstab.collection import hepth as H
from hypstab.collection.data import EIGENSOLVER_COUNTS, node_features
from hypstab.config import ConfigError
from hypstab.collection.hepth import EncoderTrainingSection  # noqa: F401  (re-export)
from hypstab.models.hgcn import normalized_adjacency
from hypstab.training.autoencoder import build_autoencoder

SIGN_STREAM = 4
ORDER_STREAM = 5
TIE_STREAM = 6
CENTRE_STREAM = 7


@dataclass
class Example:
    window: int
    attack: str
    level: float
    series: int
    ex: H.CentreExample
    features: torch.Tensor       # from the visible neighbourhood only
    removed_keys: np.ndarray     # keys (u * N + v) of the centre's removed citations (all of them, covered or not)
    node_count: int              # N of the citation graph (key base)


def _choose_centres(centres: np.ndarray, cap: int, seed: list[int]) -> np.ndarray:
    if len(centres) <= cap:
        return centres
    return np.sort(np.random.default_rng(seed).choice(centres, size=cap, replace=False))


def build_examples(cit: H.Citations, split: H.TimeSplit, config, group: str, limit_windows: int | None = None,
                   centre_cap: int | None = None, holdout: bool = False) -> tuple[list[Example], dict]:
    """Examples of one group (train / validation) with features; leakage checks on every example.

    train: windows starting before encoder_training.train_first_year are left out as EXAMPLES (listed in the stats;
    their papers and citations stay in the history of later windows); every kept window gets attacks x
    train_series_per_combination series, each damaged at every level (levels nested, balanced).
    validation: attacks x val_series x report_levels (levels nested inside a series).
    At most max_centres_per_damage (val_max_centres_per_damage) centres per damage, drawn uniformly: results are on
    the SAMPLED centres (eligible and sampled counts are recorded per damage).
    limit_windows (smoke runs) keeps the LAST windows of the group; window indices and seeds are those of the full
    run. holdout=True (validation only): series val_series .. val_series + holdout_val_series - 1, never used for
    early stopping (a check of the chosen encoder on damages it was not selected on)."""
    if holdout and group != "validation":
        raise ValueError("holdout examples exist only for the validation group")
    et = config.encoder_training
    f, months = config.features, config.window.months
    examples: list[Example] = []
    stats: dict[str, Any] = {"examples": 0, "no_covered_positive": 0, "removed": 0, "covered": 0,
                             "neutral_candidates": 0, "fewer_candidates_than_m": 0, "array_bytes": 0,
                             "windows_used": [], "windows_left_out": [], "per_damage": []}
    nodes_all: list[int] = []
    starts = H.window_starts(split, group, months)
    keep = range(len(starts)) if limit_windows is None else range(max(0, len(starts) - limit_windows), len(starts))
    lo, hi = split.bounds(group)
    for wi, start in enumerate(starts):        # wi = position in the FULL window list (seeds do not move)
        label = f"{start // 12}-{start % 12 + 1:02d}"
        if group == "train" and start // 12 < et.train_first_year:
            stats["windows_left_out"].append({"window": wi, "start": label, "reason": "before train_first_year"})
            continue
        if wi not in keep:
            continue
        stats["windows_used"].append({"window": wi, "start": label})
        end = min(start + months - 1, hi)
        window = H.build_window(cit, start, end)                    # data up to the end of THIS window only
        if group == "train":
            # levels NESTED inside a series, as the protocol (one removal order per attack x series; 10 % within
            # 20 % within 30 %); balanced: every attack x level appears train_series_per_combination times
            plan = [(attack, series, float(level)) for attack in config.damage.attacks
                    for series in range(et.train_series_per_combination) for level in config.damage.levels]
            cap = et.max_centres_per_damage
        else:
            series_range = (range(et.val_series, et.val_series + et.holdout_val_series) if holdout
                            else range(et.val_series))
            plan = [(a, s, lv) for a in config.damage.attacks for s in series_range for lv in et.report_levels]
            cap = et.val_max_centres_per_damage
        cap = cap if centre_cap is None else min(cap, centre_cap)
        orders = {}
        for attack, series, level in plan:
            if (attack, series) not in orders:
                orders[(attack, series)] = H.damage_order(window, attack, config.damage, wi, series)[0]
            removed = H.removed_mask(window, orders[(attack, series)], level)
            adjacency = H.visible_adjacency(window, removed)
            owners = np.unique(window.target_owner[removed])
            chosen = _choose_centres(owners, cap, [et.example_seed, CENTRE_STREAM, wi, H.ATTACKS.index(attack),
                                                   series, int(round(level * 1000))])
            stats["per_damage"].append({"window": wi, "start": label, "attack": attack, "series": series,
                                        "level": level, "eligible_centres": int(len(owners)),
                                        "sampled_centres": int(len(chosen))})
            for centre in chosen:
                ex = H.centre_example(window, removed, adjacency, int(centre), config.neighbourhood.radius)
                H.check_example(window, removed, ex)
                feats = node_features(ex.edges, len(ex.nodes), f.mode, f.pe_dim, centre=ex.centre_local,
                                      **config.eigensolver.kwargs())
                own = window.target_keys[removed & (window.target_owner == centre)]
                # stored compactly (int32 local indices: a neighbourhood has < 2**31 nodes); memory measured in the
                # stats (array_bytes)
                ex = dataclasses.replace(ex, edges=ex.edges.astype(np.int32), candidates=ex.candidates.astype(np.int32))
                examples.append(Example(wi, attack, level, series, ex, feats, own, window.node_count))
                stats["examples"] += 1
                stats["no_covered_positive"] += int((ex.label == 1).sum() == 0)
                stats["removed"] += ex.m
                stats["covered"] += int((ex.label == 1).sum())
                stats["neutral_candidates"] += int((ex.label == -1).sum())
                stats["fewer_candidates_than_m"] += int(len(ex.candidates) < ex.m)
                stats["array_bytes"] += int(ex.edges.nbytes + ex.candidates.nbytes + ex.label.nbytes + ex.nodes.nbytes
                                            + feats.element_size() * feats.nelement() + own.nbytes)
                nodes_all.append(len(ex.nodes))
    nodes = np.array(nodes_all or [0])
    stats["nodes_quantiles"] = {q: float(np.quantile(nodes, q)) for q in (0.5, 0.9, 1.0)}
    stats["coverage"] = stats["covered"] / max(stats["removed"], 1)
    stats["eigensolver_counts_so_far"] = dict(EIGENSOLVER_COUNTS)
    combos: dict[str, int] = {}
    for d in stats["per_damage"]:
        combos[f"{d['attack']}|{d['level']}"] = combos.get(f"{d['attack']}|{d['level']}", 0) + 1
    stats["damages_per_attack_level"] = combos
    return examples, stats


def batches(examples: list[Example], order: np.ndarray, max_nodes: int) -> list[list[int]]:
    """Consecutive groups of ``order`` with at most max_nodes nodes (a larger example forms a batch alone)."""
    out, current, size = [], [], 0
    for i in order.tolist():
        n = len(examples[i].ex.nodes)
        if current and size + n > max_nodes:
            out.append(current)
            current, size = [], 0
        current.append(i)
        size += n
    if current:
        out.append(current)
    return out


def encode_batch(model, examples: list[Example], idx: list[int], config, device, sign_rng=None):
    """Block-diagonal encoding; returns (points, offsets)."""
    sizes = [len(examples[i].ex.nodes) for i in idx]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    feats = []
    for i in idx:
        x = examples[i].features
        if sign_rng is not None:
            x = x.clone()
            x[:, :config.features.pe_dim] *= torch.as_tensor(
                sign_rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=config.features.pe_dim))
        feats.append(x)
    edges = np.concatenate([examples[i].ex.edges.astype(np.int64) + offsets[j] for j, i in enumerate(idx)])
    adj = normalized_adjacency(int(offsets[-1]), edges, device, config.encoder.adjacency_norm)
    return model.encode(torch.cat(feats).to(device), adj), offsets


def batch_loss(model, points, offsets, examples, idx, device):
    pos, neg = [], []
    for j, i in enumerate(idx):
        ex = examples[i].ex
        pairs = ex.candidates.astype(np.int64) + offsets[j]
        pos.append(pairs[ex.label == 1])
        neg.append(pairs[ex.label == 0])
    pos, neg = np.concatenate(pos), np.concatenate(neg)
    terms = []
    for pairs, target in ((pos, 1.0), (neg, 0.0)):
        if len(pairs):
            logits = model.edge_logits(points, torch.as_tensor(pairs, device=device))
            terms.append(torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.full_like(logits, target)))
    return sum(terms) if terms else None


def adamic_adar(ex: H.CentreExample, kind: str) -> np.ndarray:
    from scipy.sparse import coo_matrix
    n = len(ex.nodes)
    e = ex.edges
    a = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    deg = np.asarray(a.sum(1)).ravel()
    w = np.ones(n) if kind == "common_neighbours" else np.where(deg > 1, 1 / np.log(np.maximum(deg, 2)), 0.0)
    row = a[ex.centre_local].multiply(w[None, :]) @ a                 # (1, n): sum over shared neighbours
    other = np.where(ex.candidates[:, 0] == ex.centre_local, ex.candidates[:, 1], ex.candidates[:, 0])
    return np.asarray(row.todense()).ravel()[other]


def realised_repair(scores: np.ndarray, k: int, seed: list[int]) -> np.ndarray:
    """Indices of the k candidates added: highest scores, ties broken by a seeded random key (recorded)."""
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    tie = np.random.default_rng(seed).random(len(scores))
    return np.lexsort((tie, -scores))[:k]


def evaluate(examples: list[Example], scores: list[np.ndarray], tie_seed: int, method: str) -> list[dict]:
    rows = []
    for i, (e, s) in enumerate(zip(examples, scores)):
        ex = e.ex
        pos = (ex.label == 1).astype(float)
        added = realised_repair(s, ex.k, [tie_seed, H.ATTACKS.index(e.attack), e.window, e.series,
                                          int(round(e.level * 1000)), int(ex.centre)])
        neg_scores, pos_scores = s[ex.label == 0], s[ex.label == 1]
        auc = np.nan
        if len(neg_scores) and len(pos_scores):
            auc = float(((pos_scores[:, None] > neg_scores[None, :]).mean()
                         + 0.5 * (pos_scores[:, None] == neg_scores[None, :]).mean()))
        rows.append({"method": method, "window": e.window, "attack": e.attack, "level": e.level, "series": e.series,
                     "centre": int(ex.centre), "m": ex.m, "covered": int(pos.sum()), "k": ex.k,
                     "candidates": len(s), "expected_hits": H.expected_hits(s, pos, ex.k),
                     "realised_hits": int((ex.label[added] == 1).sum()),
                     "neutral_added": int((ex.label[added] == -1).sum()), "auc_in_centre": auc,
                     "added_keys": H.undirected_keys(ex.nodes[ex.candidates[added, 0]],
                                                     ex.nodes[ex.candidates[added, 1]], e.node_count).tolist()})
    return rows


@torch.no_grad()
def model_scores(model, examples: list[Example], config, device, max_nodes: int) -> list[np.ndarray]:
    model.eval()
    out: list[np.ndarray | None] = [None] * len(examples)
    for idx in batches(examples, np.arange(len(examples)), max_nodes):
        points, offsets = encode_batch(model, examples, idx, config, device)
        for j, i in enumerate(idx):
            pairs = torch.as_tensor(examples[i].ex.candidates.astype(np.int64) + offsets[j], device=device)
            out[i] = model.edge_logits(points, pairs).cpu().numpy().astype(np.float64)
    return out


def recovery(rows: list[dict], level: float | None = None) -> float:
    sel = [r for r in rows if level is None or r["level"] == level]
    return sum(r["expected_hits"] for r in sel) / max(sum(r["m"] for r in sel), 1)


def _save_atomic(obj, path) -> None:
    from pathlib import Path
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_encoder(train_ex: list[Example], val_ex: list[Example], config, device, log=print,
                  checkpoint_path=None, resume: bool = False) -> tuple[Any, dict]:
    """Early stopping on the primary-level validation recovery. With ``checkpoint_path`` the full state (model,
    optimizer, epoch, best model, history, every random generator) is written atomically after every epoch;
    ``resume`` continues from it and gives the same result as an uninterrupted run (tested on CPU)."""
    enc, et = config.encoder, config.encoder_training
    torch.manual_seed(enc.seed)
    order_rng = np.random.default_rng([enc.seed, ORDER_STREAM])
    sign_rng = np.random.default_rng([enc.seed, SIGN_STREAM]) if config.features.pe_augment == "sign" else None
    if config.features.pe_augment not in ("sign", "none"):
        raise ConfigError("HepTh encoder: features.pe_augment must be sign or none")
    usable = [i for i, e in enumerate(train_ex) if (e.ex.label == 1).any()]
    primary = [e for e in val_ex if e.level == et.primary_level]
    model = build_autoencoder(train_ex[0].features.shape[1], config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=enc.learning_rate, weight_decay=enc.weight_decay)
    history: list[dict] = []
    best, best_epoch, best_state = -np.inf, -1, None
    first_epoch = 0
    if resume:
        # loaded on the CPU: the random-generator states must stay CPU ByteTensors (map_location=cuda would move them
        # and torch.set_rng_state would fail on a GPU resume - second chat 2026-12-11); load_state_dict moves the
        # model / optimizer tensors to the model's device
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_epoch, best_state = state["history"], state["best"], state["best_epoch"], state["best_state"]
        order_rng.bit_generator.state = state["order_rng"]
        if sign_rng is not None:
            sign_rng.bit_generator.state = state["sign_rng"]
        torch.set_rng_state(state["torch_rng"].cpu())
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([r.cpu() for r in state["cuda_rng"]])
        first_epoch = state["epoch"] + 1
        log(f"[hepth encoder] resumed after epoch {state['epoch']}")
    for epoch in range(first_epoch, enc.max_epochs):
        if epoch - best_epoch > enc.patience and best_epoch >= 0:
            break
        model.train()
        losses = []
        for idx in batches(train_ex, order_rng.permutation(np.array(usable)), et.batch_max_nodes):
            optimizer.zero_grad()
            points, offsets = encode_batch(model, train_ex, idx, config, device, sign_rng)
            loss = batch_loss(model, points, offsets, train_ex, idx, device)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            if enc.grad_clip_norm > 0:          # per parameter, as the collection encoder / upstream lp_train
                for parameter in model.parameters():
                    torch.nn.utils.clip_grad_norm_(parameter, enc.grad_clip_norm)
            optimizer.step()
            losses.append(float(loss.detach()))
        rows = evaluate(primary, model_scores(model, primary, config, device, et.batch_max_nodes), et.tie_seed, "encoder")
        rec = recovery(rows)
        aucs = [r["auc_in_centre"] for r in rows if not np.isnan(r["auc_in_centre"])]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else np.nan,
                        "val_recovery_primary": rec, "val_auc_in_centre_mean": float(np.mean(aucs)) if aucs else np.nan})
        log(f"[hepth encoder] epoch {epoch} loss {history[-1]['train_loss']:.4f} val recovery {rec:.4f} "
            f"auc {history[-1]['val_auc_in_centre_mean']:.4f}")
        if rec > best:
            best, best_epoch, best_state = rec, epoch, copy.deepcopy(model.state_dict())
        if checkpoint_path is not None:
            _save_atomic({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "history": history, "best": best, "best_epoch": best_epoch, "best_state": best_state,
                          "order_rng": order_rng.bit_generator.state,
                          "sign_rng": None if sign_rng is None else sign_rng.bit_generator.state,
                          "torch_rng": torch.get_rng_state(),
                          "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                          "device": str(device)},
                         checkpoint_path)
        if epoch - best_epoch >= enc.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"history": history, "best_epoch": best_epoch, "best_val_recovery_primary": best,
                   "train_examples_in_loss": len(usable), "train_examples_without_positive": len(train_ex) - len(usable),
                   "early_stopped": len(history) < enc.max_epochs}


def pe_table(rows: list[dict], examples: list[Example]) -> list[dict]:
    """Per removed citation (method, attack, level): times removed, times recovered in the REALISED repair of its
    owner's neighbourhood, p_e. Only citations removed at least once appear: an edge never removed is "not measured"
    (absent from the table), never 0."""
    from collections import defaultdict
    removed, recovered = defaultdict(int), defaultdict(int)
    for row, e in zip(rows, examples):
        added = set(row["added_keys"])
        for key in e.removed_keys.tolist():
            k = (row["method"], e.attack, e.level, int(key))
            removed[k] += 1
            recovered[k] += int(key in added)
    return [{"method": k[0], "attack": k[1], "level": k[2], "edge_key": k[3], "removed": v,
             "recovered": recovered[k], "p_e": recovered[k] / v} for k, v in removed.items()]


def with_features(examples: list[Example], config) -> list[Example]:
    """The same examples (same damages, centres, candidates, labels) with features of ``config.features`` - to score
    another encoder (e.g. the previous feature mode) on exactly the same examples."""
    f = config.features
    out = []
    for e in examples:
        feats = node_features(e.ex.edges.astype(np.int64), len(e.ex.nodes), f.mode, f.pe_dim, centre=e.ex.centre_local,
                              **config.eigensolver.kwargs())
        out.append(dataclasses.replace(e, features=feats))
    return out


def paired_by_window(rows: list[dict], method_a: str, method_b: str) -> dict:
    """Per (attack, level): recovery of a minus b in every window (same examples), pooled difference and the number
    of windows where a is higher. Rows of a and b must cover the same examples (checked)."""
    out = {}
    key = lambda r: (r["window"], r["attack"], r["level"], r["series"], r["centre"])
    a_rows = {key(r): r for r in rows if r["method"] == method_a}
    b_rows = {key(r): r for r in rows if r["method"] == method_b}
    if set(a_rows) != set(b_rows):
        raise ValueError(f"{method_a} and {method_b} were not evaluated on the same examples")
    for attack, level in sorted({(k[1], k[2]) for k in a_rows}):
        per_window = {}
        for w in sorted({k[0] for k in a_rows if k[1] == attack and k[2] == level}):
            ks = [k for k in a_rows if k[0] == w and k[1] == attack and k[2] == level]
            m = sum(a_rows[k]["m"] for k in ks)
            per_window[int(w)] = (sum(a_rows[k]["expected_hits"] for k in ks)
                                  - sum(b_rows[k]["expected_hits"] for k in ks)) / max(m, 1)
        ks = [k for k in a_rows if k[1] == attack and k[2] == level]
        m = sum(a_rows[k]["m"] for k in ks)
        out[f"{attack}|{level}"] = {
            "pooled_difference": (sum(a_rows[k]["expected_hits"] for k in ks)
                                  - sum(b_rows[k]["expected_hits"] for k in ks)) / max(m, 1),
            "per_window": per_window, "windows_a_higher": int(sum(v > 0 for v in per_window.values())),
            "windows": len(per_window)}
    return out
