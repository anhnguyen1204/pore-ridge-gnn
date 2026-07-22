import numpy as np
import torch
import torch.nn.functional as F


# ── Loss ─────────────────────────────────────────────────────────────────────

def gt_node_degree(edge_index, y_true, num_nodes):
    """Ground-truth degree per node: sum of GT labels over each node's outgoing
    directed edges. On a bidirectional graph (to_bidirectional) this equals the
    node's true ridge degree, since every true undirected edge contributes exactly
    one outgoing copy to each of its two endpoints."""
    src = edge_index[0]
    return torch.zeros(num_nodes, device=y_true.device).index_add_(0, src, y_true.float())


def degree_loss(logits, edge_index, y_true, num_nodes, over_weight=1.0):
    """Node cardinality prior: predicted node degree should match the GT degree.

    A degree term is a function of the SUM of incident edge probabilities, so it
    is degenerate w.r.t. *which* edges carry the mass (it cannot fix bifurcation
    smearing — that is not its job). What it does well, with these fixes:

    - each node sums the probabilities of its OUTGOING directed edges; on a
      bidirectional graph every undirected edge (u,v) contributes p(u->v) to u
      and p(v->u) to v, so each node accumulates exactly its incident-edge probs
      = its degree. No fwd/rev split, so it is correct under batching (PyG offsets
      node indices per graph; a global logits[:M] split would mix graphs);
    - OVER-prediction is penalized `over_weight`x harder than under-prediction,
      countering the FP-at-endpoints bias of pos_weight'd BCE (deg-1 nodes that
      gain a spurious edge). Bifurcations under-predict, so the heavy branch
      never touches them.
    """
    p   = torch.sigmoid(logits)            # all directed edges
    src = edge_index[0]

    pred_deg = torch.zeros(num_nodes, device=logits.device).index_add_(0, src, p)
    gt_deg   = gt_node_degree(edge_index, y_true, num_nodes)

    diff = pred_deg - gt_deg
    w    = torch.where(diff > 0, over_weight, 1.0)        # punish over-prediction harder
    return (w * diff ** 2).mean()


def batch_total_loss(logits, batch, degree_lambda=1e-3, minutia_weight=3.0, device='cpu'):
    """Total edge loss = main classification + degree cardinality prior.

    main term : class-balanced, minutia-weighted BCE. pos_weight = neg/pos handles
        the ~35x class imbalance; separately, any candidate edge with an endpoint
        at GT degree >= 3 (a bifurcation or ridge crossing) counts `minutia_weight`x
        in the average, true or false alike — not just the true positives, since
        false candidates near a minutia share the same ambiguous local geometry.
        Measured on test: such edges are missed 15% of the time vs 0.7% for edges
        between plain (degree <= 2) ridge points, and account for the majority of
        all misses despite being a small share of true edges. minutia_weight=1.0
        recovers plain bce_raw.mean().
    deg  term : degree_loss — node cardinality prior (asymmetric L2).
    """
    y = batch.y
    pos = (y == 1).sum().item()
    neg = (y == 0).sum().item()
    pw  = (neg / pos)
    pos_weight = torch.tensor([pw], device=device, dtype=torch.float32)
    bce_raw = F.binary_cross_entropy_with_logits(
        logits, y.float(), pos_weight=pos_weight, reduction='none')

    gt_deg    = gt_node_degree(batch.edge_index, y, batch.num_nodes)
    max_deg   = torch.maximum(gt_deg[batch.edge_index[0]], gt_deg[batch.edge_index[1]])
    edge_w    = torch.where(max_deg >= 3, minutia_weight, 1.0)
    main_term = (edge_w * bce_raw).sum() / edge_w.sum()

    deg_term = degree_loss(logits, batch.edge_index, y, batch.num_nodes)
    total    = main_term + degree_lambda * deg_term
    return total, main_term.detach(), deg_term.detach()


# ── Metric ───────────────────────────────────────────────────────────────────

def best_f1_sweep(probs, labels, n_thresholds=200):
    """Sweep thresholds and return (best_f1, best_threshold). Cheap — operates on
    already-computed probabilities, so it adds negligible time when reusing the
    forward pass done for the val loss.

    Thresholds are drawn from the actual predicted-probability range, so the
    sweep is calibration-agnostic rather than assuming a hardcoded grid."""
    probs  = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels) > 0.5
    if probs.size == 0 or labels.sum() == 0:
        return 0.0, 0.5
    lo, hi = float(probs.min()), float(probs.max())
    if hi <= lo:
        hi = lo + 1e-6
    best_f1, best_thr = -1.0, lo
    for thr in np.linspace(lo, hi, n_thresholds):
        pred = probs >= thr
        tp = int((pred & labels).sum())
        fp = int((pred & ~labels).sum())
        fn = int((~pred & labels).sum())
        p  = tp / max(tp + fp, 1)
        r  = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-12)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_f1, best_thr


def prf_at_threshold(probs, labels, thr):
    """Precision/recall/F1 at a fixed threshold (e.g. one selected on validation,
    to score a held-out set without fitting the threshold to it)."""
    probs  = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels) > 0.5
    pred = probs >= thr
    tp = int((pred & labels).sum())
    fp = int((pred & ~labels).sum())
    fn = int((~pred & labels).sum())
    p  = tp / max(tp + fp, 1)
    r  = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    return p, r, f1
