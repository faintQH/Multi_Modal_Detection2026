"""IoU 0.50–0.95 evaluation with native-pixel area cohorts and paired scene inference."""
import numpy as np

from mmd.metrics import _box_iou, _match_image

IOU = np.asarray([i/100 for i in range(50, 100, 5)])
RECALL_GRID = np.linspace(0, 1, 101)
SIZES = {"all": (0, np.inf), "medium_large": (32**2, np.inf),
         "medium": (32**2, 96**2), "large": (96**2, np.inf), "small": (0, 32**2)}
N_CLASS = 12


def matches_for_area(pred, gt, sizes_pred, sizes_gt, limits):
    lower, upper = limits
    real = (sizes_gt >= lower) & (sizes_gt < upper)
    active = (sizes_pred >= lower) & (sizes_pred < upper)
    classes, truth = pred[:, 0].astype(int), gt[:, 0].astype(int)
    counts = np.bincount(truth[real], minlength=N_CLASS)
    if real.all() and active.all():
        return counts, _match_image(pred, gt, classes, truth, N_CLASS, IOU), np.ones((len(pred), len(IOU)), bool)
    used = np.zeros((len(IOU), len(gt)), dtype=bool)
    tp = np.zeros((len(pred), len(IOU)), dtype=bool)
    consider = np.broadcast_to(active[:, None], tp.shape).copy()
    if len(gt):
        scores = np.where(classes[:, None] == truth, _box_iou(pred[:, 1:5], gt[:, 1:5]), -1.0)
        for index in np.argsort(-pred[:, 5], kind="stable"):
            eligible = (scores[index][None, :] >= IOU[:, None]) & ~used
            if not eligible.any():
                continue
            # A target within the area cohort takes precedence over one used only for ignoring.
            order = np.where(eligible, scores[index] + real*2, -1.0)
            best = order.argmax(axis=1)
            levels = np.flatnonzero(eligible.any(axis=1))
            matched = best[levels]
            used[levels, matched] = True
            tp[index, levels] = real[matched]
            consider[index, levels] = real[matched]
    return counts, tp, consider


def prepare(predictions, truth, shapes, group_ids, area):
    stems = sorted(truth)
    limits = SIZES[area]
    count = np.zeros((int(group_ids.max()) + 1, N_CLASS), dtype=np.int32)
    pieces = [[] for _ in range(N_CLASS)]
    for stem, group in zip(stems, group_ids):
        pred, gt = predictions[stem], truth[stem]
        h, w = shapes[stem]
        counts, tp, use = matches_for_area(pred, gt, pred[:,3]*pred[:,4]*h*w, gt[:,3]*gt[:,4]*h*w, limits)
        count[group] += counts
        for cid in np.unique(pred[:, 0].astype(int)):
            sel = pred[:, 0] == cid
            pieces[cid].append(np.column_stack((pred[sel,5], np.full(sel.sum(), group), tp[sel], use[sel])))
    rows = []
    for values in pieces:
        data = np.concatenate(values) if values else np.empty((0, 2+2*len(IOU)))
        ranking = np.argsort(-data[:, 0], kind="stable")
        data = data[ranking]
        rows.append((data[:, 1].astype(int), data[:, 2:2+len(IOU)].astype(bool), data[:, 2+len(IOU):].astype(bool)))
    return count, rows


def scores(prepared, group_weights=None):
    counts, values = prepared
    if group_weights is None:
        group_weights = np.ones(len(counts), dtype=int)
    gt_count = group_weights @ counts
    ap = np.zeros((N_CLASS, len(IOU)), dtype=float)
    for class_id, (indices, tp, eligible) in enumerate(values):
        if not gt_count[class_id] or not len(indices):
            continue
        raw = group_weights[indices]
        for cut in range(len(IOU)):
            keep = eligible[:, cut] & (raw > 0)
            if not keep.any():
                continue
            weights = raw[keep]
            true = np.cumsum(weights*tp[keep, cut])
            precision = np.maximum.accumulate((true / np.cumsum(weights))[::-1])[::-1]
            result = np.searchsorted(true / gt_count[class_id], RECALL_GRID, side="left")
            supported = result < len(precision)
            ap[class_id, cut] = precision[result[supported]].sum() / len(RECALL_GRID)
    summary = ap[gt_count > 0].mean(axis=0) if gt_count.any() else np.zeros(len(IOU))
    return np.r_[summary.mean(), summary[0], summary[5], summary[8]]


def format_scores(values):
    return dict(zip(("mAP50_95", "AP50", "AP75", "AP90"), map(float, values)))


def paired(before, after, draws):
    differences = np.asarray([scores(after, sample) - scores(before, sample) for sample in draws])
    return {k: list(map(float, v)) for k, v in zip(format_scores(np.zeros(4)), np.percentile(differences, (2.5, 97.5), axis=0).T)}
