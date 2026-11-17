import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from .metrics_core import metrics as archived_metrics


def metrics(dataset, target, prediction):
    y, p = np.asarray(target).reshape(-1), np.asarray(prediction).reshape(-1)
    result = archived_metrics(dataset, y, p)
    result.update(prediction_std=float(p.std()), positive_fraction=float((p > 0).mean()),
                  has0_ge_accuracy=float(accuracy_score(y >= 0, p >= 0)),
                  has0_ge_f1=float(f1_score(y >= 0, p >= 0, average='weighted', zero_division=0)),
                  has0_gt_accuracy=float(accuracy_score(y > 0, p > 0)),
                  has0_gt_f1=float(f1_score(y > 0, p > 0, average='weighted', zero_division=0)))
    keep = y != 0
    if keep.any():
        result.update(non0_accuracy=float(accuracy_score(y[keep] > 0, p[keep] > 0)),
                      non0_f1=float(f1_score(y[keep] > 0, p[keep] > 0, average='weighted', zero_division=0)))
    if dataset == 'sims':
        yc, pc = np.clip(y, -1, 1), np.clip(p, -1, 1)
        for k, edges in ((3, [-.1, .1]), (5, [-.7, -.1, .1, .7])):
            truth = np.digitize(yc, np.asarray(edges, dtype=yc.dtype), right=True)
            predicted = np.digitize(pc, np.asarray(edges, dtype=pc.dtype), right=True)
            result[f'acc_{k}'] = float(accuracy_score(truth, predicted))
            result[f'f1_{k}'] = float(f1_score(truth, predicted, average='weighted', zero_division=0))
        result['clipped_mae'] = float(np.abs(yc - pc).mean())
        result['clipped_corr'] = float(np.corrcoef(yc, pc)[0, 1]) if pc.std() > 1e-12 else 0.
    return result
