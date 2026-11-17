import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss


def probabilities(logits):
    x = np.asarray(logits, np.float64)
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def metrics(dataset, target, prediction):
    y, p = np.asarray(target), np.asarray(prediction)
    assert np.isfinite(p).all() and len(p) == len(y)
    if dataset == "iemocap":
        prob = probabilities(p)
        truth, predicted, names = y.astype(int), prob.argmax(-1), CLASSES
        extra = {"cross_entropy": float(log_loss(truth, prob, labels=list(range(6))))}
    else:
        y, p = y.reshape(-1), p.reshape(-1)
        extra = {"mae": float(np.abs(y - p).mean()),
                 "corr": float(np.corrcoef(y, p)[0, 1]) if p.std() > 1e-12 else 0.}
        if dataset in ("mosi", "mosei"):
            select = y != 0
            truth, predicted = (y[select] > 0).astype(int), (p[select] > 0).astype(int)
            names = ("negative_side", "positive_side")
            extra["binary_protocol"] = "nonzero labels, prediction > 0"
            extra["acc_7"] = float(accuracy_score(np.round(np.clip(y, -3, 3)), np.round(np.clip(p, -3, 3))))
        elif dataset == "sims":
            truth, predicted = (y > 0).astype(int), (p > 0).astype(int)
            names = ("nonpositive", "positive")
            extra["binary_protocol"] = "all labels, target > 0 and prediction > 0"
            extra["ge_zero_sensitivity"] = {
                "accuracy": float(accuracy_score(y >= 0, p >= 0)),
                "weighted_f1": float(f1_score(y >= 0, p >= 0, average="weighted", zero_division=0)),
                "binary_protocol": "all labels, target >= 0 and prediction >= 0"}
        else:
            truth, predicted = (y >= 0).astype(int), (p >= 0).astype(int)
            names = ("non_humorous", "humorous")
    return {**extra, "accuracy": float(accuracy_score(truth, predicted)),
            "weighted_f1": float(f1_score(truth, predicted, average="weighted", zero_division=0)),
            "macro_f1": float(f1_score(truth, predicted, average="macro", labels=list(range(len(names))), zero_division=0)),
            "classification_report": classification_report(truth, predicted, labels=list(range(len(names))),
                  target_names=names, output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=list(range(len(names)))).tolist(),
            "n_samples": len(y), "classification_samples": len(truth)}
