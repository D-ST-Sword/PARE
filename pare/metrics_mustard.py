import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support


def metrics(y, p):
    y, p = np.asarray(y).reshape(-1), np.asarray(p).reshape(-1)
    assert y.shape == p.shape and len(y) and np.isfinite(p).all()
    truth, pred = y >= 0, p >= 0
    pr, re, f, _ = precision_recall_fscore_support(truth, pred, average='weighted', zero_division=0)
    report = classification_report(truth, pred, labels=[False, True],
        target_names=['not_sarcastic', 'sarcastic'], output_dict=True, zero_division=0)
    return dict(Acc=float((truth == pred).mean()), PrecisionWeighted=float(pr),
        RecallWeighted=float(re), F1w=float(f), MacroF1=float(report['macro avg']['f1-score']),
        UAR=float(report['macro avg']['recall']), MAE=float(np.abs(y-p).mean()),
        Corr=float(np.corrcoef(y, p)[0, 1]) if p.std() > 1e-12 else 0.,
        prediction_std=float(p.std()), exact_zero_predictions=int((p == 0).sum()),
        per_class=report, confusion_matrix=confusion_matrix(truth, pred, labels=[False, True]).tolist())
