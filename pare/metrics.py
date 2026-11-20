from .metrics_cross import metrics as cross_metrics
from .metrics_mustard import metrics as mustard_metrics
from .model import DATASETS, SARCASM_DATASETS


def evaluate(dataset, target, prediction):
    if dataset not in DATASETS:
        raise ValueError(dataset)
    return mustard_metrics(target, prediction) if dataset in SARCASM_DATASETS else cross_metrics(dataset, target, prediction)


def selection(dataset, scores):
    if dataset == 'sims':
        return -scores['mae'], scores['corr']
    if dataset in SARCASM_DATASETS:
        return scores['MacroF1'], -scores['MAE']
    return scores['macro_f1'], -scores['mae']
