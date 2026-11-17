from .metrics_cross import metrics as cross_metrics
from .metrics_mustard import metrics as mustard_metrics


def evaluate(dataset, target, prediction):
    if dataset not in ('urfunny', 'sims', 'mustardpp'):
        raise ValueError(dataset)
    return mustard_metrics(target, prediction) if dataset == 'mustardpp' else cross_metrics(dataset, target, prediction)


def selection(dataset, scores):
    if dataset == 'sims':
        return -scores['mae'], scores['corr']
    if dataset == 'mustardpp':
        return scores['MacroF1'], -scores['MAE']
    return scores['macro_f1'], -scores['mae']
