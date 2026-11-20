"""Train/evaluate fixed PARE components from prepared local feature arrays."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits
from .data import load_npz, tensors, disjoint, write_json
from .model import Proposal, DATASETS, SARCASM_DATASETS, bound_proposal, compose
from .layers import seed_all, take, corrupt
from .kernel_core import pooled, kernel
from .metrics import evaluate, selection


def criterion(out, y, dataset):
    def loss(p, t):
        return F.l1_loss(p, t) if dataset == 'sims' else F.binary_cross_entropy_with_logits(p, (t + 1) / 2)
    return (loss(out['prediction'], y)
            + .1 * loss(out['unimodal'], y[:, None].expand_as(out['unimodal']))
            + .1 * loss(out['branches'], y[:, None].expand_as(out['branches'])))


@torch.no_grad()
def predict(model, data):
    model.eval()
    return np.concatenate([model(take(data, slice(i, i + 128)))['prediction'].cpu().numpy()
                           for i in range(0, len(data['target']), 128)])


def neural(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device(a.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(a.threads)
    seed_all(a.seed)
    model = Proposal(a.dataset).to(device)
    raw = {s: load_npz(Path(a.data) / (s + '.npz'), a.dataset) for s in ('train', 'valid')}
    disjoint(*raw.values())
    train, valid = (tensors(raw[s], device) for s in ('train', 'valid'))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=3e-4, weight_decay=1e-3)
    order_rng = torch.Generator().manual_seed(a.seed + 100)
    noise_rng = torch.Generator(device=device).manual_seed(a.seed + 200)
    best = (-float('inf'), -float('inf'))
    history = []
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = torch.randperm(len(train['target']), generator=order_rng)
        total = 0.
        for start in range(0, len(order), 128):
            ix = order[start:start + 128].to(device)
            batch = take(train, ix)
            noisy = corrupt(batch, noise_rng)
            optimizer.zero_grad(set_to_none=True)
            state = torch.cuda.get_rng_state(device) if device.type == 'cuda' else torch.get_rng_state()
            clean = model(batch)
            if device.type == 'cuda':
                torch.cuda.set_rng_state(state, device)
            else:
                torch.set_rng_state(state)
            changed = model(noisy)
            loss = .5 * (criterion(clean, batch['target'], a.dataset)
                         + criterion(changed, batch['target'], a.dataset))
            loss += .05 * model.penalty(clean, batch['target'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss')
            loss.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)):
                raise FloatingPointError('Non-finite gradient')
            optimizer.step()
            total += len(ix) * float(loss.detach())
        p = predict(model, valid)
        scores = evaluate(a.dataset, raw['valid']['target'], p)
        score = selection(a.dataset, scores)
        if score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch, loss=total / len(order), valid=scores, best_epoch=best_epoch))
        write_json(out / 'history.json', history)
        print(f'Epoch {epoch}/{a.epochs}: validation {score}; selected {best_epoch}', flush=True)
    config = dict(dataset=a.dataset, seed=a.seed, epochs=a.epochs, batch=128, lr=3e-4,
                  weight_decay=.001, dropout=.4, auxiliary=.1, separation=.05,
                  noise=.1, tf32=False, torch=str(torch.__version__),
                  selection='validation MAE' if a.dataset == 'sims' else 'validation macro F1, then MAE')
    torch.save(dict(state_dict=best_state, config=config, best_epoch=best_epoch), out / 'best.pt')
    write_json(out / 'config.json', config)
    model.load_state_dict(best_state)
    np.savez_compressed(out / 'valid.npz', ids=raw['valid']['ids'], target=raw['valid']['target'],
                        prediction=predict(model, valid))


def native_features(path):
    with np.load(path, allow_pickle=False) as z:
        result = {k: z[k].copy() for k in ('ids', 'target', 'text', 'audio', 'vision')}
    return result


def raw_features(data, dataset):
    if dataset in SARCASM_DATASETS:
        # Both sarcasm protocols summarize native AV features before neural normalization.
        return [data['text']] + [np.concatenate([data[m].mean(1), data[m].std(1)], axis=1)
                                for m in ('audio', 'vision')]
    return pooled(data)


def fitted_features(data, dataset, scalers=None):
    raw = raw_features(data, dataset)
    if scalers is None:
        scalers = [StandardScaler().fit(x) for x in raw]
    f = [normalize(s.transform(x).astype(np.float64)) for s, x in zip(scalers, raw)]
    return f, scalers


def reference_scores(bundle, data, dataset):
    f, _ = fitted_features(data, dataset, bundle['scalers'])
    gram = kernel(f, bundle['train_features'], 'text_anchor', bundle['gamma'])
    model = bundle['model']
    return np.clip(model.predict(gram), -1, 1) if dataset == 'sims' else np.tanh(model.decision_function(gram))


def anchor(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    root = Path(a.data)
    reader = (lambda split: native_features(root / (split + '.npz'))) if a.dataset in SARCASM_DATASETS else (lambda split: load_npz(root / (split + '.npz'), a.dataset))
    train = reader('train')
    f, scalers = fitted_features(train, a.dataset)
    if a.dataset in SARCASM_DATASETS:
        if not a.proposal_valid or len(a.proposal_valid) != 2:
            raise ValueError('Sarcasm references require validation predictions of neural seeds 42 and 93')
        valid = reader('valid')
        disjoint(train, valid)
        proposals = []
        for path in a.proposal_valid:
            with np.load(path, allow_pickle=False) as z:
                if not np.array_equal(z['ids'], valid['ids']) or not np.array_equal(z['target'], valid['target']):
                    raise ValueError('Validation IDs/targets differ')
                proposals.append(bound_proposal(a.dataset, z['prediction']))
        grid = [(g, c) for g in (1., 4.) for c in (1., 10.)]
    else:
        grid = [(1., 10.)]
    candidates = []
    for gamma, c in grid:
        model = SVR(C=c, epsilon=.1, kernel='precomputed', cache_size=512) if a.dataset == 'sims' else SVC(C=c, kernel='precomputed', cache_size=512)
        model.fit(kernel(f, f, 'text_anchor', gamma), train['target'])
        bundle = dict(model=model, train_features=f, scalers=scalers, train_ids=train['ids'],
                      dataset=a.dataset, gamma=gamma, C=c)
        if a.dataset in SARCASM_DATASETS:
            scores = [evaluate(a.dataset, valid['target'], compose(reference_scores(bundle, valid, a.dataset), n)) for n in proposals]
            rank = (-np.mean([s['MacroF1'] for s in scores]), -np.mean([s['Acc'] for s in scores]), c)
        else:
            rank = (0., 0., c)
        candidates.append((rank, bundle))
    chosen = min(candidates, key=lambda item: item[0])[1]
    joblib.dump(chosen, out / 'anchor.joblib', compress=3)
    write_json(out / 'config.json', {k: chosen[k] for k in ('dataset', 'gamma', 'C')})


def evaluation(a):
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    raw = load_npz(a.data, a.dataset)
    device = torch.device(a.device)
    torch.set_num_threads(a.threads)
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    model = Proposal(a.dataset).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    n = bound_proposal(a.dataset, predict(model, tensors(raw, device)))
    bundle = joblib.load(a.anchor)
    if bundle['dataset'] != a.dataset:
        raise ValueError('Reference dataset mismatch')
    original = native_features(a.native_data) if a.dataset in SARCASM_DATASETS else raw
    if not np.array_equal(original['ids'], raw['ids']) or not np.array_equal(original['target'], raw['target']):
        raise ValueError('Native/neural arrays are not aligned')
    reference = reference_scores(bundle, original, a.dataset)
    s = compose(reference, n)
    write_json(out / 'metrics.json', {name: evaluate(a.dataset, raw['target'], p)
                                    for name, p in (('reference', reference), ('proposal', n), ('PARE', s))})
    np.savez_compressed(out / 'predictions.npz', ids=raw['ids'], target=raw['target'],
                        reference=reference, proposal=n, prediction=s)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, function in (('neural', neural), ('anchor', anchor), ('evaluate', evaluation)):
        p = sub.add_parser(name)
        p.set_defaults(function=function)
        p.add_argument('--dataset', choices=DATASETS, required=True)
        p.add_argument('--data', required=True)
        p.add_argument('--output', required=True)
        p.add_argument('--threads', type=int, default=2)
        if name != 'anchor':
            p.add_argument('--device', default='cuda:0')
        if name == 'neural':
            p.add_argument('--seed', type=int, required=True)
            p.add_argument('--epochs', type=int, default=30)
        elif name == 'anchor':
            p.add_argument('--proposal-valid', nargs=2)
        else:
            p.add_argument('--checkpoint', required=True)
            p.add_argument('--anchor', required=True)
            p.add_argument('--native-data')
    args = parser.parse_args()
    if args.command == 'neural' and args.epochs < 1:
        parser.error('--epochs must be positive')
    if args.command == 'evaluate' and args.dataset in SARCASM_DATASETS and not args.native_data:
        parser.error('Sarcasm evaluation requires --native-data')
    with threadpool_limits(limits=args.threads):
        args.function(args)


if __name__ == '__main__':
    main()
