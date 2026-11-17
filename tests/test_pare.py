import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from pare import Proposal, compose, bound_proposal
from pare.model import DIMS
from pare.metrics import evaluate
from pare.kernel_core import kernel
from pare.cli import criterion

torch.set_num_threads(2)


class PARETests(unittest.TestCase):
    def batch(self, dataset):
        t, a, v = DIMS[dataset]
        return dict(text=torch.randn(4, t), audio=torch.randn(4, 5, a),
                    vision=torch.randn(4, 6, v), audio_mask=torch.ones(4, 5, dtype=torch.bool),
                    vision_mask=torch.ones(4, 6, dtype=torch.bool), target=torch.tensor([-1., 1., -1., 1.]))

    def test_datasets_and_state_reset(self):
        for name in DIMS:
            model = Proposal(name).eval()
            batch = self.batch(name)
            with torch.no_grad():
                p = model(batch)['prediction']
                q = model(batch)['prediction']
            self.assertTrue(torch.equal(p, q))
            self.assertEqual(tuple(p.shape), (4,))
            self.assertTrue(torch.isfinite(p).all())

    def test_gradients_checkpoint(self):
        model = Proposal('urfunny')
        batch = self.batch('urfunny')
        out = model(batch)
        loss = criterion(out, batch['target'], 'urfunny') + .05 * model.penalty(out, batch['target'])
        loss.backward()
        self.assertTrue(torch.isfinite(model.basis_raw.grad).all())
        self.assertIsNotNone(model.adapters['audio'].neuron.w.grad)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'model.pt'
            torch.save(model.state_dict(), p)
            replay = Proposal('urfunny')
            replay.load_state_dict(torch.load(p, weights_only=True))
            model.eval(); replay.eval()
            with torch.no_grad():
                self.assertTrue(torch.equal(model(batch)['prediction'], replay(batch)['prediction']))

    def test_proximal_error_identity(self):
        rng = np.random.default_rng(42)
        a, n, y = rng.uniform(-1, 1, (3, 100))
        s = compose(a, n)
        gain = np.mean((a-y)**2 - (s-y)**2)
        expected = .5*np.mean((y-a)*(n-a)) - .0625*np.mean((n-a)**2)
        self.assertAlmostEqual(gain, expected, places=14)
        self.assertTrue(np.all(np.sign(s[np.abs(a)>1/3]) == np.sign(a[np.abs(a)>1/3])))

    def test_score_bounds(self):
        self.assertTrue(np.allclose(bound_proposal('urfunny', [0, 2]), [0, np.tanh(1)]))
        self.assertTrue(np.array_equal(bound_proposal('sims', [-3, 0, 3]), [-1, 0, 1]))
        with self.assertRaises(ValueError):
            compose([2], [0])

    def test_metric_boundaries(self):
        y = np.array([-1., -.1, 0., .1, 1.], dtype=np.float32)
        m = evaluate('sims', y, y)
        for key in ('accuracy', 'acc_3', 'acc_5', 'weighted_f1'):
            self.assertEqual(m[key], 1.)
        for dataset in ('urfunny', 'mustardpp'):
            m = evaluate(dataset, np.array([-1., 1.]), np.array([-1., 1.]))
            self.assertEqual(m['Acc'] if dataset == 'mustardpp' else m['accuracy'], 1.)

    def test_kernel(self):
        x = [np.eye(4)]*3
        k = kernel(x, x, 'text_anchor', 1.)
        self.assertTrue(np.allclose(k, k.T))
        self.assertTrue(np.allclose(np.diag(k), 1.))


if __name__ == '__main__':
    unittest.main()
