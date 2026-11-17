import torch
from torch import nn


def temporal_bins(x, mask, steps):
    """Valid-rank binning is invariant to trailing padding and uses no labels."""
    lengths = mask.sum(1).clamp_min(1)
    rank = (mask.long().cumsum(1) - 1).clamp_min(0)
    bins = rank * lengths.clamp_max(steps)[:, None] // lengths[:, None]
    bins = bins.clamp_max(steps - 1)
    assignment = (bins[:, None, :] == torch.arange(steps, device=x.device)[None, :, None]) & mask[:, None, :]
    count = assignment.sum(-1)
    weights = assignment.to(x.dtype) / count.clamp_min(1)[..., None]
    values = torch.bmm(weights, x.masked_fill(~mask[..., None], 0))
    return values, count > 0, bins


class TemporalAdapter(nn.Module):
    """3-D inputs are sequences; 2-D inputs explicitly request static simulation.

    A sequence with one valid position receives one update, regardless of padding
    or other batch members. Static vectors are repeated for ``steps`` updates.
    Masks are boolean [batch, time] or [batch], respectively; None means all valid.
    Empty/masked-out inputs return zeros and leave zero membrane state.
    """

    def __init__(self, dim=128, mode="lif", steps=8, scale=.1):
        super().__init__()
        if mode != "lif":
            raise ValueError(mode)
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a positive integer")
        self.mode, self.steps, self.scale = mode, steps, scale
        self.input = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, dim)
        from spikingjelly.activation_based import neuron, surrogate
        self.neuron = neuron.ParametricLIFNode(init_tau=10., decay_input=False,
            v_threshold=1., v_reset=None, surrogate_function=surrogate.ATan(alpha=2.),
            detach_reset=True, step_mode="s", backend="torch")
        # The torch backend broadcasts decay parameters across the batch dimension.
        self.neuron.w = nn.Parameter(self.neuron.w.detach().repeat(dim))
        self.last_activity = None

    def forward(self, x, mask=None):
        if x.ndim not in (2, 3) or x.shape[-1] != self.input.in_features:
            raise ValueError("Expected [batch, dim] or [batch, time, dim] input")
        if mask is None:
            mask = torch.ones(x.shape[:-1], dtype=torch.bool, device=x.device)
        elif (mask.dtype != torch.bool or mask.shape != x.shape[:-1]
              or mask.device != x.device):
            raise ValueError("mask must be boolean, match input positions, and share its device")
        static = x.ndim == 2
        if static:
            values = x[:, None, :].expand(-1, self.steps, -1)
            valid = mask[:, None].expand(-1, self.steps)
        else:
            values, valid, bins = temporal_bins(x, mask, self.steps)
        currents = 1.5 * torch.sigmoid(self.norm(self.input(values)))
        self.neuron.reset()
        self.neuron.v = torch.zeros_like(currents[:, 0])
        responses = []
        for t in range(self.steps):
            keep = valid[:, t, None]
            previous = self.neuron.v
            response = self.neuron(currents[:, t])
            self.neuron.v = torch.where(keep, self.neuron.v, previous)
            responses.append(torch.where(keep, response, torch.zeros_like(response)))
        trace = torch.stack(responses, 1)
        self.last_activity = (trace.detach().sum() / (valid.sum().clamp_min(1) * trace.shape[-1]))
        correction = self.output(trace)
        if static:
            return (x + self.scale * correction.mean(1)).masked_fill(~mask[:, None], 0)
        expanded = correction.gather(1, bins[..., None].expand(-1, -1, x.shape[-1]))
        return (x + self.scale * expanded).masked_fill(~mask[..., None], 0)
