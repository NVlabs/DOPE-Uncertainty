"""CPU mode: turn the hard-coded .cuda() calls of detector.py into no-ops.

Used only with CPU=1 (this folder is then put on PYTHONPATH).
"""
import torch

_load = torch.load


def _load_on_cpu(*args, **kwargs):
    kwargs["map_location"] = "cpu"
    return _load(*args, **kwargs)


class _Wrapper(torch.nn.Module):
    """DataParallel without devices; keeps the 'module.' prefix of the weights."""

    def __init__(self, module, *_args, **_kwargs):
        super().__init__()
        self.module = module

    def forward(self, *args):
        with torch.no_grad():
            return self.module(*args)


torch.load = _load_on_cpu
torch.nn.DataParallel = _Wrapper
torch.nn.Module.cuda = lambda self, device=None: self
torch.Tensor.cuda = lambda self, *args, **kwargs: self
