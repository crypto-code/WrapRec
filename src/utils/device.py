"""Resolve one runtime device for training, evaluation, and reporting."""

import re


def resolve_device(device=None, *, use_gpu=True, gpu_id=0):
    """Auto selects CUDA > MPS > CPU. Explicit requests must be available."""
    import torch

    request = str(device).lower() if device is not None else ('auto' if use_gpu else 'cpu')
    if request == 'cpu':
        return torch.device('cpu')

    cuda = re.fullmatch(r'cuda(?::(\d+))?', request)
    if request not in ('auto', 'mps', 'mps:0') and not cuda:
        raise ValueError(f'Unknown device {request!r}; use auto, cuda, cuda:N, mps, or cpu')
    if cuda or request == 'auto':
        if torch.cuda.is_available():
            ordinal = int(cuda[1]) if cuda and cuda[1] is not None else int(gpu_id or 0)
            if not 0 <= ordinal < torch.cuda.device_count():
                raise ValueError(f'CUDA device {ordinal} is outside the visible device list')
            return torch.device('cuda', ordinal)
        if cuda:
            raise ValueError('CUDA was requested but is not available in this PyTorch environment')

    mps = getattr(torch.backends, 'mps', None)
    if mps is not None and mps.is_available():
        return torch.device('mps')
    if request.startswith('mps'):
        raise ValueError('MPS was requested but is not available in this PyTorch environment')
    return torch.device('cpu')


def device_label(device):
    import torch

    device = torch.device(device)
    if device.type == 'cuda':
        return f'{device} ({torch.cuda.get_device_name(device)})'
    return 'MPS (Metal)' if device.type == 'mps' else 'CPU'


def evaluation_batch_size(config, n_items):
    """Bound the default MPS score tile (~16 MiB for FP32); honor user overrides."""
    requested = config['eval_batch_size']
    batch = int(requested or 4096)
    if config['device'].type == 'mps' and requested is None:
        return min(batch, max(1, 4_194_304 // n_items))
    return batch
