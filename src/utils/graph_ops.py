"""Bounded-memory graph operations, including a dense edge-list path for MPS."""

import torch


def _edge_blocks(index, width):
    # At most ~16 MiB of FP32 edge messages per block, irrespective of graph size.
    block = max(1, 4_194_304 // width)
    for start in range(0, index.size(1), block):
        yield slice(start, start + block)


class _EdgeMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, index, values, dense, rows):
        out = dense.new_zeros((rows, dense.size(1)))
        for section in _edge_blocks(index, dense.size(1)):
            row, col = index[:, section]
            out.index_add_(0, row, dense.index_select(0, col) * values[section, None])
        ctx.save_for_backward(index, values, dense if ctx.needs_input_grad[1] else None)
        ctx.cols = dense.size(0)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        index, values, dense = ctx.saved_tensors
        grad_values = torch.empty_like(values) if ctx.needs_input_grad[1] else None
        grad_dense = grad_out.new_zeros((ctx.cols, grad_out.size(1))) if ctx.needs_input_grad[2] else None
        for section in _edge_blocks(index, grad_out.size(1)):
            row, col = index[:, section]
            grad_rows = grad_out.index_select(0, row)
            if grad_values is not None:
                grad_values[section] = (grad_rows * dense.index_select(0, col)).sum(dim=1)
            if grad_dense is not None:
                grad_dense.index_add_(0, col, grad_rows * values[section, None])
        return None, grad_values, grad_dense, None


def edge_mm(index, values, dense, rows):
    """Compute COO @ dense, including duplicate edges and gradients to edge weights."""
    return _EdgeMM.apply(index, values, dense, rows)


def sparse_mm(adj, dense):
    if not adj.is_sparse and adj.layout == torch.strided:
        return adj.to(dense.device) @ dense
    if dense.device.type != 'mps':
        return torch.sparse.mm(adj.to(dense.device), dense)

    # Sparse COO isn't supported on MPS. Transfer a fixed graph once, then keep
    # its forward and backward propagation on the GPU without densifying it.
    key = (dense.device, dense.dtype)
    cached = getattr(adj, '_wraprec_edge_cache', None)
    if cached is None or cached[0] != key or adj.requires_grad:
        coo = adj.to_sparse_coo().coalesce()
        index = coo.indices().to(dense.device)
        values = coo.values().to(device=dense.device, dtype=dense.dtype)
        if not adj.requires_grad:
            adj._wraprec_edge_cache = (key, index, values)
    else:
        _, index, values = cached
    return edge_mm(index, values, dense, adj.shape[0])


@torch.no_grad()
def topk_neighbors(features, k, *, shrink=0, chunk_size=2048):
    """Exact cosine (or shrinkage-adjusted cosine) top-k with bounded score tiles."""
    n = features.size(0)
    k = min(int(k), n)
    if k < 1:
        raise ValueError('kNN requires a nonempty catalog and k >= 1')
    chunk_size = min(chunk_size, max(1, 4_194_304 // n))
    norms = features.norm(dim=1).clamp_min(1e-12)
    inds, vals = [], []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        scores = features[start:end] @ features.T
        denom = norms[start:end, None] * norms[None, :]
        if shrink:
            denom.add_(shrink)
        value, index = scores.div_(denom).topk(k, dim=1)
        inds.append(index)
        vals.append(value)
    return torch.cat(inds), torch.cat(vals)


def knn_coo(features, k, *, binary=False, epsilon=0.0):
    """Build an immutable, CPU-serializable symmetrically normalized kNN graph."""
    col, val = topk_neighbors(features, k)
    n, k = col.shape
    col, val = col.flatten().cpu(), val.flatten().cpu()
    row = torch.arange(n).repeat_interleave(k)
    if binary:
        val = torch.ones_like(val)
    deg = val.new_zeros(n).index_add_(0, row, val)
    scale = (deg + epsilon).pow(-0.5)
    scale.masked_fill_(torch.isinf(scale), 0)
    values = val * scale[row] * scale[col]
    return torch.sparse_coo_tensor(torch.stack((row, col)), values, (n, n)).coalesce()
