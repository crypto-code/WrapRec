# coding: utf-8
# @email  : enoche.chow@gmail.com

"""
Utility functions
##########################
"""

import numpy as np
import torch
import torch.nn.functional as F
import importlib
import importlib.util
import datetime
import os
import random


def get_local_time():
    r"""Get current time

    Returns:
        str: current time
    """
    cur = datetime.datetime.now()
    cur = cur.strftime("%b-%d-%Y-%H-%M-%S")

    return cur


def get_model(model_name):
    r"""Automatically select model class based on model name
    Args:
        model_name (str): model name
    Returns:
        Recommender: model class
    """
    model_file_name = model_name.lower()
    module_path = ".".join(["models", model_file_name])
    if importlib.util.find_spec(module_path, __name__):
        model_module = importlib.import_module(module_path, __name__)

    if hasattr(model_module, model_name):
        return getattr(model_module, model_name)
    for attr in dir(model_module):
        if attr.lower() == model_name.lower():
            return getattr(model_module, attr)
    model_class = getattr(model_module, model_name)
    return model_class


def build_model(config, train_data, *, announce=True):
    r"""Instantiate `config['model']` on `train_data`. With `config['wrapper']` (``name`` or ``a+b``) the backbone
    is wrapped left to right (``B(A(backbone))``, see src/wrappers/). The result is on `config['device']`."""
    model = get_model(config['model'])(config, train_data)
    if config["wrapper"]:
        from wrappers import WrapperNotSupported, get_wrapper, supports_stack, wrapper_names

        ok, why = supports_stack(config["wrapper"], model, config)
        if not ok:
            raise WrapperNotSupported(why)
        model = model.to(config["device"])  # wrappers read the backbone's tensors while they are built
        for name in wrapper_names(config["wrapper"]):
            model = get_wrapper(name)(config, train_data, model).to(config["device"])
        if any(p.requires_grad for p in model.parameters()):
            config["req_training"] = True  # e.g. a wrapper that trains parameters around a non-gradient backbone
    model = model.to(config["device"])
    live = getattr(config['monitor'], 'live', None) if announce else None
    if live is not None:
        live.set_model(model)  # wrapper stack + backbone for the dashboard diagram
    return model


def get_trainer():
    return getattr(importlib.import_module("common.trainer"), "Trainer")


def init_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def early_stopping(value, best, cur_step, max_step, bigger=True):
    r"""validation-based early stopping

    Args:
        value (float): current result
        best (float): best result
        cur_step (int): the number of consecutive steps that did not exceed the best result
        max_step (int): threshold steps for stopping
        bigger (bool, optional): whether the bigger the better

    Returns:
        tuple:
        - float,
          best result after this step
        - int,
          the number of consecutive steps that did not exceed the best result after this step
        - bool,
          whether to stop
        - bool,
          whether to update
    """
    stop_flag = False
    update_flag = False
    if bigger:
        if value > best:
            cur_step = 0
            best = value
            update_flag = True
        else:
            cur_step += 1
            if cur_step > max_step:
                stop_flag = True
    else:
        if value < best:
            cur_step = 0
            best = value
            update_flag = True
        else:
            cur_step += 1
            if cur_step > max_step:
                stop_flag = True
    return best, cur_step, stop_flag, update_flag


def dict2str(result_dict):
    r"""convert result dict to str

    Args:
        result_dict (dict): result dict

    Returns:
        str: result str
    """

    result_str = ""
    for metric, value in result_dict.items():
        result_str += str(metric) + ": " + "%.04f" % value + "    "
    return result_str


############ LATTICE Utilities #########


def build_knn_neighbourhood(adj, topk):
    knn_val, knn_ind = torch.topk(adj, topk, dim=-1)
    weighted_adjacency_matrix = (torch.zeros_like(adj)).scatter_(-1, knn_ind, knn_val)
    return weighted_adjacency_matrix


def compute_normalized_laplacian(adj):
    rowsum = torch.sum(adj, -1)
    d_inv_sqrt = torch.pow(rowsum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    L_norm = d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)
    return L_norm


def build_sim(context):
    context_norm = context.div(torch.norm(context, p=2, dim=-1, keepdim=True))
    sim = torch.mm(context_norm, context_norm.transpose(1, 0))
    return sim


def get_sparse_laplacian(edge_index, edge_weight, num_nodes, normalization="none"):
    row, col = edge_index[0], edge_index[1]
    deg = torch.zeros(
        num_nodes, dtype=edge_weight.dtype, device=edge_weight.device
    ).scatter_add_(0, row, edge_weight)

    if normalization == "sym":
        deg_inv_sqrt = deg.pow_(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float("inf"), 0)
        edge_weight = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    elif normalization == "rw":
        deg_inv = 1.0 / deg
        deg_inv.masked_fill_(deg_inv == float("inf"), 0)
        edge_weight = deg_inv[row] * edge_weight
    return edge_index, edge_weight


def get_dense_laplacian(adj, normalization="none"):
    if normalization == "sym":
        rowsum = torch.sum(adj, -1)
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
        L_norm = d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)
    elif normalization == "rw":
        rowsum = torch.sum(adj, -1)
        d_inv = torch.pow(rowsum, -1)
        d_inv[torch.isinf(d_inv)] = 0.0
        L_norm = d_inv.unsqueeze(1) * adj
    else:
        L_norm = adj
    return L_norm


def build_knn_normalized_graph(adj, topk, is_sparse, norm_type):
    knn_val, knn_ind = torch.topk(adj, topk, dim=-1)
    if is_sparse:
        row = torch.arange(knn_ind.shape[0]).unsqueeze(1).expand(-1, topk).flatten()
        col = knn_ind.flatten().cpu()
        i = torch.stack([row, col], dim=0)
        v = knn_val.flatten().cpu()
        edge_index, edge_weight = get_sparse_laplacian(
            i, v, normalization=norm_type, num_nodes=adj.shape[0]
        )
        return torch.sparse_coo_tensor(edge_index.cpu(), edge_weight.cpu(), adj.shape)
    else:
        weighted_adjacency_matrix = (torch.zeros_like(adj)).scatter_(
            -1, knn_ind, knn_val
        )
        return get_dense_laplacian(weighted_adjacency_matrix, normalization=norm_type)


def generate_user_graph_dict_from_inter(
    inter_matrix, num_users, max_neighbors=200, chunk_size=4000
):
    """Generates user-user co-interaction graph dictionary efficiently using sparse matrix multiplication."""
    R = inter_matrix.tocsr().copy()
    R.sum_duplicates()
    R.data[:] = 1.0
    RT = R.T.tocsr()

    user_graph_dict = {}
    for start in range(0, num_users, chunk_size):
        end = min(start + chunk_size, num_users)
        sub = R[start:end].dot(RT)
        indptr = sub.indptr
        indices = sub.indices
        data = sub.data
        for row_idx in range(end - start):
            u_id = start + row_idx
            p0, p1 = indptr[row_idx], indptr[row_idx + 1]
            c = indices[p0:p1]
            v = data[p0:p1]
            mask = c != u_id
            c = c[mask]
            v = v[mask]
            n_neighbors = len(v)
            if n_neighbors > max_neighbors:
                part = np.argpartition(-v, max_neighbors)[:max_neighbors]
                c_top = c[part]
                v_top = v[part]
                order = np.argsort(-v_top, kind="stable")
                user_graph_dict[u_id] = [c_top[order].tolist(), v_top[order].tolist()]
            elif n_neighbors > 0:
                order = np.argsort(-v, kind="stable")
                user_graph_dict[u_id] = [c[order].tolist(), v[order].tolist()]
            else:
                user_graph_dict[u_id] = [[], []]
    return user_graph_dict


def load_user_graph(dataloader, n_users, cache_dir):
    """Load neighbors only from a cache scoped to the exact interaction view."""
    from utils.file_io import atomic_open, file_lock

    path = os.path.join(cache_dir, 'user_neighbors.npy')
    with file_lock(path + '.lock'):
        if os.path.isfile(path):
            return np.load(path, allow_pickle=True).item()
        graph = generate_user_graph_dict_from_inter(dataloader.inter_matrix(form='coo'), n_users)
        with atomic_open(path, 'wb') as stream:
            np.save(stream, graph, allow_pickle=True)
        return graph


def build_knn_sparse_laplacian(context, topk, chunk_size=2048):
    """Constructs a sparse normalized Laplacian of a kNN cosine similarity graph without creating dense N x N matrices."""
    context_norm = F.normalize(context, p=2, dim=-1)
    n = context_norm.size(0)
    knn_inds = []
    knn_vals = []
    with torch.no_grad():
        norm_t = context_norm.transpose(1, 0)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sim_chunk = torch.mm(context_norm[start:end], norm_t)
            val_chunk, ind_chunk = torch.topk(sim_chunk, topk, dim=-1)
            knn_inds.append(ind_chunk)
            if not context.requires_grad:
                knn_vals.append(val_chunk)
    knn_ind = torch.cat(knn_inds, dim=0)
    row_ind = torch.arange(n, device=context.device).unsqueeze(1).expand(-1, topk)
    if context.requires_grad:
        knn_val = (context_norm[row_ind] * context_norm[knn_ind]).sum(dim=-1)
    else:
        knn_val = torch.cat(knn_vals, dim=0)

    indices = torch.stack([row_ind.reshape(-1), knn_ind.reshape(-1)], dim=0)
    values = knn_val.reshape(-1)

    row, col = indices[0], indices[1]
    rowsum = torch.zeros(n, dtype=values.dtype, device=values.device).scatter_add_(
        0, row, values
    )
    d_inv_sqrt = torch.pow(rowsum + 1e-7, -0.5)
    d_inv_sqrt = torch.where(
        torch.isinf(d_inv_sqrt), torch.zeros_like(d_inv_sqrt), d_inv_sqrt
    )
    norm_values = d_inv_sqrt[row] * values * d_inv_sqrt[col]
    coo_indices, coo_values = (indices.cpu(), norm_values.cpu()) if context.device.type == 'mps' else (indices, norm_values)
    sparse_adj = torch.sparse_coo_tensor(coo_indices, coo_values, (n, n)).coalesce()
    return indices, norm_values, sparse_adj
