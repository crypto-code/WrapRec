# coding: utf-8
# @email: enoche.chow@gmail.com
r"""
LATTICE
################################################
Reference:
    https://github.com/CRIPAC-DIG/LATTICE
    ACM MM'2021: [Mining Latent Structures for Multimedia Recommendation]
    https://arxiv.org/abs/2104.09036
"""

import os
import random
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
from common.loss import BPRLoss, EmbLoss, L2Loss
from utils.utils import build_sim, compute_normalized_laplacian, build_knn_neighbourhood


class LATTICE(GeneralRecommender):
    def __init__(self, config, dataset):
        super(LATTICE, self).__init__(config, dataset)

        self.embedding_dim = config["embedding_size"]
        self.feat_embed_dim = config["feat_embed_dim"]
        self.weight_size = config["weight_size"]
        self.knn_k = config["knn_k"]
        self.lambda_coeff = config["lambda_coeff"]
        self.cf_model = config["cf_model"]
        self.n_layers = (
            config["n_layers"][0]
            if isinstance(config["n_layers"], list)
            else config["n_layers"]
        )
        self.reg_weight = (
            config["reg_weight"][0]
            if isinstance(config["reg_weight"], list)
            else config["reg_weight"]
        )
        self.build_item_graph = True

        # load dataset info
        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        self.norm_adj = self.get_adj_mat()
        self.norm_adj = self.sparse_adj_to_device(
            self.sparse_mx_to_torch_sparse_tensor(self.norm_adj).float()
        )
        self.item_adj = None

        self.n_ui_layers = len(self.weight_size)
        self.weight_size = [self.embedding_dim] + self.weight_size
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        if config["cf_model"] == "ngcf":
            self.GC_Linear_list = nn.ModuleList()
            self.Bi_Linear_list = nn.ModuleList()
            self.dropout_list = nn.ModuleList()
            dropout_list = config["mess_dropout"]
            for i in range(self.n_ui_layers):
                self.GC_Linear_list.append(
                    nn.Linear(self.weight_size[i], self.weight_size[i + 1])
                )
                self.Bi_Linear_list.append(
                    nn.Linear(self.weight_size[i], self.weight_size[i + 1])
                )
                self.dropout_list.append(nn.Dropout(dropout_list[i]))

        self._dataset_path = os.path.abspath(config["data_path"] + config["dataset"])

        if self.v_feat is not None:
            self.image_embedding = nn.Embedding.from_pretrained(
                self.v_feat, freeze=False
            )
        if self.t_feat is not None:
            self.text_embedding = nn.Embedding.from_pretrained(
                self.t_feat, freeze=False
            )
        self.rebuild_feature_graphs(use_cache=True)

        if self.v_feat is not None:
            self.image_trs = nn.Linear(self.v_feat.shape[1], self.feat_embed_dim)
        if self.t_feat is not None:
            self.text_trs = nn.Linear(self.t_feat.shape[1], self.feat_embed_dim)

        self.modal_weight = nn.Parameter(torch.Tensor([0.5, 0.5]))
        self.softmax = nn.Softmax(dim=0)

    def rebuild_feature_graphs(self, use_cache=False):
        from utils.utils import build_knn_sparse_laplacian

        dataset_path = self._dataset_path
        image_adj_file = os.path.join(
            self.cache_dir(dataset_path),
            "image_adj_{}{}.pt".format(self.knn_k, self.feature_cache_suffix()),
        )
        text_adj_file = os.path.join(
            self.cache_dir(dataset_path),
            "text_adj_{}{}.pt".format(self.knn_k, self.feature_cache_suffix()),
        )
        if self.v_feat is not None:
            if use_cache and os.path.exists(image_adj_file):
                image_adj = torch.load(image_adj_file)
                if not image_adj.is_sparse:
                    image_adj = image_adj.to_sparse_coo().coalesce()
            else:
                _, _, image_adj = build_knn_sparse_laplacian(
                    self.image_embedding.weight.detach(), topk=self.knn_k
                )
                if use_cache:
                    torch.save(image_adj.cpu(), image_adj_file)
            self.image_original_adj = self.sparse_adj_to_device(image_adj)

        if self.t_feat is not None:
            if use_cache and os.path.exists(text_adj_file):
                text_adj = torch.load(text_adj_file)
                if not text_adj.is_sparse:
                    text_adj = text_adj.to_sparse_coo().coalesce()
            else:
                _, _, text_adj = build_knn_sparse_laplacian(
                    self.text_embedding.weight.detach(), topk=self.knn_k
                )
                if use_cache:
                    torch.save(text_adj.cpu(), text_adj_file)
            self.text_original_adj = self.sparse_adj_to_device(text_adj)

    def pre_epoch_processing(self):
        self.build_item_graph = True

    def train(self, mode=True):
        super().train(mode)
        if not mode:
            self.build_item_graph = True

    def get_adj_mat(self):
        R = self.interaction_matrix.tocsr()
        adj_mat = sp.bmat([[None, R], [R.T, None]], format="csr")

        def normalized_adj_single(adj):
            rowsum = np.array(adj.sum(1))
            d_inv = np.power(rowsum, -1).flatten()
            d_inv[np.isinf(d_inv)] = 0.0
            d_mat_inv = sp.diags(d_inv)
            norm_adj = d_mat_inv.dot(adj)
            return norm_adj.tocoo()

        norm_adj_mat = normalized_adj_single(adj_mat + sp.eye(adj_mat.shape[0]))
        return norm_adj_mat.tocsr()

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a scipy sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
        )
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse_coo_tensor(indices, values, shape)

    def _knn_edges(self, feats, chunk_size=2048):
        """Top-k cosine neighbours of every item (self included), WITHOUT normalisation.

        Sparse, chunked equivalent of upstream `build_knn_neighbourhood(build_sim(feats))`;
        the returned similarity values stay differentiable w.r.t. `feats` (as upstream topk).
        """
        feats_norm = F.normalize(feats, p=2, dim=-1)
        n = feats_norm.size(0)
        with torch.no_grad():
            knn_ind = torch.cat(
                [
                    torch.topk(
                        torch.mm(feats_norm[s : s + chunk_size], feats_norm.t()),
                        self.knn_k,
                        dim=-1,
                    )[1]
                    for s in range(0, n, chunk_size)
                ],
                dim=0,
            )
        row = torch.arange(n, device=feats.device).unsqueeze(1).expand(-1, self.knn_k)
        knn_val = (feats_norm[row] * feats_norm[knn_ind]).sum(dim=-1)
        return torch.stack(
            [row.reshape(-1), knn_ind.reshape(-1)], dim=0
        ), knn_val.reshape(-1)

    def _sym_normalize(self, indices, values):
        """D^-1/2 A D^-1/2 of a sparse adjacency given as (possibly duplicate) COO entries;
        duplicates are summed, exactly like upstream `compute_normalized_laplacian` on the dense sum.
        """
        n = self.n_items
        row, col = indices[0], indices[1]
        rowsum = torch.zeros(n, dtype=values.dtype, device=values.device).scatter_add_(
            0, row, values
        )
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_inv_sqrt = torch.where(
            torch.isinf(d_inv_sqrt), torch.zeros_like(d_inv_sqrt), d_inv_sqrt
        )
        return torch.sparse_coo_tensor(
            indices, d_inv_sqrt[row] * values * d_inv_sqrt[col], (n, n)
        ).coalesce()

    @staticmethod
    def _item_spmm(adj, h):
        """adj @ h for the coalesced item graph.

        When the edge weights carry gradients (the learned graph is rebuilt on the first batch of
        every epoch), torch.sparse.mm's backward w.r.t. the sparse matrix forms the DENSE n_items x
        n_items product grad @ h^T before masking it (14.8 GiB on elec -> OOM). The edge-list form
        below is the same sum, and autograd only forms per-edge products (O(nnz * d)).
        """
        if not adj.requires_grad:
            return torch.sparse.mm(adj, h)
        idx, val = adj.indices(), adj.values()
        return torch.zeros_like(h).index_add_(0, idx[0], val.unsqueeze(1) * h[idx[1]])

    def forward(self, adj, build_item_graph=False):
        if self.v_feat is not None:
            image_feats = self.image_trs(self.image_embedding.weight)
        if self.t_feat is not None:
            text_feats = self.text_trs(self.text_embedding.weight)
        if build_item_graph:
            weight = self.softmax(self.modal_weight)

            if self.v_feat is not None and self.t_feat is not None:
                # Upstream LATTICE fuses the RAW top-k similarities (weight[0]*S_v + weight[1]*S_t) and
                # normalises the fused graph ONCE. (The sparse port previously fused the already
                # normalised per-modality graphs and normalised again, which changed edge weights and
                # the gradients reaching image_trs/text_trs/modal_weight.)
                idx_v, val_v = self._knn_edges(image_feats)
                idx_t, val_t = self._knn_edges(text_feats)
                comb_idx = torch.cat([idx_v, idx_t], dim=1)
                comb_val = torch.cat([weight[0] * val_v, weight[1] * val_t], dim=0)
                learned_adj = self._sym_normalize(comb_idx, comb_val)

                original_adj = (
                    weight[0] * self.image_original_adj
                    + weight[1] * self.text_original_adj
                ).coalesce()
            elif self.v_feat is not None:
                learned_adj = self._sym_normalize(*self._knn_edges(image_feats))
                original_adj = self.image_original_adj
            elif self.t_feat is not None:
                learned_adj = self._sym_normalize(*self._knn_edges(text_feats))
                original_adj = self.text_original_adj
            else:
                learned_adj = None
                original_adj = None

            if learned_adj is not None:
                self.item_adj = (
                    (1 - self.lambda_coeff) * learned_adj
                    + self.lambda_coeff * original_adj
                ).coalesce()
            else:
                self.item_adj = None
        else:
            if self.item_adj is not None:
                self.item_adj = self.item_adj.detach()

        h = self.item_id_embedding.weight
        if self.item_adj is not None:
            for i in range(self.n_layers):
                h = self._item_spmm(self.item_adj, h)

        if self.cf_model == "ngcf":
            ego_embeddings = torch.cat(
                (self.user_embedding.weight, self.item_id_embedding.weight), dim=0
            )
            all_embeddings = [ego_embeddings]
            for i in range(self.n_ui_layers):
                side_embeddings = self.sparse_mm(adj, ego_embeddings)
                sum_embeddings = F.leaky_relu(self.GC_Linear_list[i](side_embeddings))
                bi_embeddings = torch.mul(ego_embeddings, side_embeddings)
                bi_embeddings = F.leaky_relu(self.Bi_Linear_list[i](bi_embeddings))
                ego_embeddings = sum_embeddings + bi_embeddings
                ego_embeddings = self.dropout_list[i](ego_embeddings)

                norm_embeddings = F.normalize(ego_embeddings, p=2, dim=1)
                all_embeddings += [norm_embeddings]

            all_embeddings = torch.stack(all_embeddings, dim=1)
            all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
            u_g_embeddings, i_g_embeddings = torch.split(
                all_embeddings, [self.n_users, self.n_items], dim=0
            )
            i_g_embeddings = i_g_embeddings + F.normalize(h, p=2, dim=1)
            return u_g_embeddings, i_g_embeddings
        elif self.cf_model == "lightgcn":
            ego_embeddings = torch.cat(
                (self.user_embedding.weight, self.item_id_embedding.weight), dim=0
            )
            all_embeddings = [ego_embeddings]
            for i in range(self.n_ui_layers):
                side_embeddings = self.sparse_mm(adj, ego_embeddings)
                ego_embeddings = side_embeddings
                all_embeddings += [ego_embeddings]
            all_embeddings = torch.stack(all_embeddings, dim=1)
            all_embeddings = all_embeddings.mean(dim=1, keepdim=False)
            u_g_embeddings, i_g_embeddings = torch.split(
                all_embeddings, [self.n_users, self.n_items], dim=0
            )
            i_g_embeddings = i_g_embeddings + F.normalize(h, p=2, dim=1)
            return u_g_embeddings, i_g_embeddings
        elif self.cf_model == "mf":
            return (
                self.user_embedding.weight,
                self.item_id_embedding.weight + F.normalize(h, p=2, dim=1),
            )

    def bpr_loss(self, users, pos_items, neg_items):
        pos_scores = torch.sum(torch.mul(users, pos_items), dim=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), dim=1)

        regularizer = (
            1.0 / 2 * (users**2).sum()
            + 1.0 / 2 * (pos_items**2).sum()
            + 1.0 / 2 * (neg_items**2).sum()
        )
        regularizer = regularizer / self.batch_size

        maxi = F.logsigmoid(pos_scores - neg_scores)
        mf_loss = -torch.mean(maxi)

        emb_loss = self.reg_weight * regularizer
        reg_loss = 0.0
        return mf_loss, emb_loss, reg_loss

    def calculate_loss(self, interaction):
        users = interaction[0]
        pos_items = interaction[1]
        neg_items = interaction[2]

        ua_embeddings, ia_embeddings = self.forward(
            self.norm_adj, build_item_graph=self.build_item_graph
        )
        self.build_item_graph = False

        u_g_embeddings = ua_embeddings[users]
        pos_i_g_embeddings = ia_embeddings[pos_items]
        neg_i_g_embeddings = ia_embeddings[neg_items]

        batch_mf_loss, batch_emb_loss, batch_reg_loss = self.bpr_loss(
            u_g_embeddings, pos_i_g_embeddings, neg_i_g_embeddings
        )
        return batch_mf_loss + batch_emb_loss + batch_reg_loss

    def full_sort_predict(self, interaction):
        user = interaction[0]

        build_graph = self.item_adj is None or self.build_item_graph
        restore_user_e, restore_item_e = self.forward(
            self.norm_adj, build_item_graph=build_graph
        )
        self.build_item_graph = False
        u_embeddings = restore_user_e[user]

        # dot with all item embedding to accelerate
        scores = torch.matmul(u_embeddings, restore_item_e.transpose(0, 1))
        return scores
