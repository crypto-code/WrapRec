# coding: utf-8
# @email  : enoche.chow@gmail.com

import os
from hashlib import sha256
import numpy as np
import torch
import torch.nn as nn
from utils.graph_ops import sparse_mm
from utils.file_io import atomic_open


class AbstractRecommender(nn.Module):
    r"""Base class for all models
    """
    def pre_epoch_processing(self):
        pass

    def post_epoch_processing(self):
        pass

    def calculate_loss(self, interaction):
        r"""Calculate the training loss for a batch data.

        Args:
            interaction (Interaction): Interaction class of the batch.

        Returns:
            torch.Tensor: Training loss, shape: []
        """
        raise NotImplementedError

    def predict(self, interaction):
        r"""Predict the scores between users and items.

        Args:
            interaction (Interaction): Interaction class of the batch.

        Returns:
            torch.Tensor: Predicted scores for given users and items, shape: [batch_size]
        """
        raise NotImplementedError

    def full_sort_predict(self, interaction):
        r"""full sort prediction function.
        Given users, calculate the scores between users and all candidate items.

        Args:
            interaction (Interaction): Interaction class of the batch.

        Returns:
            torch.Tensor: Predicted scores for given users and all candidate items,
            shape: [n_batch_users * n_candidate_items]
        """
        raise NotImplementedError
    #
    # def __str__(self):
    #     """
    #     Model prints with number of trainable parameters
    #     """
    #     model_parameters = filter(lambda p: p.requires_grad, self.parameters())
    #     params = sum([np.prod(p.size()) for p in model_parameters])
    #     return super().__str__() + '\nTrainable parameters: {}'.format(params)

    def __str__(self):
        """
        Model prints with number of trainable parameters
        """
        model_parameters = self.parameters()
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + '\nTrainable parameters: {}'.format(params)


class LiveEmbedding(nn.Module):
    """Stand-in for ``nn.Embedding.from_pretrained`` whose ``.weight`` is a plain (possibly differentiable) tensor.

    ``GeneralRecommender.set_modal_features`` swaps the modality embeddings of a backbone for this module, so models
    that read ``self.image_embedding.weight`` / ``self.text_embedding.weight`` see the *current* (e.g. adapted)
    features without any change to the model code. The weight is intentionally not a Parameter: whoever supplies it
    (a wrapper) owns the gradient path and the optimiser entry."""

    def __init__(self, weight, base_weight=None):
        super().__init__()
        self.register_parameter('base_weight', base_weight)
        self.weight = weight

    def forward(self, idx):
        return self.weight[idx]


class GeneralRecommender(AbstractRecommender):
    """This is a abstract general recommender. All the general model should implement this class.
    The base general recommender class provide the basic dataset and parameters information.
    """
    feature_graph_attributes = ()

    def __init__(self, config, dataloader):
        super(GeneralRecommender, self).__init__()
        self._eval_embedding_cache = None
        self.register_load_state_dict_post_hook(lambda module, _: module.clear_eval_embedding())

        # load dataset info
        self.USER_ID = config['USER_ID_FIELD']
        self.ITEM_ID = config['ITEM_ID_FIELD']
        self.NEG_ITEM_ID = config['NEG_PREFIX'] + self.ITEM_ID
        self.n_users = dataloader.dataset.get_user_num()
        self.n_items = dataloader.dataset.get_item_num()
        self._graph_signature = dataloader.dataset.graph_signature

        # load parameters info
        self.batch_size = config['train_batch_size']
        self.device = config['device']

        # load encoded features here
        self.v_feat, self.t_feat = None, None
        if not config['end2end'] and config['is_multimodal_model']:
            dataset_path = os.path.abspath(os.path.join(config['data_path'], config['dataset']))
            # if file exist?
            v_feat_file_path = os.path.join(dataset_path, config['vision_feature_file'])
            t_feat_file_path = os.path.join(dataset_path, config['text_feature_file'])
            if os.path.isfile(v_feat_file_path):
                self.v_feat = torch.from_numpy(np.load(v_feat_file_path, allow_pickle=True)).type(torch.FloatTensor).to(
                    self.device)
            if os.path.isfile(t_feat_file_path):
                self.t_feat = torch.from_numpy(np.load(t_feat_file_path, allow_pickle=True)).type(torch.FloatTensor).to(
                    self.device)

            assert self.v_feat is not None or self.t_feat is not None, 'Features all NONE'
            for attr in ('v_feat', 't_feat'):
                table = getattr(self, attr)
                if table is not None:
                    if table.ndim != 2 or table.shape[0] < self.n_items or not table.shape[1]:
                        raise ValueError(f'{attr} needs a feature row for each original item ID')
                    setattr(self, attr, table[:self.n_items])

        # Tag kNN-graph caches by the feature files actually loaded. Without this,
        # custom features silently reuse raw-feature adjacency caches. The tag also covers the
        # size/mtime of the files, so a re-exported feature file never reuses a stale graph.
        self.feature_cache_tag = ''
        if not config.get('end2end', False) and config.get('is_multimodal_model', False):
            stamp = '|'.join(f'{p}:{os.stat(p).st_size}:{os.stat(p).st_mtime_ns}'
                             for p in (t_feat_file_path, v_feat_file_path) if os.path.isfile(p))
            self.feature_cache_tag = sha256(f'{self.n_items}|{stamp}'.encode()).hexdigest()[:16]

    def cache_dir(self, dataset_path):
        """Feature-only graphs can be shared across leave-one-out contexts, not with old runs."""
        path = os.path.join(dataset_path, 'cache', 'next_item', 'features', type(self).__name__.lower())
        os.makedirs(path, exist_ok=True)
        return path

    def interaction_cache_dir(self, dataset_path):
        """Interaction-derived graphs must use the exact history visible to this snapshot."""
        path = os.path.join(dataset_path, 'cache', 'next_item', 'history', self._graph_signature)
        os.makedirs(path, exist_ok=True)
        return path

    def feature_cache_suffix(self):
        """Filename suffix isolating kNN-graph caches by feature source."""
        return f'_{self.feature_cache_tag}' if self.feature_cache_tag else ''

    @staticmethod
    def save_graph_cache(path, graph):
        """Publish a complete cache file for other model processes to read."""
        with atomic_open(path, 'wb') as stream:
            torch.save(graph, stream)

    def sparse_adj_to_device(self, sparse_adj):
        """Keep the sparse representation on CPU; MPS propagation uses dense edge lists."""
        if torch.device(self.device).type == 'mps':
            return sparse_adj.cpu()
        return sparse_adj.to(self.device)

    def sparse_mm(self, sparse_adj, dense_mat):
        """Use onboard edge-list propagation on MPS and sparse matmul elsewhere."""
        return sparse_mm(sparse_adj, dense_mat)

    def clear_eval_embedding(self):
        self._eval_embedding_cache = None

    def train(self, mode=True):
        if mode or mode != self.training:
            self.clear_eval_embedding()
        return super().train(mode)

    def eval_embedding(self, build):
        """Reuse an eval representation across user batches, never across training or loads."""
        if self.training or torch.is_grad_enabled():
            return build()
        if self._eval_embedding_cache is None:
            self._eval_embedding_cache = build()
        return self._eval_embedding_cache

    # ------------------------------------------------------------------ wrapper hooks
    # Defaults are generic; a backbone only overrides them when it keeps a *derived* copy of the features
    # (``_apply_modal_features``) or builds item-item graphs from them (``rebuild_feature_graphs``).
    @property
    def modal_features(self):
        """Features the backbone *effectively* reads, as ``{'v': image or None, 't': text or None}``.

        Prefers the modality embedding table when the model has one (MMGCF/SLMRec normalise features there or
        on load), so a wrapper that starts from the identity reproduces the backbone exactly."""
        out = {}
        for key, attr, emb in (('v', 'v_feat', 'image_embedding'), ('t', 't_feat', 'text_embedding')):
            table = getattr(self, emb, None)
            out[key] = table.weight.detach() if table is not None and hasattr(table, 'weight') else getattr(self, attr)
        return out

    def modal_parameter(self, key):
        """Return the original modality parameter when a backbone exposes a trainable table."""
        table = getattr(self, {'v': 'image_embedding', 't': 'text_embedding'}[key], None)
        weight = table.base_weight if isinstance(table, LiveEmbedding) else getattr(table, 'weight', None)
        return weight if isinstance(weight, nn.Parameter) and weight.requires_grad else None

    def set_modal_features(self, feats, *, preserve_weights=False):
        """Make the backbone read ``feats`` ({'v': Tensor|None, 't': Tensor|None}) instead of its stored features.

        Tensors may carry gradients; they are consumed as-is in the next forward pass."""
        changed = False
        for key, attr, emb in (('v', 'v_feat', 'image_embedding'), ('t', 't_feat', 'text_embedding')):
            new = feats.get(key)
            if new is None:
                continue
            current = getattr(self, emb, None)
            if new is getattr(self, attr) and (current is None or isinstance(current, LiveEmbedding)):
                continue
            changed = True
            setattr(self, attr, new)
            if isinstance(current, LiveEmbedding):
                current.weight = new
            elif isinstance(current, nn.Embedding):
                setattr(self, emb, LiveEmbedding(new, self.modal_parameter(key) if preserve_weights else None))
        if changed:
            self.clear_eval_embedding()
            self._apply_modal_features()

    def _apply_modal_features(self):
        """Refresh derived holders of the features (e.g. a pre-built feature table). Default: nothing to refresh."""

    def rebuild_feature_graphs(self, use_cache=False):
        """Rebuild item-item graphs from the *current* features. ``use_cache=True`` (only the model's own
        ``__init__`` passes it) allows the raw-feature disk cache; wrapper refreshes never touch it.
        Default: the model has no feature graphs."""

    def user_tables(self):
        """User-ID tables a wrapper may condition on, as ``[(owner_module, attribute_name), ...]``.

        Discovers the usual names on the model and on its ``v_gcn`` / ``t_gcn`` / ``id_gcn`` / ``c_gcn`` parts.
        A table's first ``n_users`` rows are users (some models stack the item rows below them)."""
        found = []
        candidates = [(self, n) for n in ('user_embedding', 'u_embedding', 'user_id_embedding', 'user_text',
                                          'user_image', 'embedding_user', 'id_embedding')]
        for part in ('v_gcn', 't_gcn', 'id_gcn', 'c_gcn'):
            sub = getattr(self, part, None)
            if isinstance(sub, nn.Module):
                candidates += [(sub, 'preference'), (sub, 'id_embedding')]
        for owner, name in candidates:
            obj = getattr(owner, name, None)
            if isinstance(obj, nn.Embedding):
                found.append((obj, 'weight'))
                rows = obj.weight.shape[0]
            elif isinstance(obj, nn.Parameter):
                found.append((owner, name))
                rows = obj.shape[0]
            else:
                continue
            if rows not in (self.n_users, self.n_users + self.n_items):
                found.pop()  # not a user-indexed table
        return found
