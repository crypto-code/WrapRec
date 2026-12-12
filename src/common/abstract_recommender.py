# coding: utf-8
# @email  : enoche.chow@gmail.com

import os
import numpy as np
import torch
import torch.nn as nn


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


class GeneralRecommender(AbstractRecommender):
    """This is a abstract general recommender. All the general model should implement this class.
    The base general recommender class provide the basic dataset and parameters information.
    """
    def __init__(self, config, dataloader):
        super(GeneralRecommender, self).__init__()

        # load dataset info
        self.USER_ID = config['USER_ID_FIELD']
        self.ITEM_ID = config['ITEM_ID_FIELD']
        self.NEG_ITEM_ID = config['NEG_PREFIX'] + self.ITEM_ID
        self.n_users = dataloader.dataset.get_user_num()
        self.n_items = dataloader.dataset.get_item_num()

        # load parameters info
        self.batch_size = config['train_batch_size']
        self.device = config['device']

        # load encoded features here
        self.v_feat, self.t_feat = None, None
        if not config['end2end'] and config['is_multimodal_model']:
            dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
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

        # Tag kNN-graph caches by the feature files actually loaded. Without this,
        # custom features silently reuse raw-feature adjacency caches. The tag also covers the
        # size/mtime of the files, so a re-exported feature file never reuses a stale graph.
        self.feature_cache_tag = ''
        if not config.get('end2end', False) and config.get('is_multimodal_model', False):
            feat_files = '|'.join([
                str(config.get('text_feature_file', '')),
                str(config.get('vision_feature_file', '')),
            ]).lower()
            if ('text_feat.npy' not in feat_files) or ('image_feat.npy' not in feat_files):
                import hashlib
                stamp = '|'.join(f'{os.path.basename(p)}:{os.stat(p).st_size}:{int(os.stat(p).st_mtime)}'
                                 for p in (t_feat_file_path, v_feat_file_path) if os.path.isfile(p))
                self.feature_cache_tag = hashlib.md5((feat_files + '|' + stamp).encode('utf-8')).hexdigest()[:8]

    @staticmethod
    def cache_dir(dataset_path):
        """data/<dataset>/cache/: generated caches (kNN graphs of the models) stay out of the raw dataset folder."""
        path = os.path.join(dataset_path, 'cache')
        os.makedirs(path, exist_ok=True)
        return path

    def feature_cache_suffix(self):
        """Filename suffix isolating kNN-graph caches by feature source."""
        return f'_{self.feature_cache_tag}' if self.feature_cache_tag else ''

    def sparse_adj_to_device(self, sparse_adj):
        """Safely moves sparse adjacency matrix to device, keeping on CPU for MPS due to lack of SparseMPS support."""
        if str(self.device) == 'mps' or (isinstance(self.device, torch.device) and self.device.type == 'mps'):
            return sparse_adj.cpu()
        return sparse_adj.to(self.device)

    def sparse_mm(self, sparse_adj, dense_mat):
        """Executes sparse matrix multiplication safely across CUDA, MPS, and CPU."""
        if dense_mat.device.type == 'mps' and sparse_adj.device.type == 'cpu':
            return torch.sparse.mm(sparse_adj, dense_mat.cpu()).to(dense_mat.device)
        elif sparse_adj.device != dense_mat.device:
            return torch.sparse.mm(sparse_adj.to(dense_mat.device), dense_mat)
        return torch.sparse.mm(sparse_adj, dense_mat)
