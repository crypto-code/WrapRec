# coding: utf-8
# @email: enoche.chow@gmail.com
"""
Wrap dataset into dataloader
################################################
"""

import math
import torch
import random
import numpy as np
from logging import getLogger
from scipy.sparse import coo_matrix


class AbstractDataLoader(object):
    """:class:`AbstractDataLoader` is an abstract object which would return a batch of data which is loaded by
    :class:`~recbole.data.interaction.Interaction` when it is iterated.
    And it is also the ancestor of all other dataloader.

    Args:
        config (Config): The config of dataloader.
        dataset (Dataset): The dataset of dataloader.
        batch_size (int, optional): The batch_size of dataloader. Defaults to `1`.
        dl_format (InputType, optional): The input type of dataloader. Defaults to
            :obj:`~recbole.utils.enum_type.InputType.POINTWISE`.
        shuffle (bool, optional): Whether the dataloader will be shuffle after a round. Defaults to `False`.

    Attributes:
        dataset (Dataset): The dataset of this dataloader.
        shuffle (bool): If `True`, dataloader will shuffle before every epoch.
        real_time (bool): If `True`, dataloader will do data pre-processing,
            such as neg-sampling and data-augmentation.
        pr (int): Pointer of dataloader.
        step (int): The increment of :attr:`pr` for each batch.
        batch_size (int): The max interaction number for all batch.
    """

    def __init__(
        self,
        config,
        dataset,
        batch_size=1,
        neg_sampling=False,
        shuffle=False,
    ):
        self.config = config
        self.logger = getLogger()
        self.dataset = dataset
        self.dataset_bk = self.dataset.copy(self.dataset.df)
        # if config['model_type'] == ModelType.GENERAL:
        #     self.dataset.df.drop(self.dataset.ts_id, inplace=True, axis=1)
        # elif config['model_type'] == ModelType.SEQUENTIAL:
        #     # sort instances
        #     pass
        self.batch_size = batch_size
        self.step = batch_size
        self.shuffle = shuffle
        self.neg_sampling = neg_sampling
        self.device = config["device"]

        self.sparsity = (
            1 - self.dataset.inter_num / self.dataset.user_num / self.dataset.item_num
        )
        self.pr = 0
        self.inter_pr = 0

    def pretrain_setup(self):
        """This function can be used to deal with some problems after essential args are initialized,
        such as the batch-size-adaptation when neg-sampling is needed, and so on. By default, it will do nothing.
        """
        pass

    def __len__(self):
        return math.ceil(self.pr_end / self.step)

    def __iter__(self):
        if self.shuffle:
            self._shuffle()
        return self

    def __next__(self):
        if self.pr >= self.pr_end:
            self.pr = 0
            self.inter_pr = 0
            raise StopIteration()
        return self._next_batch_data()

    @property
    def pr_end(self):
        """This property marks the end of dataloader.pr which is used in :meth:`__next__()`."""
        raise NotImplementedError("Method [pr_end] should be implemented")

    def _shuffle(self):
        """Shuffle the order of data, and it will be called by :meth:`__iter__()` if self.shuffle is True."""
        raise NotImplementedError("Method [shuffle] should be implemented.")

    def _next_batch_data(self):
        """Assemble next batch of data in form of Interaction, and return these data.

        Returns:
            Interaction: The next batch of data.
        """
        raise NotImplementedError("Method [next_batch_data] should be implemented.")


class TrainDataLoader(AbstractDataLoader):
    """
    General dataloader with negative sampling.
    """

    def __init__(self, config, dataset, batch_size=1, shuffle=False):
        super().__init__(
            config,
            dataset,
            batch_size=batch_size,
            neg_sampling=True,
            shuffle=shuffle,
        )

        # special for training dataloader
        self.history_items_per_u = dict()
        # full items in training.
        self.all_items = self.dataset.df[self.dataset.iid_field].unique().tolist()
        self.all_uids = self.dataset.df[self.dataset.uid_field].unique()
        self.all_items_set = set(self.all_items)
        self.all_users_set = set(self.all_uids)
        self.all_item_len = len(self.all_items)
        # if full sampling
        self.use_full_sampling = config["use_full_sampling"]

        if config["use_neg_sampling"]:
            if self.use_full_sampling:
                self.sample_func = self._get_full_uids_sample
            else:
                self.sample_func = self._get_neg_sample
        else:
            self.sample_func = self._get_non_neg_sample

        self._get_history_items_u()
        self._users_without_negatives = ({u for u, seen in self.history_items_per_u.items()
                                         if len(seen) == self.all_item_len}
                                        if self.sample_func == self._get_neg_sample else set())
        self._set_pairwise_rows()
        self.neighborhood_loss_required = config["use_neighborhood_loss"]
        if self.neighborhood_loss_required:
            self.history_users_per_i = {}
            self._get_history_users_i()
            self.user_user_dict = self._get_my_neighbors(self.config["USER_ID_FIELD"])
            self.item_item_dict = self._get_my_neighbors(self.config["ITEM_ID_FIELD"])

    def pretrain_setup(self):
        """
        Reset dataloader. Outputing the same positive & negative samples with each training.
        :return:
        """
        # sort & random
        if self.shuffle:
            self.dataset = self.dataset_bk.copy(self.dataset_bk.df)
            self._set_pairwise_rows()
        self.all_items.sort()
        if self.use_full_sampling:
            self.all_uids.sort()
        random.shuffle(self.all_items)

    def reference_sequences(self, limit):
        return self.dataset.reference_sequences(limit)

    def _set_pairwise_rows(self):
        # Keep these events in the graph, but avoid an endless negative-sampling loop.
        self._pairwise_rows = (np.flatnonzero(~self.dataset.df[self.dataset.uid_field].isin(self._users_without_negatives))
                               if self._users_without_negatives else None)

    def inter_matrix(self, form="coo", value_field=None):
        """Get sparse matrix that describe interactions between user_id and item_id.

        Sparse matrix has shape (user_num, item_num).

        For a row of <src, tgt>, `matrix[src, tgt] = 1` if `value_field` is `None`,
        else `matrix[src, tgt] = self.inter_feat[src, tgt]`.

        Args:
            form (str, optional): Sparse matrix format. Defaults to `coo`.
            value_field (str, optional): Data of sparse matrix, which should exist in `df_feat`.
                Defaults to `None`.

        Returns:
            scipy.sparse: Sparse matrix in form `coo` or `csr`.
        """
        if not self.dataset.uid_field or not self.dataset.iid_field:
            raise ValueError(
                "dataset doesn't exist uid/iid, thus can not converted to sparse matrix"
            )
        return self._create_sparse_matrix(
            self.dataset.df,
            self.dataset.uid_field,
            self.dataset.iid_field,
            form,
            value_field,
        )

    def _create_sparse_matrix(
        self, df_feat, source_field, target_field, form="coo", value_field=None
    ):
        """Get sparse matrix that describe relations between two fields.

        Source and target should be token-like fields.

        Sparse matrix has shape (`self.num(source_field)`, `self.num(target_field)`).

        For a row of <src, tgt>, `matrix[src, tgt] = 1` if `value_field` is `None`,
        else `matrix[src, tgt] = df_feat[value_field][src, tgt]`.

        Args:
            df_feat (pandas.DataFrame): Feature where src and tgt exist.
            form (str, optional): Sparse matrix format. Defaults to `coo`.
            value_field (str, optional): Data of sparse matrix, which should exist in `df_feat`.
                Defaults to `None`.

        Returns:
            scipy.sparse: Sparse matrix in form `coo` or `csr`.
        """
        src = df_feat[source_field].values
        tgt = df_feat[target_field].values
        if value_field is None:
            data = np.ones(len(df_feat))
        else:
            if value_field not in df_feat.columns:
                raise ValueError(
                    "value_field [{}] should be one of `df_feat`'s features.".format(
                        value_field
                    )
                )
            data = df_feat[value_field].values
        mat = coo_matrix(
            (data, (src, tgt)), shape=(self.dataset.user_num, self.dataset.item_num)
        )

        if form == "coo":
            return mat
        elif form == "csr":
            return mat.tocsr()
        else:
            raise NotImplementedError(
                "sparse matrix format [{}] has not been implemented.".format(form)
            )

    @property
    def pr_end(self):
        if self.use_full_sampling:
            return len(self.all_uids)
        if self._pairwise_rows is not None:
            return len(self._pairwise_rows)
        return len(self.dataset)

    def _shuffle(self):
        self.dataset.shuffle()
        self._set_pairwise_rows()
        if self.use_full_sampling:
            np.random.shuffle(self.all_uids)

    def _next_batch_data(self):
        return self.sample_func()

    def _get_neg_sample(self):
        span = slice(self.pr, self.pr + self.step)
        cur_data = self.dataset[span] if self._pairwise_rows is None else self.dataset[self._pairwise_rows[span]]
        self.pr += self.step
        # to tensor
        user_tensor = (
            torch.tensor(cur_data[self.config["USER_ID_FIELD"]].values)
            .type(torch.LongTensor)
            .to(self.device)
        )
        item_tensor = (
            torch.tensor(cur_data[self.config["ITEM_ID_FIELD"]].values)
            .type(torch.LongTensor)
            .to(self.device)
        )
        batch_tensor = torch.cat(
            (torch.unsqueeze(user_tensor, 0), torch.unsqueeze(item_tensor, 0))
        )
        u_ids = cur_data[self.config["USER_ID_FIELD"]]
        # sampling negative items only in the dataset (train)
        neg_ids = self._sample_neg_ids(u_ids).to(self.device)
        # for neighborhood loss
        if self.neighborhood_loss_required:
            i_ids = cur_data[self.config["ITEM_ID_FIELD"]]
            pos_neighbors, neg_neighbors = self._get_neighborhood_samples(
                i_ids, self.config["ITEM_ID_FIELD"]
            )
            pos_neighbors, neg_neighbors = pos_neighbors.to(
                self.device
            ), neg_neighbors.to(self.device)

            batch_tensor = torch.cat(
                (
                    batch_tensor,
                    neg_ids.unsqueeze(0),
                    pos_neighbors.unsqueeze(0),
                    neg_neighbors.unsqueeze(0),
                )
            )

        # merge negative samples
        else:
            batch_tensor = torch.cat((batch_tensor, neg_ids.unsqueeze(0)))

        return batch_tensor

    def _get_non_neg_sample(self):
        cur_data = self.dataset[self.pr : self.pr + self.step]
        self.pr += self.step
        # to tensor
        user_tensor = (
            torch.tensor(cur_data[self.config["USER_ID_FIELD"]].values)
            .type(torch.LongTensor)
            .to(self.device)
        )
        item_tensor = (
            torch.tensor(cur_data[self.config["ITEM_ID_FIELD"]].values)
            .type(torch.LongTensor)
            .to(self.device)
        )
        batch_tensor = torch.cat(
            (torch.unsqueeze(user_tensor, 0), torch.unsqueeze(item_tensor, 0))
        )
        return batch_tensor

    def _get_full_uids_sample(self):
        user_tensor = (
            torch.tensor(self.all_uids[self.pr : self.pr + self.step])
            .type(torch.LongTensor)
            .to(self.device)
        )
        self.pr += self.step
        return user_tensor

    def _sample_neg_ids(self, u_ids):
        neg_ids = []
        for u in u_ids:
            # random 1 item
            iid = self._random()
            while iid in self.history_items_per_u[u]:
                iid = self._random()
            neg_ids.append(iid)
        return torch.tensor(neg_ids).type(torch.LongTensor)

    def _get_my_neighbors(self, id_str):
        ret_dict = {}
        a2b_dict = (
            self.history_items_per_u
            if id_str == self.config["USER_ID_FIELD"]
            else self.history_users_per_i
        )
        b2a_dict = (
            self.history_users_per_i
            if id_str == self.config["USER_ID_FIELD"]
            else self.history_items_per_u
        )
        for i, j in a2b_dict.items():
            k = set()
            for m in j:
                k |= b2a_dict.get(m, set()).copy()
            k.discard(i)  # remove myself
            ret_dict[i] = k
        return ret_dict

    def _get_neighborhood_samples(self, ids, id_str):
        a2a_dict = (
            self.user_user_dict
            if id_str == self.config["USER_ID_FIELD"]
            else self.item_item_dict
        )
        all_set = (
            self.all_users_set
            if id_str == self.config["USER_ID_FIELD"]
            else self.all_items_set
        )
        pos_ids, neg_ids = [], []
        for i in ids:
            pos_ids_my = a2a_dict[i]
            if len(pos_ids_my) <= 0 or len(pos_ids_my) / len(all_set) > 0.8:
                pos_ids.append(0)
                neg_ids.append(0)
                continue
            pos_id = random.sample(pos_ids_my, 1)[0]
            pos_ids.append(pos_id)
            neg_id = random.sample(all_set, 1)[0]
            while neg_id in pos_ids_my:
                neg_id = random.sample(all_set, 1)[0]
            neg_ids.append(neg_id)
        return torch.tensor(pos_ids).type(torch.LongTensor), torch.tensor(neg_ids).type(
            torch.LongTensor
        )

    def _random(self):
        rd_id = random.sample(self.all_items, 1)[0]
        return rd_id

    def _get_history_items_u(self):
        uid_field = self.dataset.uid_field
        iid_field = self.dataset.iid_field
        # load avail items for all uid
        uid_freq = self.dataset.df.groupby(uid_field)[iid_field]
        for u, u_ls in uid_freq:
            self.history_items_per_u[u] = set(u_ls.values)
        return self.history_items_per_u

    def _get_history_users_i(self):
        uid_field = self.dataset.uid_field
        iid_field = self.dataset.iid_field
        # load avail items for all uid
        iid_freq = self.dataset.df.groupby(iid_field)[uid_field]
        for i, u_ls in iid_freq:
            self.history_users_per_i[i] = set(u_ls.values)
        return self.history_users_per_i


class EvalDataLoader:
    """One held-out item per user; only user IDs enter native backbone prediction."""

    def __init__(self, config, targets, *, context, batch_size):
        self.context = context
        self.batch_size = batch_size
        self.eval_u = torch.as_tensor(targets[context.uid_field].to_numpy(copy=True), dtype=torch.long,
                                      device=config['device'])
        self.items = targets[context.iid_field].to_numpy(dtype=np.int64)[:, None]
        self.catalog = torch.as_tensor(context.catalog, dtype=torch.long, device=config['device'])
        self.empty_mask = torch.empty((2, 0), dtype=torch.long, device=config['device'])

    def __len__(self):
        return math.ceil(len(self.eval_u) / self.batch_size)

    def __iter__(self):
        for users in self.eval_u.split(self.batch_size):
            yield [users, self.empty_mask]  # repeated consumption is eligible

    def get_eval_items(self):
        return self.items

    def get_eval_len_list(self):
        return np.ones(len(self.items), dtype=np.int64)

    def get_eval_users(self):
        return self.eval_u.cpu()
