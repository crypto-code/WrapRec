# coding: utf-8
# @email: enoche.chow@gmail.com

r"""
################################
"""

from copy import deepcopy
import gc
import os
import itertools
import torch
import torch.optim as optim
from torch.nn.utils.clip_grad import clip_grad_norm_

from time import time
from logging import getLogger

from utils.utils import build_model, early_stopping, dict2str, init_seed
from utils.data_pipeline import context_train_loader
from utils.topk_evaluator import TopKEvaluator, ranked_items
from utils.results_store import ckpt_file, load_state_strict
from utils.file_io import atomic_open


class AbstractTrainer(object):
    r"""Trainer Class is used to manage the training and evaluation processes of recommender system models.
    AbstractTrainer is an abstract class in which the fit() and evaluate() method should be implemented according
    to different training and evaluation strategies.
    """

    def __init__(self, config, model):
        self.config = config
        self.model = model

    def fit(self, train_data):
        r"""Train the model based on the train data."""
        raise NotImplementedError("Method [next] should be implemented.")

    def evaluate(self, eval_data):
        r"""Evaluate the model based on the eval data."""

        raise NotImplementedError("Method [next] should be implemented.")


class Trainer(AbstractTrainer):
    r"""The basic Trainer for basic training and evaluation strategies in recommender systems. This class defines common
     functions for training and evaluation processes of most recommender system models, including fit(), evaluate(),
    and some other features helpful for model training and evaluation.

     Generally speaking, this class can serve most recommender system models, If the training process of the model is to
     simply optimize a single loss without involving any complex training strategies, such as adversarial learning,
     pre-training and so on.

     Initializing the Trainer needs two parameters: `config` and `model`. `config` records the parameters information
     for controlling training and evaluation, such as `learning_rate`, `epochs`, `eval_step` and so on.
     More information can be found in [placeholder]. `model` is the instantiated object of a Model Class.

    """

    def __init__(self, config, model, mg=False):
        super(Trainer, self).__init__(config, model)

        self.logger = getLogger()
        self.learner = config["learner"]
        lr = config["learning_rate"]
        self.learning_rate = lr[0] if isinstance(lr, list) else lr
        self.epochs = (
            config["epochs"][0]
            if isinstance(config["epochs"], list)
            else config["epochs"]
        )
        self.eval_step = min(config["eval_step"], self.epochs)
        self.stopping_step = (
            config["stopping_step"][0]
            if isinstance(config["stopping_step"], list)
            else config["stopping_step"]
        )
        self.clip_grad_norm = config["clip_grad_norm"]
        self.valid_metric = config["valid_metric"].lower()
        self.valid_metric_bigger = config["valid_metric_bigger"]
        self.test_batch_size = config["eval_batch_size"]
        self.device = config["device"]
        self.weight_decay = 0.0
        if config["weight_decay"] is not None:
            wd = config["weight_decay"]
            self.weight_decay = eval(wd) if isinstance(wd, str) else wd

        self.req_training = config["req_training"]

        self.start_epoch = 0
        self.cur_step = 0
        self.best_epoch = 1

        tmp_dd = {}
        for j, k in list(itertools.product(config["metrics"], config["topk"])):
            tmp_dd[f"{j.lower()}@{k}"] = 0.0
        self.best_valid_score = -1
        self.best_valid_result = tmp_dd
        self.best_test_upon_valid = tmp_dd
        self.optimizer = self._build_optimizer()

        # fac = lambda epoch: 0.96 ** (epoch / 50)
        lr_scheduler = config["learning_rate_scheduler"]  # check zero?
        fac = lambda epoch: lr_scheduler[0] ** (epoch / lr_scheduler[1])
        scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=fac)
        self.lr_scheduler = scheduler

        self.eval_type = config["eval_type"]
        self.evaluator = TopKEvaluator(config)

        self.item_tensor = None
        self.tot_item_num = None
        self.mg = mg
        self.alpha1 = config["alpha1"]
        self.alpha2 = config["alpha2"]
        self.beta = config["beta"]

    def _param_groups(self):
        """Backbone parameters use the base lr / weight decay. Parameters owned by wrappers
        (``model.wrapper_params()``, see src/wrappers/) form a second group with `wrapper_lr` / `wrapper_wd` when
        those are set. Plain models yield a single group."""
        wrapper_lr, wrapper_wd = self.config["wrapper_lr"], self.config["wrapper_wd"]
        if not self.config["wrapper"] or (wrapper_lr is None and wrapper_wd is None):
            return self.model.parameters()
        own_ids = {id(p) for p in self.model.wrapper_params()}
        own = [p for p in self.model.parameters() if id(p) in own_ids]
        rest = [p for p in self.model.parameters() if id(p) not in own_ids]
        groups = [{"params": rest}] if rest else []
        if own:
            groups.append({
                "params": own,
                "lr": float(wrapper_lr) if wrapper_lr is not None else self.learning_rate,
                "weight_decay": float(wrapper_wd) if wrapper_wd is not None else self.weight_decay,
            })
        return groups

    def _build_optimizer(self):
        r"""Init the Optimizer

        Returns:
            torch.optim: the optimizer
        """
        params = self._param_groups()
        if self.learner.lower() == "adam":
            optimizer = optim.Adam(
                params, lr=self.learning_rate, weight_decay=self.weight_decay
            )
        elif self.learner.lower() == "sgd":
            optimizer = optim.SGD(
                params, lr=self.learning_rate, weight_decay=self.weight_decay
            )
        elif self.learner.lower() == "adagrad":
            optimizer = optim.Adagrad(
                params, lr=self.learning_rate, weight_decay=self.weight_decay
            )
        elif self.learner.lower() == "rmsprop":
            optimizer = optim.RMSprop(
                params, lr=self.learning_rate, weight_decay=self.weight_decay
            )
        else:
            self.logger.warning(
                "Received unrecognized optimizer, set default Adam optimizer"
            )
            optimizer = optim.Adam(params, lr=self.learning_rate)
        return optimizer

    def _train_epoch(self, train_data, epoch_idx, loss_func=None):
        r"""Train the model in an epoch

        Args:
            train_data (DataLoader): The train data.
            epoch_idx (int): The current epoch id.
            loss_func (function): The loss function of :attr:`model`. If it is `None`, the loss function will be
                :attr:`self.model.calculate_loss`. Defaults to `None`.

        Returns:
            float/tuple: The sum of loss returned by all batches in this epoch. If the loss in each batch contains
            multiple parts and the model return these multiple parts loss instead of the sum of loss, It will return a
            tuple which includes the sum of loss in each part.
        """
        if not self.req_training:
            return 0.0, []
        self.model.train()
        loss_func = loss_func or self.model.calculate_loss
        total_loss = None
        total_batches = len(train_data)
        if total_batches == 0:
            raise ValueError('No eligible training batches; every user may have exhausted the negative pool')
        if hasattr(self, "monitor") and self.monitor:
            self.monitor.start_epoch(epoch_idx, total_batches)

        for batch_idx, interaction in enumerate(train_data):
            self.optimizer.zero_grad()
            mirror_step = self.mg and batch_idx % self.beta == 0
            second_inter = interaction.clone() if mirror_step else None
            losses = loss_func(interaction)

            if isinstance(losses, tuple):
                loss = sum(losses)
                loss_tuple = tuple(per_loss.item() for per_loss in losses)
                total_loss = (
                    loss_tuple
                    if total_loss is None
                    else tuple(map(sum, zip(total_loss, loss_tuple)))
                )
            else:
                loss = losses
                total_loss = (
                    losses.item() if total_loss is None else total_loss + losses.item()
                )
            if self._check_nan(loss):
                self.logger.info(
                    "Loss is nan at epoch: {}, batch index: {}. Exiting.".format(
                        epoch_idx, batch_idx
                    )
                )
                return loss, torch.tensor(0.0)

            if (
                hasattr(self, "monitor")
                and self.monitor
                and (batch_idx % 2 == 0 or batch_idx == total_batches - 1)
            ):
                batch_loss_val = (
                    sum(x.item() for x in losses) if isinstance(losses, tuple) else losses.item()
                )  # the total that is back-propagated, not just the first term
                if batch_idx == 0 and getattr(self.monitor, "live", None):
                    self.monitor.live.set_terms(getattr(self.model, "term_names", None))
                self.monitor.update_batch(batch_idx + 1, total_batches, batch_loss_val)

            if mirror_step:
                first_loss = self.alpha1 * loss
                first_loss.backward()

                self.optimizer.step()
                self.optimizer.zero_grad()

                losses = loss_func(second_inter)
                if isinstance(losses, tuple):
                    loss = sum(losses)
                else:
                    loss = losses

                if self._check_nan(loss):
                    self.logger.info(
                        "Loss is nan at epoch: {}, batch index: {}. Exiting.".format(
                            epoch_idx, batch_idx
                        )
                    )
                    return loss, torch.tensor(0.0)
                second_loss = -1 * self.alpha2 * loss
                second_loss.backward()
            else:
                loss.backward()

            if self.clip_grad_norm:
                clip_grad_norm_(self.model.parameters(), **self.clip_grad_norm)
            self.optimizer.step()
            # for test
            # if batch_idx == 0:
            #    break
        return total_loss, []

    def _valid_epoch(self, valid_data):
        r"""Valid the model with valid data

        Args:
            valid_data (DataLoader): the valid data

        Returns:
            float: valid score
            dict: valid result
        """
        valid_result = self.evaluate(valid_data)
        valid_score = (
            valid_result[self.valid_metric]
            if self.valid_metric
            else valid_result["NDCG@20"]
        )
        return valid_score, valid_result

    def _check_nan(self, loss):
        if not torch.isfinite(loss):
            # raise ValueError('Training loss is nan')
            return True

    def _generate_train_loss_output(self, epoch_idx, s_time, e_time, losses):
        train_loss_output = "epoch %d training [time: %.2fs, " % (
            epoch_idx,
            e_time - s_time,
        )
        if isinstance(losses, tuple):
            train_loss_output += ", ".join(
                "train_loss%d: %.4f" % (idx + 1, loss)
                for idx, loss in enumerate(losses)
            )
        else:
            train_loss_output += "train loss: %.4f" % losses
        return train_loss_output + "]"

    def fit(
        self,
        train_data,
        valid_data=None,
        test_data=None,
        saved=True,
        verbose=True,
        monitor=None,
    ):
        r"""Train the model based on the train data and the valid data.

        Args:
            train_data (DataLoader): the train data
            valid_data (DataLoader, optional): the valid data, default: None.
                                               If it's None, the early_stopping is invalid.
            test_data (DataLoader, optional): None
            verbose (bool, optional): whether to write training and evaluation information to logger, default: True
            saved (bool, optional): whether to save the model parameters, default: True
            monitor (TrainingStudioMonitor, optional): Live rich terminal monitor

        Returns:
             (float, dict): best valid score and best valid result. If valid_data is None, it returns (-1, None)
        """
        monitor = monitor or self.config["monitor"]
        self.monitor = monitor

        # Checkpoint directory and naming setup
        ckpt_dir = (
            self.config["checkpoint_dir"] if self.config["checkpoint_dir"] else "saved"
        )
        if not os.path.isabs(ckpt_dir):
            base_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..")
            )
            save_dir = os.path.join(base_dir, ckpt_dir)
        else:
            save_dir = ckpt_dir

        model_name = self.config["model"]
        dataset_name = self.config["dataset"]
        mode_tag = self.config["feature_tag"] or "raw"

        # <save_dir>/baseline/ for the raw backbones, <save_dir>/<wrapper>/ for a wrapper (see utils.results_store)
        best_ckpt_file = ckpt_file(save_dir, model_name, dataset_name, mode_tag, "best")
        latest_ckpt_file = ckpt_file(save_dir, model_name, dataset_name, mode_tag, "latest")
        os.makedirs(os.path.dirname(best_ckpt_file), exist_ok=True)
        best_state = None

        def load_checkpoint(path):
            try:
                checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            except TypeError:
                checkpoint = torch.load(path, map_location='cpu')
            if checkpoint.get('config', {}).get('next_item_signature') != self.config['next_item_signature']:
                raise ValueError('Leave-one-out data differs from the saved run')
            return checkpoint

        def finish_next_item_test():
            # Same selected weights, but the penultimate event is now observed in each user's context.
            best = load_checkpoint(best_ckpt_file) if saved else {'state_dict': best_state}
            del self.model, self.optimizer, self.lr_scheduler
            gc.collect()
            init_seed(self.config['seed'])
            self.model = build_model(self.config, context_train_loader(self.config, test_data), announce=False)
            load_state_strict(self.model, best['state_dict'])
            self.best_test_upon_valid = best.get('best_test_upon_valid') or self.evaluate(test_data, is_test=True)
            self.logger.info('test result at best validation epoch: %s', dict2str(self.best_test_upon_valid))
            if saved and not best.get('best_test_upon_valid'):
                best['best_test_upon_valid'] = self.best_test_upon_valid
                with atomic_open(best_ckpt_file, 'wb') as stream:
                    torch.save(best, stream)

        def drop_latest():
            # <M>-<ds>-<tag>-latest.pth is only a mid-run resume point: once the run has finished
            # (early stop or last epoch) and -best.pth exists, keep just the best checkpoint.
            if saved and os.path.exists(latest_ckpt_file) and os.path.exists(best_ckpt_file):
                try:
                    os.remove(latest_ckpt_file)
                    self.logger.info(f"🧹 Run finished; removed resume file {latest_ckpt_file}")
                except OSError as e:
                    self.logger.warning(f"Could not remove {latest_ckpt_file}: {e}")

        # Resume support: check if existing latest checkpoint can be resumed
        resume_enabled = self.config.get("resume", True) and not self.config.get(
            "force_retrain", False
        )
        resume_enabled = resume_enabled and saved
        if resume_enabled and os.path.exists(latest_ckpt_file):
            try:
                ckpt = load_checkpoint(latest_ckpt_file)
                is_converged = ckpt.get("converged", False)
                ckpt_epoch = ckpt.get("epoch", 0)
                if is_converged or ckpt_epoch >= self.epochs - 1:
                    # Model already finished/converged
                    self.logger.info(
                        f"✨ [RESUME] Run for {model_name} on {dataset_name} ({mode_tag}) already completed at epoch {ckpt_epoch + 1}. Restoring best results."
                    )
                    if "state_dict" in ckpt:
                        load_state_strict(self.model, ckpt["state_dict"])
                    self.best_valid_score = ckpt.get("best_valid_score", -1)
                    self.best_valid_result = ckpt.get("best_valid_result", {})
                    self.best_test_upon_valid = ckpt.get("best_test_upon_valid", {})
                    self.best_epoch = ckpt.get("best_epoch", ckpt_epoch + 1)
                    del ckpt
                    finish_next_item_test()
                    self.is_completed_run = True
                    drop_latest()
                    if monitor:
                        monitor.finish_job(
                            best_valid_score=self.best_valid_score,
                            best_test_result=self.best_test_upon_valid,
                            best_epoch=self.best_epoch,
                            status="✓ CONVERGED" if is_converged else "✓ COMPLETED",
                        )
                    return (
                        self.best_valid_score,
                        self.best_valid_result,
                        self.best_test_upon_valid,
                    )
                else:
                    # Partially completed run, restore state and continue
                    load_state_strict(self.model, ckpt["state_dict"])
                    if "optimizer_state_dict" in ckpt:
                        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                    if "lr_scheduler_state_dict" in ckpt:
                        self.lr_scheduler.load_state_dict(
                            ckpt["lr_scheduler_state_dict"]
                        )
                    self.start_epoch = ckpt_epoch + 1
                    self.best_epoch = ckpt.get("best_epoch", self.start_epoch)
                    self.best_valid_score = ckpt.get("best_valid_score", -1)
                    self.cur_step = ckpt.get("cur_step", 0)
                    self.best_valid_result = ckpt.get("best_valid_result", {})
                    self.best_test_upon_valid = ckpt.get("best_test_upon_valid", {})
                    if monitor:
                        monitor.current_best_valid = max(
                            0.0, float(self.best_valid_score)
                        )
                    self.logger.info(
                        f"🔄 [RESUME] Resuming {model_name} on {dataset_name} ({mode_tag}) from epoch {self.start_epoch} (Epoch {self.start_epoch + 1}/{self.epochs}) (Best valid {self.valid_metric}: {self.best_valid_score:.4f})"
                    )
                    del ckpt
            except Exception as e:
                raise RuntimeError(f'Cannot resume {latest_ckpt_file}; use --force_retrain to start over') from e

        stop_flag = False
        diverged = False
        epoch_idx = self.start_epoch
        for epoch_idx in range(self.start_epoch, self.epochs):
            # train
            training_start_time = time()
            self.model.pre_epoch_processing()
            train_loss, _ = self._train_epoch(train_data, epoch_idx)
            if torch.is_tensor(train_loss):
                # get nan loss: keep the resume file, the run did not finish
                diverged = True
                break
            self.lr_scheduler.step()

            training_end_time = time()
            train_loss_output = self._generate_train_loss_output(
                epoch_idx, training_start_time, training_end_time, train_loss
            )
            post_info = self.model.post_epoch_processing()
            self.logger.info(train_loss_output)
            if post_info is not None:
                self.logger.info(post_info)

            # eval: To ensure the test result is the best model under validation data, set self.eval_step == 1
            if (epoch_idx + 1) % self.eval_step == 0:
                valid_start_time = time()
                if monitor:
                    monitor.update_eval(epoch_idx)
                valid_score, valid_result = self._valid_epoch(valid_data)
                self.best_valid_score, self.cur_step, stop_flag, update_flag = (
                    early_stopping(
                        valid_score,
                        self.best_valid_score,
                        self.cur_step,
                        max_step=self.stopping_step,
                        bigger=self.valid_metric_bigger,
                    )
                )
                valid_end_time = time()
                valid_score_output = (
                    "epoch %d evaluating [time: %.2fs, valid_score: %f]"
                    % (epoch_idx, valid_end_time - valid_start_time, valid_score)
                )
                valid_result_output = "valid result: \n" + dict2str(valid_result)
                self.logger.info(valid_score_output)
                self.logger.info(valid_result_output)
                if update_flag:
                    self.best_epoch = epoch_idx + 1
                    update_output = (
                        "██ "
                        + self.config["model"]
                        + f"--Best validation results updated at epoch {self.best_epoch}!!!"
                    )
                    self.logger.info(update_output)
                    self.best_valid_result = valid_result
                    self.best_test_upon_valid = {}
                    if not saved:
                        best_state = deepcopy(self.model.state_dict())

                    # Persist best checkpoint
                    if saved:
                        clean_cfg = {
                            k: v
                            for k, v in getattr(
                                self.config, "final_config_dict", {}
                            ).items()
                            if isinstance(v, (str, int, float, bool, list, tuple, dict))
                            and k != "monitor"
                        }
                        best_payload = {
                            "model_name": model_name,
                            "dataset_name": dataset_name,
                            "feature_mode": mode_tag,
                            "epoch": epoch_idx,
                            "best_epoch": self.best_epoch,
                            "best_valid_score": self.best_valid_score,
                            "cur_step": self.cur_step,
                            "converged": False,
                            "best_valid_result": self.best_valid_result,
                            "best_test_upon_valid": self.best_test_upon_valid,
                            "state_dict": self.model.state_dict(),
                            "config": clean_cfg,
                        }
                        with atomic_open(best_ckpt_file, 'wb') as stream:
                            torch.save(best_payload, stream)
                        del best_payload
                        self.logger.info(f"💾 Best checkpoint saved: {best_ckpt_file}")

                # Mid-run resume checkpoint (weights + Adam/scheduler state, ~2.5x the size of
                # -best.pth). On by default; it is removed once the cell finishes, so only
                # <model>-<dataset>-<tag>-best.pth stays. --no_save_latest turns it off (an
                # interrupted cell then restarts from epoch 0).
                if saved and self.config.get("save_latest", True):
                    clean_cfg = {
                        k: v
                        for k, v in getattr(
                            self.config, "final_config_dict", {}
                        ).items()
                        if isinstance(v, (str, int, float, bool, list, tuple, dict))
                        and k != "monitor"
                    }
                    latest_payload = {
                        "model_name": model_name,
                        "dataset_name": dataset_name,
                        "feature_mode": mode_tag,
                        "epoch": epoch_idx,
                        "best_epoch": self.best_epoch,
                        "best_valid_score": self.best_valid_score,
                        "cur_step": self.cur_step,
                        "converged": stop_flag,
                        "best_valid_result": self.best_valid_result,
                        "best_test_upon_valid": self.best_test_upon_valid,
                        "state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
                        "config": clean_cfg,
                    }
                    with atomic_open(latest_ckpt_file, 'wb') as stream:
                        torch.save(latest_payload, stream)
                    del latest_payload

                if monitor:
                    monitor.finish_epoch(
                        epoch_idx=epoch_idx,
                        train_loss=train_loss,
                        valid_score=valid_score,
                        test_result={},
                        is_best=update_flag,
                        early_stopped=stop_flag,
                    )

                if stop_flag:
                    stop_output = (
                        "+++++Finished training, best eval result in epoch %d"
                        % (epoch_idx - self.cur_step * self.eval_step)
                    )
                    self.logger.info(stop_output)
                    break

        if diverged:
            raise RuntimeError('Nonfinite training loss; no next-item test result was published')
        finish_next_item_test()
        drop_latest()
        best_epoch = max(1, self.best_epoch)
        if monitor:
            monitor.finish_job(
                best_valid_score=self.best_valid_score,
                best_test_result=self.best_test_upon_valid,
                best_epoch=best_epoch,
                status="✓ CONVERGED" if stop_flag else "✓ COMPLETED",
            )

        return self.best_valid_score, self.best_valid_result, self.best_test_upon_valid

    @torch.no_grad()
    def evaluate(self, eval_data, is_test=False, idx=0):
        r"""Evaluate the model based on the eval data.
        Returns:
            dict: eval result, key is the eval metric and value in the corresponding metric value
        """
        self.model.eval()

        # batch full users
        batch_matrix_list = []
        for batch in eval_data:
            batch_matrix_list.append(ranked_items(self.model, eval_data, batch, max(self.evaluator.topk)).cpu())
        return self.evaluator.evaluate(
            batch_matrix_list, eval_data, is_test=is_test, idx=idx
        )
