# coding: utf-8
# @email: enoche.chow@gmail.com

"""
Run application
##########################
"""
from logging import getLogger
from itertools import product
from utils.dataset import RecDataset
from utils.dataloader import TrainDataLoader, EvalDataLoader
from utils.logger import init_logger
from utils.configurator import Config
from utils.device import evaluation_batch_size
from utils.utils import init_seed, build_model, get_trainer, dict2str
import platform
import os


def quick_start(model, dataset, config_dict, save_model=True, mg=False, monitor=None):
    # merge config dict
    config = config_dict if isinstance(config_dict, Config) else Config(model, dataset, config_dict, mg)
    config['monitor'] = monitor
    init_logger(config)
    logger = getLogger()
    # print config infor
    logger.info('██Server: \t' + platform.node())
    logger.info('██Dir: \t' + os.getcwd() + '\n')
    logger.info(config)

    # load data
    dataset = RecDataset(config)
    # print dataset statistics
    logger.info(str(dataset))

    train_dataset, valid_dataset, test_dataset = dataset.split()
    logger.info('\n====Training====\n' + str(train_dataset))
    logger.info('\n====Validation====\n' + str(valid_dataset))
    logger.info('\n====Testing====\n' + str(test_dataset))

    train_batch_size = int(config['train_batch_size'] or 2048)
    eval_batch_size = evaluation_batch_size(config, dataset.get_item_num())
    config['eval_batch_size'] = eval_batch_size

    # wrap into dataloader
    train_data = TrainDataLoader(config, train_dataset, batch_size=train_batch_size, shuffle=True)
    (valid_data, test_data) = (
        EvalDataLoader(config, valid_dataset, additional_dataset=train_dataset, batch_size=eval_batch_size),
        EvalDataLoader(config, test_dataset, additional_dataset=train_dataset, batch_size=eval_batch_size))

    ############ Dataset loadded, run model
    hyper_ret = []
    val_metric = str(config['valid_metric'] or 'Recall@20').lower()
    best_valid_value = -float('inf')
    idx = best_test_idx = 0
    best_valid_score = 0.0
    best_valid_result = {}
    best_test_upon_valid = {}

    if not monitor:
        logger.info('\n\n=================================\n\n')

    # hyper-parameters
    hyper_ls = []
    hyper_params = list(config['hyper_parameters'] or [])
    if "seed" not in hyper_params:
        hyper_params = ['seed'] + hyper_params
    config['hyper_parameters'] = hyper_params
    for i in hyper_params:
        val = config[i]
        if val is None:
            hyper_ls.append([None])
        elif isinstance(val, list):
            if not config.get('grid_search', False):
                hyper_ls.append([val[0]])
            else:
                hyper_ls.append(val)
        else:
            hyper_ls.append([val])
    # combinations
    combinators = list(product(*hyper_ls)) if hyper_ls else [()]
    total_loops = len(combinators)
    for hyper_tuple in combinators:
        # random seed reset
        for j, k in zip(config['hyper_parameters'], hyper_tuple):
            config[j] = k
        init_seed(config['seed'])

        if not monitor:
            logger.info('========={}/{}: Parameters:{}={}======='.format(
                idx+1, total_loops, config['hyper_parameters'], hyper_tuple))

        # set random state of dataloader
        train_data.pretrain_setup()
        # model loading and initialization
        model = build_model(config, train_data)
        logger.info(model)

        # trainer loading and initialization
        trainer = get_trainer()(config, model, mg)
        # debug
        # model training
        best_valid_score, best_valid_result, best_test_upon_valid = trainer.fit(
            train_data, valid_data=valid_data, test_data=test_data, saved=save_model, monitor=monitor
        )
        #########
        hyper_ret.append((hyper_tuple, best_valid_result, best_test_upon_valid))

        if getattr(trainer, 'is_completed_run', False):
            break

        # select the combination by VALIDATION score (selecting on test would leak test data)
        if best_valid_result.get(val_metric, -float('inf')) > best_valid_value:
            best_valid_value = best_valid_result.get(val_metric, -float('inf'))
            best_test_idx = idx
        idx += 1

        logger.info('best valid result: {}'.format(dict2str(best_valid_result)))
        logger.info('test result: {}'.format(dict2str(best_test_upon_valid)))
        logger.info('████Current BEST████:\nParameters: {}={},\n'
                    'Valid: {},\nTest: {}\n\n\n'.format(config['hyper_parameters'],
            hyper_ret[best_test_idx][0], dict2str(hyper_ret[best_test_idx][1]), dict2str(hyper_ret[best_test_idx][2])))

    # log info
    logger.info('\n============All Over=====================')
    for (p, k, v) in hyper_ret:
        logger.info('Parameters: {}={},\n best valid: {},\n best test: {}'.format(config['hyper_parameters'],
                                                                                  p, dict2str(k), dict2str(v)))

    logger.info('\n\n█████████████ BEST ████████████████')
    logger.info('\tParameters: {}={},\nValid: {},\nTest: {}\n\n'.format(config['hyper_parameters'],
                                                                   hyper_ret[best_test_idx][0],
                                                                   dict2str(hyper_ret[best_test_idx][1]),
                                                                   dict2str(hyper_ret[best_test_idx][2])))
    # return the validation-selected combination (not merely the last one trained)
    if hyper_ret and best_test_idx < len(hyper_ret):
        _, best_valid_result, best_test_upon_valid = hyper_ret[best_test_idx]
        best_valid_score = best_valid_result.get(val_metric, best_valid_score)
    return best_valid_score, best_valid_result, best_test_upon_valid
