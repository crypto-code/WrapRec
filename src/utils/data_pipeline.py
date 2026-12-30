"""Build the same protocol views for training and checkpoint re-evaluation."""

from logging import getLogger

from .dataloader import EvalDataLoader, TrainDataLoader
from .dataset import RecDataset
from .device import evaluation_batch_size


def make_loaders(config):
    if config.get('protocol', 'sequential') == 'sequential':
        from .sequential import sequential_loaders

        return sequential_loaders(config)

    dataset = RecDataset(config)
    train, valid, test = dataset.split()
    logger = getLogger()
    logger.info(str(dataset))
    for label, split in zip(('Training', 'Validation', 'Testing'), (train, valid, test)):
        logger.info('\n====%s====\n%s', label, split)
    batch_size = int(config['train_batch_size'] or 2048)
    eval_size = evaluation_batch_size(config, dataset.get_item_num())
    config['eval_batch_size'] = eval_size
    return (TrainDataLoader(config, train, batch_size=batch_size, shuffle=True),
            EvalDataLoader(config, valid, additional_dataset=train, batch_size=eval_size),
            EvalDataLoader(config, test, additional_dataset=train, batch_size=eval_size))
