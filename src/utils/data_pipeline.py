"""Native backbone training batches and shared leave-one-out scoring views."""

from .dataloader import EvalDataLoader, TrainDataLoader
from .dataset import RecDataset
from .device import evaluation_batch_size


def make_loaders(config):
    dataset = RecDataset(config)
    if config['next_item_signature'] not in (None, dataset.signature):
        raise ValueError('Checkpoint leave-one-out data differs from the current dataset')
    config['next_item_signature'] = dataset.signature
    train, valid, test = dataset.split()
    topk = config['topk']
    if isinstance(topk, int):
        config['topk'] = topk = [topk]
    if max(topk) > len(dataset.catalog):
        raise ValueError(f'topk exceeds the {len(dataset.catalog)} items observed in the training catalog')
    batch_size = int(config['train_batch_size'] or 2048)
    eval_size = evaluation_batch_size(config, dataset.item_num)
    if config['eval_batch_size'] is None:
        eval_size = min(eval_size, max(1, 4_194_304 // dataset.item_num))
    if min(batch_size, eval_size) < 1:
        raise ValueError('Training and evaluation batch sizes must be positive')
    config['eval_batch_size'] = eval_size
    return (TrainDataLoader(config, train, batch_size=batch_size, shuffle=True),
            EvalDataLoader(config, valid, context=train, batch_size=eval_size),
            EvalDataLoader(config, test, context=dataset.test_context, batch_size=eval_size))


def context_train_loader(config, evaluation):
    """Recreate native graph/history inputs for scoring a checkpoint, without fitting it."""
    loader = TrainDataLoader(config, evaluation.context, batch_size=int(config['train_batch_size'] or 2048))
    loader.pretrain_setup()
    return loader
