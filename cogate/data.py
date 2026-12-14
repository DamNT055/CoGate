"""Datasets of a client and helpers that draw batches from them."""
import torch
import torch.utils.data as data


def one_hot(labels, classes):
    return torch.zeros(len(labels), classes).scatter_(1, labels.view(-1, 1).long(), 1)


class DatasetLabeled(data.Dataset):
    """Labeled images in [0, 1]; returns (image, label, index)."""

    def __init__(self, samples, labels, transform=None, to_onehot=True, classes=10):
        super().__init__()
        self.classes = classes
        self.samples = (samples / 255.0).float()
        self.labels = one_hot(labels, classes) if to_onehot else labels
        self.transform = transform

    def __getitem__(self, index):
        samples = self.samples[index]
        if self.transform is not None:
            samples = self.transform(samples)
        return samples, self.labels[index], index

    def __len__(self):
        return len(self.samples)


class DatasetUnlabeled(data.Dataset):
    """Unlabeled images; returns two independently augmented views. The hidden labels are kept
    only to measure pseudo-label accuracy and are never used for training."""

    def __init__(self, samples, labels, transform, classes=10):
        super().__init__()
        self.classes = classes
        self.samples = (samples / 255.0).float()
        self.labels = one_hot(torch.as_tensor(labels), classes)
        self.transform = transform

    def __getitem__(self, index):
        samples = self.samples[index]
        views = [self.transform(samples), self.transform(samples)]
        return views, self.labels[index], index

    def __len__(self):
        return len(self.samples)


class DatasetPL(data.Dataset):
    """Admitted pseudo-labeled images of one round, with their admission weights and replay flags
    (CoGate) or without them (SemiDFL)."""

    def __init__(self, samples, labels, ori_indexes, transform, classes=10, sample_weights=None, replay_flags=None):
        super().__init__()
        self.classes = classes
        self.samples = samples
        self.labels = labels
        self.ori_indexes = ori_indexes
        self.transform = transform
        self.sample_weights = sample_weights
        self.replay_flags = replay_flags

    def __getitem__(self, index):
        samples = self.transform(self.samples[index])
        item = (samples, self.labels[index], self.ori_indexes[index])
        if self.sample_weights is None:
            return item
        return item + (self.sample_weights[index], self.replay_flags[index])

    def __len__(self):
        return len(self.samples)


def iter_loader(loader_iter, loader, iter_id):
    """Next batch of a loader that restarts every len(loader) steps."""
    if len(loader) == 0:
        raise ValueError('Data loader is empty; check the partition files of this client.')
    if iter_id % len(loader) == 0:
        loader_iter = iter(loader)
    samples, labels, index = next(loader_iter)
    return loader_iter, samples, labels, index


def next_pseudo_batch(loader_iter, loader):
    """Next batch of the pseudo-label loader, restarting it when it runs out.

    Returns (iterator, images, targets, weights or None, replay flags or None).
    """
    try:
        batch = next(loader_iter)
    except StopIteration:
        loader_iter = iter(loader)
        batch = next(loader_iter)
    if len(batch) == 3:
        samples, labels, _ = batch
        return loader_iter, samples, labels, None, None
    samples, labels, _, sample_weights, replay_flags = batch
    return loader_iter, samples, labels, sample_weights, replay_flags
