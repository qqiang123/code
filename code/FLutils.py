import copy
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from torchvision import datasets, transforms


_TOKEN_PATTERN = re.compile(
    r"[A-Za-z0-9]+|[^\w\s]",
    flags=re.UNICODE
)

PAD_TOKEN = '<PAD>'
UNK_TOKEN = '<UNK>'


def get_dataset(args):

    if args.dataset == 'cifar':

        train_transform = transforms.Compose([
            transforms.RandomCrop(
                size=32,
                padding=4
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616)
            )
        ])

        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.2470, 0.2435, 0.2616)
            )
        ])

        data_dir = os.path.abspath(args.data_dir)

        train_dataset = datasets.CIFAR10(
            data_dir,
            train=True,
            download=True,
            transform=train_transform
        )

        test_dataset = datasets.CIFAR10(
            data_dir,
            train=False,
            download=True,
            transform=test_transform
        )

        labels = np.asarray(
            train_dataset.targets
        )

    elif args.dataset == 'Emnist':

        mean = (0.1736,)
        std = (0.3317,)

        train_transform = transforms.Compose([
            transforms.RandomAffine(
                degrees=3,
                translate=(0.04, 0.04),
                scale=(0.98, 1.02),
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=0
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean,
                std
            )
        ])

        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean,
                std
            )
        ])

        data_dir = os.path.abspath(args.data_dir)

        train_dataset = datasets.EMNIST(
            root=data_dir,
            split='bymerge',
            train=True,
            download=True,
            transform=train_transform
        )

        test_dataset = datasets.EMNIST(
            root=data_dir,
            split='bymerge',
            train=False,
            download=True,
            transform=test_transform
        )

        labels = np.asarray(
            train_dataset.targets,
            dtype=np.int64
        )

    elif args.dataset == 'ag_news':

        return get_ag_news_dataset(args)


    return train_dataset, test_dataset, labels


def average_weights(weights, sample_counts=None):

    if sample_counts is None:
        coefficients = np.full(
            len(weights),
            1.0 / len(weights),
            dtype=np.float64
        )
    else:
        sample_counts = np.asarray(
            sample_counts,
            dtype=np.float64
        )

        coefficients = (
            sample_counts / np.sum(sample_counts)
        )

    averaged = copy.deepcopy(
        weights[0]
    )

    for key in averaged:

        if (
            torch.is_floating_point(weights[0][key])
            or torch.is_complex(weights[0][key])
        ):
            averaged[key] = torch.zeros_like(
                weights[0][key]
            )

            for coefficient, state in zip(
                coefficients,
                weights
            ):
                averaged[key].add_(
                    state[key],
                    alpha=float(coefficient)
                )
        else:
            averaged[key] = weights[0][key].clone()

    return averaged


class WordTokenizer:

    def __init__(self, token_to_id, max_length):
        self.token_to_id = dict(token_to_id)
        self.max_length = int(max_length)
        self.pad_id = int(
            self.token_to_id[PAD_TOKEN]
        )
        self.unk_id = int(
            self.token_to_id[UNK_TOKEN]
        )

    @staticmethod
    def tokenize(text):
        return _TOKEN_PATTERN.findall(
            str(text).lower()
        )

    def encode(self, text):

        output = torch.full(
            (self.max_length,),
            self.pad_id,
            dtype=torch.long
        )

        tokens = self.tokenize(text)

        if tokens:
            ids = [
                self.token_to_id.get(
                    token,
                    self.unk_id
                )
                for token in tokens[:self.max_length]
            ]

            output[:len(ids)] = torch.tensor(
                ids,
                dtype=torch.long
            )

        return output


class AGNewsTextDataset(Dataset):

    def __init__(
        self,
        texts,
        labels,
        tokenizer
    ):
        self.texts = list(texts)
        self.labels = np.asarray(
            labels,
            dtype=np.int64
        )
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        return (
            self.tokenizer.encode(
                self.texts[index]
            ),
            torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        )


def _build_or_load_vocab(
    train_texts,
    args
):

    data_dir = Path(
        args.data_dir
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    vocab_path = data_dir / (
        'vocab_max{}_min{}.json'.format(
            args.max_vocab_size,
            args.min_token_freq
        )
    )

    if vocab_path.exists():

        token_to_id = json.loads(
            vocab_path.read_text(
                encoding='utf-8'
            )
        )

    else:

        counter = Counter()

        for text in train_texts:
            counter.update(
                WordTokenizer.tokenize(text)
            )

        candidates = [
            (token, count)
            for token, count in counter.items()
            if count >= args.min_token_freq
        ]

        candidates.sort(
            key=lambda item: (
                -item[1],
                item[0]
            )
        )

        token_to_id = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1
        }

        capacity = (
            args.max_vocab_size - 2
        )

        for token, _ in candidates[:capacity]:
            token_to_id[token] = len(
                token_to_id
            )

        vocab_path.write_text(
            json.dumps(
                token_to_id,
                ensure_ascii=False
            ),
            encoding='utf-8'
        )

    return token_to_id


def get_ag_news_dataset(args):

    dataset = load_dataset(
        'fancyzhx/ag_news',
        cache_dir=os.path.abspath(
            args.data_dir
        )
    )

    train_texts = dataset[
        'train'
    ]['text']

    train_labels = np.asarray(
        dataset['train']['label'],
        dtype=np.int64
    )

    test_texts = dataset[
        'test'
    ]['text']

    test_labels = np.asarray(
        dataset['test']['label'],
        dtype=np.int64
    )

    token_to_id = _build_or_load_vocab(
        train_texts,
        args
    )

    tokenizer = WordTokenizer(
        token_to_id,
        args.max_seq_length
    )

    train_dataset = AGNewsTextDataset(
        train_texts,
        train_labels,
        tokenizer
    )

    test_dataset = AGNewsTextDataset(
        test_texts,
        test_labels,
        tokenizer
    )

    return (
        train_dataset,
        test_dataset,
        train_labels
    )


def state(args):
    raise NotImplementedError(
        """
        The complete implementation will be publicly available 
        upon acceptance of the paper
        """
        )


def FL_round(rho, b, f, a):
    """
FLOPA online optimization interface.

It jointly determines client selection, pruning rates,
bandwidth allocation fractions, and CPU frequencies,
and updates the client energy virtual queues.

The complete implementation will be publicly available upon acceptance of the paper.
"""
raise NotImplementedError(
    """
    The complete implementation will be publicly available 
    upon acceptance of the paper
    """
)