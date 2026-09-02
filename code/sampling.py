from collections import defaultdict
import json
import pickle
from pathlib import Path

import numpy as np


def _rng(seed):
    return np.random.RandomState(int(seed))


def cifar_iid(dataset, num_users, client_data, seed):
    rng = _rng(seed)
    all_idxs = np.arange(len(dataset))
    rng.shuffle(all_idxs)

    requested = int(np.sum(client_data[:num_users]))

    dict_users = {}
    offset = 0

    for client_id in range(num_users):
        count = int(client_data[client_id])
        selected = all_idxs[offset:offset + count]
        dict_users[client_id] = set(selected.tolist())
        offset += count

    return dict_users


def cifar_noniid(dataset, num_users, client_data, no_iid_rate, seed):
    rng = _rng(seed)
    no_iid_rate = float(no_iid_rate)

    label_to_indices = defaultdict(list)

    if hasattr(dataset, 'targets'):
        labels = dataset.targets
        for idx, label in enumerate(labels):
            label_to_indices[int(label)].append(idx)
    else:
        for idx, (_, label) in enumerate(dataset):
            label = label.item() if hasattr(label, 'item') else label
            label_to_indices[int(label)].append(idx)

    num_classes = len(label_to_indices)

    for class_id in range(num_classes):
        rng.shuffle(label_to_indices[class_id])

    class_ptr = [0] * num_classes
    dict_users = {}

    def take_from_class(class_id, count):
        indices = label_to_indices[class_id]
        start = class_ptr[class_id]
        selected = [
            indices[(start + j) % len(indices)]
            for j in range(count)
        ]
        class_ptr[class_id] += count
        return selected

    for client_id in range(num_users):
        total = int(client_data[client_id])
        dominant_count = int(total * no_iid_rate)
        other_count = total - dominant_count
        dominant_class = client_id % num_classes

        client_indices = take_from_class(
            dominant_class,
            dominant_count
        )

        other_classes = [
            c for c in range(num_classes)
            if c != dominant_class
        ]

        base = other_count // len(other_classes)
        remainder = other_count % len(other_classes)

        for position, class_id in enumerate(other_classes):
            count = base + (1 if position < remainder else 0)
            client_indices.extend(
                take_from_class(class_id, count)
            )

        dict_users[client_id] = set(client_indices)

    return dict_users


def _validate_ag_news(
    labels,
    num_users,
    samples_per_client
):
    labels = np.asarray(
        labels,
        dtype=np.int64
    )

    required = (
        int(num_users)
        * int(samples_per_client)
    )

    unique = np.unique(labels)

    return labels


def ag_news_iid(
    labels,
    num_users,
    samples_per_client,
    seed
):
    labels = _validate_ag_news(
        labels,
        num_users,
        samples_per_client
    )

    rng = np.random.default_rng(
        int(seed)
    )

    indices = rng.permutation(
        labels.size
    )

    result = {}
    offset = 0

    for client_id in range(
        int(num_users)
    ):
        end = (
            offset
            + int(samples_per_client)
        )

        result[client_id] = indices[
            offset:end
        ].astype(np.int64)

        offset = end

    return result


def ag_news_noniid(
    labels,
    num_users,
    samples_per_client,
    dominant_rate,
    seed
):
    labels = _validate_ag_news(
        labels,
        num_users,
        samples_per_client
    )

    dominant_rate = float(
        dominant_rate
    )

    rng = np.random.default_rng(
        int(seed)
    )

    class_pools = {}
    pointers = {}

    for class_id in range(4):
        pool = np.flatnonzero(
            labels == class_id
        )

        class_pools[class_id] = (
            rng.permutation(pool)
        )

        pointers[class_id] = 0

    def take(class_id, count):
        start = pointers[class_id]
        end = start + int(count)
        pool = class_pools[class_id]

        pointers[class_id] = end

        return pool[start:end]

    result = {}
    total = int(samples_per_client)

    dominant_count = int(
        round(total * dominant_rate)
    )

    dominant_count = min(
        max(dominant_count, 1),
        total
    )

    remainder_count = (
        total - dominant_count
    )

    for client_id in range(
        int(num_users)
    ):
        dominant_class = (
            client_id % 4
        )

        chunks = [
            take(
                dominant_class,
                dominant_count
            )
        ]

        other_classes = [
            c for c in range(4)
            if c != dominant_class
        ]

        base = remainder_count // 3
        extra = remainder_count % 3

        for position, class_id in enumerate(
            other_classes
        ):
            count = (
                base
                + (
                    1
                    if position < extra
                    else 0
                )
            )

            if count:
                chunks.append(
                    take(
                        class_id,
                        count
                    )
                )

        client_indices = np.concatenate(
            chunks
        ).astype(np.int64)

        rng.shuffle(
            client_indices
        )

        result[
            client_id
        ] = client_indices

    all_allocated = np.concatenate(
        list(result.values())
    )

    return result


def load_or_create_ag_news_partition(
    labels,
    args
):
    directory = Path(
        args.partition_dir
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    path = directory / (
        'agnews_users{}_samples{}_iid{}_rate{}_seed{}.json'.format(
            args.num_users,
            args.samples_per_client,
            args.iid,
            str(args.no_iid_rate).replace(
                '.',
                'p'
            ),
            args.seed,
        )
    )

    if path.exists():
        payload = json.loads(
            path.read_text(
                encoding='utf-8'
            )
        )

        groups = {
            int(client_id): np.asarray(
                indices,
                dtype=np.int64
            )
            for client_id, indices
            in payload['groups'].items()
        }

        expected = int(
            args.samples_per_client
        )

        return groups, path

    if int(args.iid) == 1:
        groups = ag_news_iid(
            labels,
            args.num_users,
            args.samples_per_client,
            args.seed
        )
    else:
        groups = ag_news_noniid(
            labels,
            args.num_users,
            args.samples_per_client,
            args.no_iid_rate,
            args.seed
        )

    payload = {
        'dataset': 'ag_news',
        'seed': int(args.seed),
        'iid': int(args.iid),
        'no_iid_rate': float(
            args.no_iid_rate
        ),
        'num_users': int(
            args.num_users
        ),
        'samples_per_client': int(
            args.samples_per_client
        ),
        'groups': {
            str(client_id): [
                int(index)
                for index in indices
            ]
            for client_id, indices
            in groups.items()
        },
    }

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False
        ),
        encoding='utf-8'
    )

    return groups, path


def _validate_emnist_request(
    num_samples,
    num_users,
    samples_per_client
):
    num_users = int(num_users)
    samples_per_client = int(
        samples_per_client
    )

    required = (
        num_users
        * samples_per_client
    )


def emnist_iid(
    labels,
    num_users,
    samples_per_client,
    seed
):
    labels = np.asarray(
        labels
    )

    _validate_emnist_request(
        len(labels),
        num_users,
        samples_per_client
    )

    rng = np.random.default_rng(
        int(seed)
    )

    shuffled = rng.permutation(
        len(labels)
    )

    result = {}
    offset = 0

    for client_id in range(
        int(num_users)
    ):
        end = (
            offset
            + int(samples_per_client)
        )

        result[client_id] = shuffled[
            offset:end
        ].astype(np.int64)

        offset = end

    return result


def emnist_noniid(
    labels,
    num_users,
    samples_per_client,
    missing_classes,
    seed
):
    labels = np.asarray(
        labels,
        dtype=np.int64
    )

    _validate_emnist_request(
        len(labels),
        num_users,
        samples_per_client
    )

    rng = np.random.default_rng(
        int(seed)
    )

    classes = np.unique(
        labels
    )

    available_count = (
        len(classes)
        - int(missing_classes)
    )

    pools = {}
    pointers = {}

    for cls in classes:
        indices = np.flatnonzero(
            labels == cls
        ).astype(np.int64)

        rng.shuffle(indices)

        pools[int(cls)] = indices
        pointers[int(cls)] = 0

    result = {}

    for client_id in range(
        int(num_users)
    ):
        selected = rng.choice(
            classes,
            size=available_count,
            replace=False
        )

        base = (
            int(samples_per_client)
            // available_count
        )

        remainder = (
            int(samples_per_client)
            % available_count
        )

        counts = np.full(
            available_count,
            base,
            dtype=np.int64
        )

        if remainder:
            counts[:remainder] += 1
            rng.shuffle(counts)

        client_indices = []

        for cls, count in zip(
            selected,
            counts
        ):
            cls = int(cls)
            start = pointers[cls]
            end = start + int(count)

            client_indices.extend(
                pools[cls][start:end].tolist()
            )

            pointers[cls] = end

        client_indices = np.asarray(
            client_indices,
            dtype=np.int64
        )

        rng.shuffle(
            client_indices
        )

        result[
            client_id
        ] = client_indices

    all_assigned = np.concatenate([
        result[i]
        for i in range(
            int(num_users)
        )
    ])

    return result


def emnist_partition_metadata(args):
    return {
        'seed': int(args.seed),
        'num_users': int(
            args.num_users
        ),
        'samples_per_client': int(
            args.samples_per_client
        ),
        'iid': int(args.iid),
        'emnist_split': str(
            args.emnist_split
        ),
        'num_classes': int(
            args.num_classes
        ),
        'non_iid_missing_classes': int(
            args.non_iid_missing_classes
        ),
    }


def load_or_create_emnist_partition(
    labels,
    args
):
    partition_dir = Path(
        args.partition_dir
    )

    partition_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    mode = (
        'iid'
        if int(args.iid) == 1
        else 'noniid_missing{}'.format(
            int(
                args.non_iid_missing_classes
            )
        )
    )

    path = partition_dir / (
        'emnist_{}_{}_clients{}_samples{}_seed{}.pkl'.format(
            args.emnist_split,
            mode,
            args.num_users,
            args.samples_per_client,
            args.seed
        )
    )

    expected_metadata = (
        emnist_partition_metadata(args)
    )

    if path.exists():
        with path.open(
            'rb'
        ) as handle:
            payload = pickle.load(
                handle
            )

        groups = {
            int(k): np.asarray(
                v,
                dtype=np.int64
            )
            for k, v
            in payload[
                'groups'
            ].items()
        }

        return groups, path

    if int(args.iid) == 1:
        groups = emnist_iid(
            labels,
            args.num_users,
            args.samples_per_client,
            args.seed
        )
    else:
        groups = emnist_noniid(
            labels,
            args.num_users,
            args.samples_per_client,
            args.non_iid_missing_classes,
            args.seed
        )

    payload = {
        'metadata': expected_metadata,
        'groups': {
            int(k): np.asarray(
                v,
                dtype=np.int64
            )
            for k, v in groups.items()
        },
    }

    with path.open(
        'wb'
    ) as handle:
        pickle.dump(
            payload,
            handle,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    metadata_path = path.with_suffix(
        '.json'
    )

    metadata_path.write_text(
        json.dumps(
            expected_metadata,
            indent=2,
            ensure_ascii=False
        ),
        encoding='utf-8'
    )

    return groups, path