import argparse
import copy
import csv
import os
import numpy as np
import torch
from tqdm import tqdm
from Alex_purn import AlexNet, FederatedPruningManager
from VGG16_purn import VGG16, FederatedVGGPruningManager
from DPCNN_purn import DPCNN, FederatedDPCNNPruningManager
from FLutils import FL_round, state,get_dataset, average_weights
from local import LocalUpdate, test_inference
from sampling import (
    cifar_iid,
    cifar_noniid,
    emnist_iid,
    emnist_noniid,
    ag_news_iid,
    ag_news_noniid
)

def main():
    args = args_parser()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = bool(args.deterministic)
    torch.backends.cudnn.benchmark = not bool(args.deterministic)

    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    if args.model == 'AlexNet':
        if args.dataset == 'Emnist':
            global_model = AlexNet(
                num_classes=args.num_classes
            )
    elif args.model == 'VGG':
        if args.dataset == 'cifar':
            global_model = VGG16(
                num_classes=args.num_classes
            )
    elif args.model == 'DPCNN':
        if args.dataset == 'ag_news':
            global_model = DPCNN(
                num_classes=args.num_classes,
                embedding_dim=args.embedding_dim,
                vocab_size=args.vocab_size,
                num_filters=args.num_filters,
                kernel_size=args.kernel_size,
                num_blocks=args.num_blocks,
                dropout=args.dropout,
                padding_idx=args.padding_idx
            )
    train_dataset, test_dataset, labels_data = get_dataset(args)
    global_model.to(device)
    global_model.train()

    if args.model == 'AlexNet':
        pruning_manager = FederatedPruningManager(
            global_model,
            args.num_users
        )

    elif args.model == 'VGG':
        pruning_manager = FederatedVGGPruningManager(
            global_model,
            args.num_users
        )

    elif args.model == 'DPCNN':
        pruning_manager = FederatedDPCNNPruningManager(
            global_model,
            args.num_users
        )

    client_data = np.full(
        args.num_users,
        args.samples_per_client
    ).astype(int)

    if args.dataset == 'cifar':
        if args.iid:
            user_group = cifar_iid(
                train_dataset,
                args.num_users,
                client_data,
                args.seed
            )
        else:
            user_group = cifar_noniid(
                train_dataset,
                args.num_users,
                client_data,
                args.no_iid_rate,
                args.seed
            )

    elif args.dataset == 'Emnist':
        if args.iid:
            user_group = emnist_iid(
                labels_data,
                args.num_users,
                args.samples_per_client,
                args.seed
            )
        else:
            user_group = emnist_noniid(
                labels_data,
                args.num_users,
                args.samples_per_client,
                args.non_iid_missing_classes,
                args.seed
            )

    elif args.dataset == 'ag_news':
        if args.iid:
            user_group = ag_news_iid(
                labels_data,
                args.num_users,
                args.samples_per_client,
                args.seed
            )
        else:
            user_group = ag_news_noniid(
                labels_data,
                args.num_users,
                args.samples_per_client,
                args.no_iid_rate,
                args.seed
            )
    rho, b, f = state(args)
    a = np.zeros(
        args.num_users,
        dtype=np.float64
    )
    test_accuracy = []
    training_cost = []
    for epoch in tqdm(
        range(args.epochs),
        desc='Global FL rounds'
    ):
        z, rho, b, f, a, E, C, T = FL_round(
            rho,
            b,
            f,
            a
        )
        selected_users = np.where(
            np.asarray(z) == 1
        )[0]
        round_cost = np.sum(
            np.asarray(z) * np.asarray(C)
        )
        training_cost.append(round_cost)

        local_weights = []
        global_model.train()

        for client_id in selected_users:
            client_id = int(client_id)

            if args.model == 'AlexNet':
                pruned_model = pruning_manager.create_pruned_alexnet(
                    client_id=client_id,
                    pruning_rate=float(rho[client_id]),
                    device=device
                )

            elif args.model == 'VGG':
                pruned_model = pruning_manager.create_pruned_vgg16(
                    client_id=client_id,
                    pruning_rate=float(rho[client_id]),
                    device=device
                )

            elif args.model == 'DPCNN':
                pruned_model = pruning_manager.create_pruned_dpcnn(
                    client_id=client_id,
                    pruning_rate=float(rho[client_id]),
                    device=device
                )

            local_model = LocalUpdate(
                args=args,
                dataset=train_dataset,
                idxs=user_group[client_id]
            )

            weights, _ = local_model.update_weights(
                model=pruned_model,
                local_ep=args.local_ep,
                lr=args.lr
            )

            pruned_model.load_state_dict(weights)

            if args.model == 'AlexNet':
                restored_weights = pruning_manager.restore_alexnet_model(
                    client_id,
                    pruned_model
                )

            elif args.model == 'VGG':
                restored_weights = pruning_manager.restore_vgg16_model(
                    client_id,
                    pruned_model
                )

            elif args.model == 'DPCNN':
                restored_weights = pruning_manager.restore_dpcnn_model(
                    client_id,
                    pruned_model
                )

            local_weights.append(
                copy.deepcopy(restored_weights)
            )

        global_weights = average_weights(
            local_weights
        )

        global_model.load_state_dict(
            global_weights
        )

        test_acc, _ = test_inference(
            args,
            global_model,
            test_dataset
        )
        test_acc = float(test_acc)
        test_accuracy.append(test_acc)
        print(
            'Round {:03d}/{:03d}: Test Accuracy = {:.4f}, Training Cost = {:.4f}'.format(
                epoch + 1,
                args.epochs,
                test_acc,
                round_cost
            )
        )
    os.makedirs(
        args.result_dir,
        exist_ok=True
    )
    output_file = os.path.join(
        args.result_dir,
        '{}_{}_seed_{}_accuracy.csv'.format(
            args.dataset,
            args.model,
            args.seed
        )
    )
    with open(
        output_file,
        'w',
        newline=''
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            'round',
            'test_accuracy'
        ])
        for round_idx, accuracy in enumerate(
            test_accuracy,
            start=1
        ):
            writer.writerow([
                round_idx,
                accuracy
            ])
    total_cost = sum(training_cost)
    print(
        'Final Test Accuracy: {:.4f}, Total Training Cost = {:.4f}'.format(
            test_accuracy[-1],
            total_cost
        )
    )

def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--dataset',
        type=str,
        required=True,
        choices=['cifar', 'Emnist', 'ag_news']
    )

    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['VGG', 'AlexNet', 'DPCNN']
    )

    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--num_users', type=int, required=True)
    parser.add_argument('--select_c', type=int, required=True)
    parser.add_argument('--local_ep', type=int, required=True)
    parser.add_argument('--local_bs', type=int, required=True)

    parser.add_argument(
        '--samples_per_client',
        type=int,
        required=True
    )
    parser.add_argument('--iid', type=int, required=True)

    parser.add_argument(
        '--no_iid_rate',
        type=float,
        default=0
    )

    parser.add_argument('--seed', type=int, default=1)

    parser.add_argument(
        '--data_dir',
        type=str,
        required=True
    )
    parser.add_argument(
        '--result_dir',
        type=str,
        required=True
    )

    return parser.parse_args()

if __name__ == '__main__':
    main()