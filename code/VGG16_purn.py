import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import copy
from copy import deepcopy
from typing import Dict, List, Tuple
import torch.nn.functional as F


class VGG16(nn.Module):

    def __init__(self, num_classes=10):
        super(VGG16, self).__init__()
        self.num_classes = num_classes
        self.input_channels = 3
        self.input_size = 32


        self.features = nn.Sequential(

            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),


            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),


            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),


            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),


            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))


        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class StructuredPruner:
    @staticmethod
    def compute_filter_importance(weight: torch.Tensor) -> torch.Tensor:
        importance = torch.sum(torch.abs(weight), dim=(1, 2, 3))
        return importance

    @staticmethod
    def compute_neuron_importance(weight: torch.Tensor) -> torch.Tensor:
        importance = torch.sum(torch.abs(weight), dim=1)
        return importance

    @staticmethod
    def get_pruning_indices(importance: torch.Tensor, pruning_rate: float) -> Tuple[np.ndarray, np.ndarray]:
        num_total = len(importance)
        num_to_prune = int(num_total * pruning_rate)

        if num_to_prune == 0:
            return np.array([]), np.arange(num_total)

        sorted_indices = torch.argsort(importance).cpu().numpy()
        prune_indices = sorted_indices[:num_to_prune]
        keep_indices = sorted_indices[num_to_prune:]

        return prune_indices, keep_indices


class FederatedVGGPruningManager:

    def __init__(self, global_model, num_clients):
        self.global_model = global_model
        self.num_clients = num_clients
        self.pruning_records = {}
        self.pruner = StructuredPruner()


        self.conv_layer_indices = {
            'conv1_1': 0, 'conv1_2': 3,
            'conv2_1': 7, 'conv2_2': 10,
            'conv3_1': 14, 'conv3_2': 17, 'conv3_3': 20,
            'conv4_1': 24, 'conv4_2': 27, 'conv4_3': 30,
            'conv5_1': 34, 'conv5_2': 37, 'conv5_3': 40,
        }


        self.fc_layer_indices = {
            'fc1': 1,
            'fc2': 4,
            'fc3': 6,
        }

    def create_pruned_vgg16(self, client_id, pruning_rate, device='cuda'):
        sub_model = copy.deepcopy(self.global_model)
        pruning_record = {
            'conv_layers': {},
            'fc_layers': {},
            'pruning_rate': pruning_rate
        }


        conv_layer_names = list(self.conv_layer_indices.keys())
        prev_keep_indices = None

        for layer_name in conv_layer_names:
            conv_idx = self.conv_layer_indices[layer_name]
            conv_layer = self.global_model.features[conv_idx]
            weight = conv_layer.weight.data


            importance = self.pruner.compute_filter_importance(weight)
            prune_indices, keep_indices = self.pruner.get_pruning_indices(
                importance, pruning_rate
            )

            pruning_record['conv_layers'][layer_name] = {
                'layer_idx': conv_idx,
                'keep_indices': keep_indices.tolist(),
            }


            out_channels_new = len(keep_indices)
            in_channels = conv_layer.in_channels if prev_keep_indices is None else len(prev_keep_indices)

            new_conv = nn.Conv2d(
                in_channels,
                out_channels_new,
                kernel_size=conv_layer.kernel_size,
                stride=conv_layer.stride,
                padding=conv_layer.padding,
                bias=(conv_layer.bias is not None)
            )


            keep_indices_t = torch.from_numpy(keep_indices).long()

            if prev_keep_indices is None:

                new_conv.weight.data = weight[keep_indices_t].clone()
            else:

                prev_keep_indices_t = torch.from_numpy(prev_keep_indices).long()
                new_conv.weight.data = weight[keep_indices_t][:, prev_keep_indices_t].clone()

            if conv_layer.bias is not None:
                new_conv.bias.data = conv_layer.bias.data[keep_indices_t].clone()

            sub_model.features[conv_idx] = new_conv


            bn_idx = conv_idx + 1
            if bn_idx < len(sub_model.features) and isinstance(sub_model.features[bn_idx], nn.BatchNorm2d):
                bn_layer = self.global_model.features[bn_idx]
                new_bn = nn.BatchNorm2d(out_channels_new)


                new_bn.weight.data = bn_layer.weight.data[keep_indices_t].clone()
                new_bn.bias.data = bn_layer.bias.data[keep_indices_t].clone()
                new_bn.running_mean = bn_layer.running_mean[keep_indices_t].clone()
                new_bn.running_var = bn_layer.running_var[keep_indices_t].clone()
                new_bn.num_batches_tracked = bn_layer.num_batches_tracked.clone()

                sub_model.features[bn_idx] = new_bn

            prev_keep_indices = keep_indices

        final_conv_keep_indices = prev_keep_indices


        with torch.no_grad():
            dummy_input = torch.zeros(1, 3, 32, 32, device=next(sub_model.parameters()).device)
            features_output = sub_model.features(dummy_input)
            if hasattr(sub_model, 'avgpool'):
                features_output = sub_model.avgpool(features_output)
            actual_fc_input_size = features_output.view(1, -1).shape[1]

        pruning_record['actual_fc_input_size'] = actual_fc_input_size
        pruning_record['final_conv_keep_indices'] = final_conv_keep_indices.tolist()


        fc_layer_names = ['fc1', 'fc2', 'fc3']
        prev_fc_keep_indices = None

        for i, layer_name in enumerate(fc_layer_names):
            fc_idx = self.fc_layer_indices[layer_name]
            fc_layer = self.global_model.classifier[fc_idx]
            weight = fc_layer.weight.data


            if i == len(fc_layer_names) - 1:
                if prev_fc_keep_indices is not None:
                    in_features = len(prev_fc_keep_indices)
                    prev_keep_t = torch.from_numpy(prev_fc_keep_indices).long()
                else:
                    in_features = actual_fc_input_size

                new_fc = nn.Linear(in_features, fc_layer.out_features,
                                   bias=(fc_layer.bias is not None))

                if prev_fc_keep_indices is not None:
                    new_fc.weight.data = weight[:, prev_keep_t].clone()
                else:
                    new_fc.weight.data = weight.clone()

                if fc_layer.bias is not None:
                    new_fc.bias.data = fc_layer.bias.data.clone()

                sub_model.classifier[fc_idx] = new_fc

                pruning_record['fc_layers'][layer_name] = {
                    'layer_idx': fc_idx,
                    'keep_indices': keep_indices.tolist(),
                    'is_output_layer': False,
                }
                continue


            importance = self.pruner.compute_neuron_importance(weight)
            prune_indices, keep_indices = self.pruner.get_pruning_indices(
                importance, pruning_rate
            )

            pruning_record['fc_layers'][layer_name] = {
                'layer_idx': fc_idx,
                'prune_indices': prune_indices.tolist(),
                'keep_indices': keep_indices.tolist(),
                'original_out_features': weight.shape[0],
                'pruned_out_features': len(keep_indices),
                'is_output_layer': False
            }

            out_features_new = len(keep_indices)
            keep_indices_t = torch.from_numpy(keep_indices).long()

            if i == 0:

                in_features = actual_fc_input_size
                new_fc = nn.Linear(in_features, out_features_new,
                                   bias=(fc_layer.bias is not None))


                spatial_size = 1 * 1
                final_conv_keep_t = torch.from_numpy(final_conv_keep_indices).long()


                input_keep_indices = (final_conv_keep_t.unsqueeze(1) * spatial_size +
                                      torch.arange(spatial_size)).flatten()

                new_fc.weight.data = weight[keep_indices_t][:, input_keep_indices].clone()

                if fc_layer.bias is not None:
                    new_fc.bias.data = fc_layer.bias.data[keep_indices_t].clone()

            else:

                in_features = len(prev_fc_keep_indices)
                prev_keep_t = torch.from_numpy(prev_fc_keep_indices).long()

                new_fc = nn.Linear(in_features, out_features_new,
                                   bias=(fc_layer.bias is not None))

                new_fc.weight.data = weight[keep_indices_t][:, prev_keep_t].clone()

                if fc_layer.bias is not None:
                    new_fc.bias.data = fc_layer.bias.data[keep_indices_t].clone()

            sub_model.classifier[fc_idx] = new_fc
            prev_fc_keep_indices = keep_indices

        self.pruning_records[client_id] = pruning_record
        return sub_model.to(device)


    def restore_vgg16_model(self, client_id, trained_sub_model):

        restored_model = copy.deepcopy(self.global_model)
        pruning_record = self.pruning_records[client_id]

        device = next(restored_model.parameters()).device

        with torch.no_grad():


            conv_layer_names = list(self.conv_layer_indices.keys())

            for i, layer_name in enumerate(conv_layer_names):

                record = pruning_record['conv_layers'][layer_name]
                conv_idx = record['layer_idx']

                restored_conv = restored_model.features[conv_idx]
                trained_conv = trained_sub_model.features[conv_idx]


                keep_indices = torch.tensor(
                    record['keep_indices'],
                    dtype=torch.long,
                    device=device
                )


                if i > 0:

                    prev_layer_name = conv_layer_names[i - 1]

                    prev_keep_indices = torch.tensor(
                        pruning_record[
                            'conv_layers'
                        ][prev_layer_name]['keep_indices'],
                        dtype=torch.long,
                        device=device
                    )

                else:
                    prev_keep_indices = None


                trained_weight = trained_conv.weight.detach().to(device)


                if prev_keep_indices is None:


                    restored_conv.weight[
                        keep_indices
                    ] = trained_weight

                else:


                    restored_conv.weight[
                        keep_indices[:, None],
                        prev_keep_indices[None, :],
                        :,
                        :
                    ] = trained_weight


                if trained_conv.bias is not None:
                    restored_conv.bias[
                        keep_indices
                    ] = trained_conv.bias.detach().to(device)


                bn_idx = conv_idx + 1

                if (
                        bn_idx < len(restored_model.features)
                        and isinstance(
                    restored_model.features[bn_idx],
                    nn.BatchNorm2d
                )
                ):
                    trained_bn = trained_sub_model.features[bn_idx]
                    restored_bn = restored_model.features[bn_idx]

                    restored_bn.weight[
                        keep_indices
                    ] = trained_bn.weight.detach().to(device)

                    restored_bn.bias[
                        keep_indices
                    ] = trained_bn.bias.detach().to(device)

                    restored_bn.running_mean[
                        keep_indices
                    ] = trained_bn.running_mean.detach().to(device)

                    restored_bn.running_var[
                        keep_indices
                    ] = trained_bn.running_var.detach().to(device)


            fc_layer_names = ['fc1', 'fc2', 'fc3']

            for i, layer_name in enumerate(fc_layer_names):

                record = pruning_record['fc_layers'][layer_name]
                fc_idx = record['layer_idx']

                restored_fc = restored_model.classifier[fc_idx]
                trained_fc = trained_sub_model.classifier[fc_idx]

                trained_weight = trained_fc.weight.detach().to(device)

                trained_bias = (
                    trained_fc.bias.detach().to(device)
                    if trained_fc.bias is not None
                    else None
                )


                if record['is_output_layer']:

                    if i > 0:


                        prev_keep_indices_list = pruning_record[
                            'fc_layers'
                        ][fc_layer_names[i - 1]]['keep_indices']


                        for in_idx, global_in_idx in enumerate(
                                prev_keep_indices_list
                        ):
                            restored_fc.weight[
                                :,
                                global_in_idx
                            ] = trained_weight[
                                :,
                                in_idx
                            ]

                    else:

                        restored_fc.weight.copy_(
                            trained_weight
                        )

                    if trained_bias is not None:
                        restored_fc.bias.copy_(
                            trained_bias
                        )


                else:


                    keep_indices_list = record['keep_indices']


                    keep_indices = torch.tensor(
                        keep_indices_list,
                        dtype=torch.long,
                        device=device
                    )


                    if i == 0:

                        conv5_keep_indices_list = pruning_record[
                            'conv_layers'
                        ]['conv5_3']['keep_indices']


                        spatial_size = 1

                        input_keep_indices_list = []


                        for ch in conv5_keep_indices_list:
                            start = int(ch) * spatial_size

                            input_keep_indices_list.extend(
                                range(
                                    start,
                                    start + spatial_size
                                )
                            )

                        input_keep_indices = torch.tensor(
                            input_keep_indices_list,
                            dtype=torch.long,
                            device=device
                        )


                        restored_fc.weight[
                            keep_indices[:, None],
                            input_keep_indices[None, :]
                        ] = trained_weight


                    else:

                        prev_keep_indices_list = pruning_record[
                            'fc_layers'
                        ][fc_layer_names[i - 1]]['keep_indices']


                        for out_idx, global_out_idx in enumerate(
                                keep_indices_list
                        ):

                            for in_idx, global_in_idx in enumerate(
                                    prev_keep_indices_list
                            ):
                                restored_fc.weight[
                                    global_out_idx,
                                    global_in_idx
                                ] = trained_weight[
                                    out_idx,
                                    in_idx
                                ]


                    if trained_bias is not None:
                        restored_fc.bias[
                            keep_indices
                        ] = trained_bias

        return restored_model.state_dict()

    def get_model_size(self, model):
        return sum(p.numel() for p in model.parameters())