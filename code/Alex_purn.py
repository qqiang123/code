import copy
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class AlexNet(nn.Module):
    def __init__(self, num_classes=47):
        super().__init__()
        self.num_classes = int(num_classes)
        self.input_channels = 1
        self.input_size = 28
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((3, 3))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 3 * 3, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class StructuredPruner:
    def compute_filter_importance(weight):
        return torch.sum(torch.abs(weight), dim=(1, 2, 3))

    @staticmethod
    def compute_neuron_importance(weight):
        return torch.sum(torch.abs(weight), dim=1)

    @staticmethod
    def get_pruning_indices(
        importance,
        pruning_rate
    ) -> Tuple[np.ndarray, np.ndarray]:
        rate = float(np.clip(pruning_rate, 0.0, 1.0))
        num_total = int(importance.numel())


        num_to_prune = min(
            int(num_total * rate),
            num_total - 1
        )

        sorted_indices = torch.argsort(
            importance.detach(),
            descending=False
        ).cpu().numpy().astype(np.int64)

        return (
            sorted_indices[:num_to_prune],
            sorted_indices[num_to_prune:]
        )


class FederatedPruningManager:
    CONV_NAMES = [
        'conv1',
        'conv2',
        'conv3',
        'conv4',
        'conv5'
    ]

    CONV_INDICES = [
        0,
        3,
        6,
        8,
        10
    ]

    FC_NAMES = [
        'fc1',
        'fc2',
        'fc3'
    ]

    FC_INDICES = [
        1,
        4,
        6
    ]

    SPATIAL_SIZE = 3 * 3

    def __init__(
        self,
        global_model,
        num_clients,
        pruning_rate_max=0.5
    ):
        self.global_model = global_model
        self.num_clients = int(num_clients)
        self.pruning_rate_max = float(pruning_rate_max)
        self.pruning_records = {}
        self.pruner = StructuredPruner()

    @staticmethod
    def _index(array, device):
        return torch.as_tensor(
            array,
            dtype=torch.long,
            device=device
        )

    def create_pruned_alexnet(
        self,
        client_id,
        pruning_rate,
        device='cuda'
    ):
        client_id = int(client_id)

        rate = float(
            np.clip(
                pruning_rate,
                0.0,
                self.pruning_rate_max
            )
        )

        sub_model = copy.deepcopy(
            self.global_model
        )

        record = {
            'conv_layers': {},
            'fc_layers': {},
            'pruning_rate': rate
        }

        prev_keep = None

        for name, layer_index in zip(
            self.CONV_NAMES,
            self.CONV_INDICES
        ):
            original = self.global_model.features[
                layer_index
            ]

            weight = original.weight.detach()

            _, keep = self.pruner.get_pruning_indices(
                self.pruner.compute_filter_importance(
                    weight
                ),
                rate
            )

            record['conv_layers'][name] = {
                'layer_idx': layer_index,
                'keep_indices': keep.tolist(),
                'original_out_channels': int(
                    weight.shape[0]
                ),
                'pruned_out_channels': int(
                    len(keep)
                ),
            }

            layer_device = weight.device

            keep_t = self._index(
                keep,
                layer_device
            )

            in_channels = (
                original.in_channels
                if prev_keep is None
                else len(prev_keep)
            )

            new_layer = nn.Conv2d(
                in_channels=in_channels,
                out_channels=len(keep),
                kernel_size=original.kernel_size,
                stride=original.stride,
                padding=original.padding,
                dilation=original.dilation,
                groups=original.groups,
                bias=original.bias is not None,
                padding_mode=original.padding_mode,
            ).to(layer_device)

            with torch.no_grad():
                if prev_keep is None:
                    selected_weight = weight[
                        keep_t
                    ]
                else:
                    prev_t = self._index(
                        prev_keep,
                        layer_device
                    )

                    selected_weight = weight[
                        keep_t
                    ][:, prev_t]

                new_layer.weight.copy_(
                    selected_weight
                )

                if original.bias is not None:
                    new_layer.bias.copy_(
                        original.bias.detach()[
                            keep_t
                        ]
                    )

            sub_model.features[
                layer_index
            ] = new_layer

            prev_keep = keep

        final_conv_keep = np.asarray(
            prev_keep,
            dtype=np.int64
        )

        actual_fc_input_size = int(
            len(final_conv_keep)
            * self.SPATIAL_SIZE
        )

        record[
            'actual_fc_input_size'
        ] = actual_fc_input_size

        record[
            'final_conv_keep_indices'
        ] = final_conv_keep.tolist()

        prev_fc_keep = None

        for position, (
            name,
            layer_index
        ) in enumerate(
            zip(
                self.FC_NAMES,
                self.FC_INDICES
            )
        ):
            original = self.global_model.classifier[
                layer_index
            ]

            weight = original.weight.detach()

            layer_device = weight.device

            is_output = (
                position
                == len(self.FC_NAMES) - 1
            )

            if is_output:
                prev_t = self._index(
                    prev_fc_keep,
                    layer_device
                )

                new_layer = nn.Linear(
                    len(prev_fc_keep),
                    original.out_features,
                    bias=original.bias is not None
                ).to(layer_device)

                with torch.no_grad():
                    new_layer.weight.copy_(
                        weight[:, prev_t]
                    )

                    if original.bias is not None:
                        new_layer.bias.copy_(
                            original.bias.detach()
                        )

                sub_model.classifier[
                    layer_index
                ] = new_layer

                record['fc_layers'][name] = {
                    'layer_idx': layer_index,
                    'keep_indices': list(
                        range(
                            original.out_features
                        )
                    ),
                    'is_output_layer': True,
                }

                continue

            _, keep = self.pruner.get_pruning_indices(
                self.pruner.compute_neuron_importance(
                    weight
                ),
                rate
            )

            keep_t = self._index(
                keep,
                layer_device
            )

            record['fc_layers'][name] = {
                'layer_idx': layer_index,
                'keep_indices': keep.tolist(),
                'original_out_features': int(
                    weight.shape[0]
                ),
                'pruned_out_features': int(
                    len(keep)
                ),
                'is_output_layer': False,
            }

            if position == 0:
                final_conv_t = self._index(
                    final_conv_keep,
                    layer_device
                )

                input_keep = (
                    final_conv_t.unsqueeze(1)
                    * self.SPATIAL_SIZE
                    + torch.arange(
                        self.SPATIAL_SIZE,
                        device=layer_device
                    )
                ).flatten()

                new_layer = nn.Linear(
                    actual_fc_input_size,
                    len(keep),
                    bias=original.bias is not None
                ).to(layer_device)

                with torch.no_grad():
                    new_layer.weight.copy_(
                        weight[
                            keep_t
                        ][:, input_keep]
                    )

                    if original.bias is not None:
                        new_layer.bias.copy_(
                            original.bias.detach()[
                                keep_t
                            ]
                        )

            else:
                prev_t = self._index(
                    prev_fc_keep,
                    layer_device
                )

                new_layer = nn.Linear(
                    len(prev_fc_keep),
                    len(keep),
                    bias=original.bias is not None
                ).to(layer_device)

                with torch.no_grad():
                    new_layer.weight.copy_(
                        weight[
                            keep_t
                        ][:, prev_t]
                    )

                    if original.bias is not None:
                        new_layer.bias.copy_(
                            original.bias.detach()[
                                keep_t
                            ]
                        )

            sub_model.classifier[
                layer_index
            ] = new_layer

            prev_fc_keep = keep

        self.pruning_records[
            client_id
        ] = record

        return sub_model.to(device)

    def restore_alexnet_model(
        self,
        client_id,
        trained_sub_model
    ):
        client_id = int(client_id)

        record = self.pruning_records[
            client_id
        ]

        restored = copy.deepcopy(
            self.global_model
        )

        device = next(
            restored.parameters()
        ).device

        conv_keep = {
            name: self._index(
                record[
                    'conv_layers'
                ][name][
                    'keep_indices'
                ],
                device
            )
            for name in self.CONV_NAMES
        }

        with torch.no_grad():
            for position, (
                name,
                layer_index
            ) in enumerate(
                zip(
                    self.CONV_NAMES,
                    self.CONV_INDICES
                )
            ):
                trained_layer = (
                    trained_sub_model.features[
                        layer_index
                    ]
                )

                target_layer = (
                    restored.features[
                        layer_index
                    ]
                )

                keep_out = conv_keep[
                    name
                ]

                trained_weight = (
                    trained_layer.weight
                    .detach()
                    .to(device)
                )

                if position == 0:
                    target_layer.weight[
                        keep_out
                    ] = trained_weight

                else:
                    keep_in = conv_keep[
                        self.CONV_NAMES[
                            position - 1
                        ]
                    ]

                    out_grid, in_grid = (
                        torch.meshgrid(
                            keep_out,
                            keep_in,
                            indexing='ij'
                        )
                    )

                    target_layer.weight[
                        out_grid,
                        in_grid
                    ] = trained_weight

                if trained_layer.bias is not None:
                    target_layer.bias[
                        keep_out
                    ] = (
                        trained_layer.bias
                        .detach()
                        .to(device)
                    )

            for position, (
                name,
                layer_index
            ) in enumerate(
                zip(
                    self.FC_NAMES,
                    self.FC_INDICES
                )
            ):
                layer_record = record[
                    'fc_layers'
                ][name]

                trained_layer = (
                    trained_sub_model.classifier[
                        layer_index
                    ]
                )

                target_layer = (
                    restored.classifier[
                        layer_index
                    ]
                )

                trained_weight = (
                    trained_layer.weight
                    .detach()
                    .to(device)
                )

                if layer_record[
                    'is_output_layer'
                ]:
                    previous_name = (
                        self.FC_NAMES[
                            position - 1
                        ]
                    )

                    keep_in = self._index(
                        record[
                            'fc_layers'
                        ][previous_name][
                            'keep_indices'
                        ],
                        device
                    )

                    target_layer.weight[
                        :,
                        keep_in
                    ] = trained_weight

                    if trained_layer.bias is not None:
                        target_layer.bias.copy_(
                            trained_layer.bias
                            .detach()
                            .to(device)
                        )

                    continue

                keep_out = self._index(
                    layer_record[
                        'keep_indices'
                    ],
                    device
                )

                if position == 0:
                    keep_conv = conv_keep[
                        'conv5'
                    ]

                    keep_in = (
                        keep_conv.unsqueeze(1)
                        * self.SPATIAL_SIZE
                        + torch.arange(
                            self.SPATIAL_SIZE,
                            device=device
                        )
                    ).flatten()

                else:
                    previous_name = (
                        self.FC_NAMES[
                            position - 1
                        ]
                    )

                    keep_in = self._index(
                        record[
                            'fc_layers'
                        ][previous_name][
                            'keep_indices'
                        ],
                        device
                    )

                out_grid, in_grid = (
                    torch.meshgrid(
                        keep_out,
                        keep_in,
                        indexing='ij'
                    )
                )

                target_layer.weight[
                    out_grid,
                    in_grid
                ] = trained_weight

                if trained_layer.bias is not None:
                    target_layer.bias[
                        keep_out
                    ] = (
                        trained_layer.bias
                        .detach()
                        .to(device)
                    )

        return {
            key: value.detach().cpu().clone()
            for key, value in restored.state_dict().items()
        }

    @staticmethod
    def get_model_size(model):
        return int(
            sum(
                parameter.numel()
                for parameter in model.parameters()
            )
        )