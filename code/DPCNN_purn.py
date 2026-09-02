import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import numpy as np
from typing import Tuple, Dict, List


class DPCNN(nn.Module):

    def __init__(
            self,
            num_classes=4,
            embedding_dim=300,
            vocab_size=30000,
            num_filters=250,
            kernel_size=3,
            num_blocks=7,
            dropout=0.5,
            padding_idx=0,
            use_pretrained=False,
            pretrained_embeddings=None,
    ):
        super(DPCNN, self).__init__()

        self.num_classes = int(num_classes)
        self.embedding_dim = int(embedding_dim)
        self.vocab_size = int(vocab_size)
        self.num_filters = int(num_filters)
        self.kernel_size = int(kernel_size)
        self.num_blocks = int(num_blocks)
        self.dropout_rate = float(dropout)
        self.padding_idx = int(padding_idx)


        self.embedding = nn.Embedding(
            self.vocab_size,
            self.embedding_dim,
            padding_idx=self.padding_idx,
        )
        if use_pretrained and pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = True


        self.region_embedding = nn.Sequential(
            nn.Conv1d(embedding_dim, num_filters, kernel_size=kernel_size, padding=1),
            nn.BatchNorm1d(num_filters),
            nn.ReLU(inplace=True)
        )


        self.conv_blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.conv_blocks.append(
                ConvBlock(num_filters, num_filters, kernel_size)
            )


        self.poolings = nn.ModuleList([
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
            for _ in range(num_blocks)
        ])


        self.fc = nn.Linear(num_filters, num_classes)


        self.dropout = nn.Dropout(self.dropout_rate)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):

        x = self.embedding(x)
        x = x.transpose(1, 2)


        x = self.region_embedding(x)


        for conv_block, pooling in zip(self.conv_blocks, self.poolings):
            x = conv_block(x)
            x = pooling(x)


        x = F.adaptive_max_pool1d(x, 1)
        x = x.squeeze(2)


        x = self.dropout(x)
        x = self.fc(x)

        return x


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(ConvBlock, self).__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=1)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)

        out = self.conv2(out)
        out = self.bn2(out)


        out = out + residual
        out = self.relu2(out)

        return out


class StructuredPruner:
    @staticmethod
    def compute_filter_importance(weight: torch.Tensor) -> torch.Tensor:
        importance = torch.sum(torch.abs(weight), dim=(1, 2))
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


class FederatedDPCNNPruningManager:

    def __init__(self, global_model, num_clients, pruning_rate_max=0.5):
        self.global_model = global_model
        self.num_clients = int(num_clients)
        self.pruning_rate_max = float(pruning_rate_max)
        self.pruning_records = {}
        self.embedding_dim = int(global_model.embedding_dim)
        self.vocab_size = int(global_model.vocab_size)
        self.num_classes = int(global_model.num_classes)
        self.num_filters = int(global_model.num_filters)
        self.num_blocks = int(global_model.num_blocks)
        self.kernel_size = int(global_model.kernel_size)
        self.dropout_rate = float(global_model.dropout_rate)
        self.padding_idx = int(global_model.padding_idx)

    @staticmethod
    def _normalized_output_importance(weight):
        importance = weight.detach().abs().sum(dim=(1, 2))
        return importance / importance.mean().clamp_min(1e-12)

    def _shared_keep_indices(self, pruning_rate):
        effective_rate = float(
            np.clip(pruning_rate, 0.0, self.pruning_rate_max)
        )

        scores = self._normalized_output_importance(
            self.global_model.region_embedding[0].weight
        )
        layer_count = 1

        for block in self.global_model.conv_blocks:
            scores = scores + self._normalized_output_importance(
                block.conv1.weight
            )
            scores = scores + self._normalized_output_importance(
                block.conv2.weight
            )
            layer_count += 2

        scores = scores / float(layer_count)
        total_channels = int(scores.numel())
        prune_count = min(
            int(total_channels * effective_rate),
            total_channels - 1,
        )

        order = torch.argsort(scores, descending=False)
        prune = order[:prune_count]
        keep = order[prune_count:].sort().values

        return (
            prune.detach().cpu().numpy().astype(np.int64),
            keep.detach().cpu().numpy().astype(np.int64),
            effective_rate,
        )

    @staticmethod
    def _copy_bn_selected(target_bn, source_bn, keep):
        target_bn.weight.copy_(source_bn.weight.index_select(0, keep))
        target_bn.bias.copy_(source_bn.bias.index_select(0, keep))
        target_bn.running_mean.copy_(
            source_bn.running_mean.index_select(0, keep)
        )
        target_bn.running_var.copy_(
            source_bn.running_var.index_select(0, keep)
        )
        target_bn.num_batches_tracked.copy_(
            source_bn.num_batches_tracked
        )

    @staticmethod
    def _restore_bn_selected(target_bn, source_bn, keep):
        device = target_bn.weight.device
        target_bn.weight.index_copy_(
            0, keep, source_bn.weight.detach().to(device)
        )
        target_bn.bias.index_copy_(
            0, keep, source_bn.bias.detach().to(device)
        )
        target_bn.running_mean.index_copy_(
            0, keep, source_bn.running_mean.detach().to(device)
        )
        target_bn.running_var.index_copy_(
            0, keep, source_bn.running_var.detach().to(device)
        )
        target_bn.num_batches_tracked.copy_(
            source_bn.num_batches_tracked.detach().to(
                target_bn.num_batches_tracked.device
            )
        )

    def create_pruned_dpcnn(
            self, client_id, pruning_rate, device='cuda'):
        client_id = int(client_id)
        prune_indices, keep_indices, effective_rate = (
            self._shared_keep_indices(pruning_rate)
        )

        global_device = next(self.global_model.parameters()).device
        keep = torch.as_tensor(
            keep_indices,
            dtype=torch.long,
            device=global_device,
        )
        kept_channels = int(keep.numel())

        cpu_rng_state = torch.get_rng_state()
        sub_model = DPCNN(
            num_classes=self.num_classes,
            embedding_dim=self.embedding_dim,
            vocab_size=self.vocab_size,
            num_filters=kept_channels,
            kernel_size=self.kernel_size,
            num_blocks=self.num_blocks,
            dropout=self.dropout_rate,
            padding_idx=self.padding_idx,
        ).to(global_device)
        torch.set_rng_state(cpu_rng_state)

        with torch.no_grad():

            sub_model.embedding.weight.copy_(
                self.global_model.embedding.weight
            )


            global_region_conv = self.global_model.region_embedding[0]
            sub_region_conv = sub_model.region_embedding[0]
            sub_region_conv.weight.copy_(
                global_region_conv.weight.index_select(0, keep)
            )
            if global_region_conv.bias is not None:
                sub_region_conv.bias.copy_(
                    global_region_conv.bias.index_select(0, keep)
                )
            self._copy_bn_selected(
                sub_model.region_embedding[1],
                self.global_model.region_embedding[1],
                keep,
            )


            for sub_block, global_block in zip(
                    sub_model.conv_blocks,
                    self.global_model.conv_blocks):
                sub_block.conv1.weight.copy_(
                    global_block.conv1.weight
                    .index_select(0, keep)
                    .index_select(1, keep)
                )
                sub_block.conv2.weight.copy_(
                    global_block.conv2.weight
                    .index_select(0, keep)
                    .index_select(1, keep)
                )

                if global_block.conv1.bias is not None:
                    sub_block.conv1.bias.copy_(
                        global_block.conv1.bias.index_select(0, keep)
                    )
                if global_block.conv2.bias is not None:
                    sub_block.conv2.bias.copy_(
                        global_block.conv2.bias.index_select(0, keep)
                    )

                self._copy_bn_selected(
                    sub_block.bn1, global_block.bn1, keep
                )
                self._copy_bn_selected(
                    sub_block.bn2, global_block.bn2, keep
                )


            sub_model.fc.weight.copy_(
                self.global_model.fc.weight.index_select(1, keep)
            )
            if self.global_model.fc.bias is not None:
                sub_model.fc.bias.copy_(self.global_model.fc.bias)
        self.pruning_records[client_id] = {
            'keep_indices': keep_indices.tolist()
        }

        return sub_model.to(device)

    def restore_dpcnn_model(self, client_id, trained_sub_model):
        client_id = int(client_id)
        restored_model = copy.deepcopy(self.global_model)
        device = next(restored_model.parameters()).device
        trained_sub_model = trained_sub_model.to(device)

        keep = torch.as_tensor(
            self.pruning_records[client_id]['keep_indices'],
            dtype=torch.long,
            device=device,
        )
        with torch.no_grad():

            restored_model.embedding.weight.copy_(
                trained_sub_model.embedding.weight.detach().to(device)
            )


            restored_region_conv = restored_model.region_embedding[0]
            trained_region_conv = trained_sub_model.region_embedding[0]
            restored_region_conv.weight[keep] = (
                trained_region_conv.weight.detach().to(device)
            )
            if restored_region_conv.bias is not None:
                restored_region_conv.bias[keep] = (
                    trained_region_conv.bias.detach().to(device)
                )
            self._restore_bn_selected(
                restored_model.region_embedding[1],
                trained_sub_model.region_embedding[1],
                keep,
            )
            row = keep.unsqueeze(1)
            column = keep.unsqueeze(0)
            for restored_block, trained_block in zip(
                    restored_model.conv_blocks,
                    trained_sub_model.conv_blocks):
                restored_block.conv1.weight[
                    row, column, :
                ] = trained_block.conv1.weight.detach().to(device)
                restored_block.conv2.weight[
                    row, column, :
                ] = trained_block.conv2.weight.detach().to(device)

                if restored_block.conv1.bias is not None:
                    restored_block.conv1.bias[keep] = (
                        trained_block.conv1.bias.detach().to(device)
                    )
                if restored_block.conv2.bias is not None:
                    restored_block.conv2.bias[keep] = (
                        trained_block.conv2.bias.detach().to(device)
                    )

                self._restore_bn_selected(
                    restored_block.bn1, trained_block.bn1, keep
                )
                self._restore_bn_selected(
                    restored_block.bn2, trained_block.bn2, keep
                )


            restored_model.fc.weight[:, keep] = (
                trained_sub_model.fc.weight.detach().to(device)
            )
            if restored_model.fc.bias is not None:
                restored_model.fc.bias.copy_(
                    trained_sub_model.fc.bias.detach().to(device)
                )

        return {
            key: value.detach().cpu().clone()
            for key, value in restored_model.state_dict().items()
        }

    @staticmethod
    def get_model_size(model):
        return int(sum(p.numel() for p in model.parameters()))