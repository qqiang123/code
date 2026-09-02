import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        data, label = self.dataset[self.idxs[item]]

        if not torch.is_tensor(data):
            data = torch.as_tensor(data)

        if torch.is_tensor(label):
            label = label.long()
        else:
            label = torch.tensor(label, dtype=torch.long)

        return data, label


class LocalUpdate:
    def __init__(self, args, dataset, idxs):
        self.args = args
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

        self.criterion = nn.CrossEntropyLoss().to(self.device)

        self.trainloader = DataLoader(
            DatasetSplit(dataset, idxs),
            batch_size=args.local_bs,
            shuffle=True
        )

    def _build_optimizer(self, model, lr):
        if self.args.optimizer.lower() == 'sgd':
            return torch.optim.SGD(
                model.parameters(),
                lr=lr,
                momentum=self.args.momentum,
                weight_decay=self.args.weight_decay
            )

    def update_weights(self, model, local_ep, lr):
        model.train()

        optimizer = self._build_optimizer(model, lr)
        batch_loss = []

        for batch_idx, (data, labels) in enumerate(self.trainloader):
            device = next(model.parameters()).device

            data = data.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(data)
            loss = self.criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            batch_loss.append(
                float(loss.detach().cpu().item())
            )

            if batch_idx + 1 >= int(local_ep):
                break

        return model.state_dict(), float(np.mean(batch_loss))


def test_inference(args, model, test_dataset):
    model.eval()

    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss().to(device)

    testloader = DataLoader(
        test_dataset,
        batch_size=args.test_bs,
        shuffle=False
    )

    total = 0
    correct = 0
    losses = []

    with torch.no_grad():
        for data, labels in testloader:
            data = data.to(device)
            labels = labels.to(device)

            outputs = model(data)
            loss = criterion(outputs, labels)

            losses.append(float(loss.item()))

            pred_labels = torch.argmax(outputs, dim=1)

            correct += int(
                torch.eq(pred_labels, labels).sum().item()
            )
            total += int(labels.numel())

    return correct / float(total), float(np.mean(losses))