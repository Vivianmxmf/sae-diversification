from copy import deepcopy

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


class SparseAutoencoder(nn.Module):
    def __init__(self, n_assets: int, n_factors: int) -> None:
        super().__init__()
        self.b_pre = nn.Parameter(torch.zeros(n_assets))
        self.W_enc = nn.Parameter(nn.init.kaiming_uniform_(torch.empty(n_assets, n_factors)))
        self.b_enc = nn.Parameter(torch.zeros(n_factors))
        self.b_dec = nn.Parameter(torch.zeros(n_assets))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        code = F.relu((x - self.b_pre) @ self.W_enc + self.b_enc)
        decoder = F.normalize(self.W_enc, dim=0).T
        return code @ decoder + self.b_dec, code


def masked_mse(prediction: Tensor, target: Tensor, observed: Tensor) -> Tensor:
    error = (prediction - target).masked_fill(~observed, 0)
    return error.square().sum() / observed.sum().clamp_min(1)


def fit_sae(
    history: np.ndarray,
    n_factors: int,
    seed: int,
    epochs: int = 100,
    penalty: float = 0.1,
) -> SparseAutoencoder:
    if epochs < 1 or len(history) < 2:
        raise ValueError("Training needs at least one epoch and two days of history.")
    torch.manual_seed(seed)
    model = SparseAutoencoder(history.shape[1], n_factors)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    observed = torch.from_numpy(np.isfinite(history))
    values = torch.from_numpy(np.nan_to_num(history)).float()
    split = len(values) - max(1, len(values) // 10)
    training = TensorDataset(values[:split], observed[:split])
    batches = DataLoader(training, batch_size=128, shuffle=True)
    validation = values[split:]

    best_loss = float("inf")
    best_epoch = -1
    best_state = None
    for epoch in range(epochs):
        model.train()
        for x, mask in batches:
            reconstruction, code = model(x)
            loss = masked_mse(reconstruction, x, mask) + penalty * code.abs().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            prediction, _ = model(validation)
            mse = masked_mse(prediction, validation, observed[split:]).item()
        if mse < best_loss - 1e-6:
            best_loss = mse
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
        elif epoch - best_epoch >= 15:
            break

    if best_state is None:
        raise ValueError("No finite validation loss. Check the input scores.")
    model.load_state_dict(best_state)
    return model
