"""SATSENTINEL's next-step predictor: a small 2-layer LSTM."""
import torch.nn as nn


class LSTMPredictor(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):                 # x: (batch, window, features)
        h, _ = self.lstm(x)
        return self.out(h[:, -1, :]).squeeze(-1)
