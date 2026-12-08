"""Next-step predictors. All take x: (batch, window, features) and return the predicted next telemetry value (batch,).
LSTM = SATSENTINEL's original predictor. GRU and TCN are the alternatives studied in SATSENTINEL 3.0 (same window, same width)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMPredictor(nn.Module):
    def __init__(self, n_features, hidden):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):                 # x: (batch, window, features)
        h, _ = self.lstm(x)
        return self.out(h[:, -1, :]).squeeze(-1)


class GRUPredictor(nn.Module):
    """Same layout as the LSTM (2 layers, same hidden size); only the recurrent cell differs."""
    def __init__(self, n_features, hidden):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.gru(x)
        return self.out(h[:, -1, :]).squeeze(-1)


class TCNPredictor(nn.Module):
    """Temporal convolutional network: causal dilated 1-D convolutions with residual connections.
    5 blocks, kernel 3, dilations 1,2,4,8,16 -> receptive field 1 + 2*(1+2+4+8+16) = 63 >= window (50)."""
    DILATIONS = (1, 2, 4, 8, 16)

    def __init__(self, n_features, hidden, kernel=3):
        super().__init__()
        self.kernel = kernel
        self.convs = nn.ModuleList([nn.Conv1d(n_features if i == 0 else hidden, hidden, kernel, dilation=d)
                                    for i, d in enumerate(self.DILATIONS)])
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h = x.transpose(1, 2)                                       # (batch, features, window)
        for i, (conv, d) in enumerate(zip(self.convs, self.DILATIONS)):
            y = F.relu(conv(F.pad(h, ((self.kernel - 1) * d, 0))))  # left padding only -> causal
            h = y if i == 0 else h + y                              # residual (first block changes width)
        return self.out(h[:, :, -1]).squeeze(-1)


PREDICTORS = {"lstm": LSTMPredictor, "gru": GRUPredictor, "tcn": TCNPredictor}


def build_predictor(name, n_features, hidden):
    return PREDICTORS[name](n_features, hidden)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
