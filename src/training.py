"""Train the SATSENTINEL predictor on one channel (training file only) and predict the test file."""
import numpy as np
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from .config import WINDOW, HIDDEN, EPOCHS, BATCH_SIZE, LEARNING_RATE
from .data import load_channel
from .models import build_predictor

torch.set_num_threads(1)


def make_windows(arr, window):
    """Inputs arr[t-window:t, :] -> target arr[t, 0], for every t >= window."""
    x = sliding_window_view(arr, (window, arr.shape[1]))[:-1, 0]
    return np.ascontiguousarray(x), arr[window:, 0]


def train_and_score(chan_id, seed, model_name="lstm"):
    window = WINDOW
    torch.manual_seed(seed); np.random.seed(seed)
    train, test = load_channel(chan_id)
    xtr, ytr = make_windows(train, window)
    xtr, ytr = torch.tensor(xtr), torch.tensor(ytr)
    model = build_predictor(model_name, train.shape[1], HIDDEN)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(EPOCHS):                     # fixed number of epochs, no validation split -> nothing to leak
        order = torch.randperm(len(xtr))
        for i in range(0, len(order), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            opt.zero_grad(); loss_fn(model(xtr[idx]), ytr[idx]).backward(); opt.step()
    xte, _ = make_windows(test, window)
    xte = torch.tensor(xte); model.eval()
    with torch.no_grad():
        pred = np.concatenate([model(xte[i:i + 1024]).numpy() for i in range(0, len(xte), 1024)])
    full_pred = np.full(len(test), np.nan, dtype=np.float32); full_pred[window:] = pred
    error = np.zeros(len(test), dtype=np.float32); error[window:] = np.abs(test[window:, 0] - pred)   # E_t = |x_t - x_hat_t|
    return full_pred, error
