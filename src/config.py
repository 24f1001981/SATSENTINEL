"""All settings in one place, so every experiment uses the same numbers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "nasa"
SCORES_DIR = ROOT / "results" / "scores"
RESULTS_DIR = ROOT / "results"

# --- model / training settings (kept small so it runs on a normal laptop CPU) ---
WINDOW = 50        # how many past timesteps the model looks at
HIDDEN = 32        # size of the LSTM layers
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
SEEDS = [0, 1, 2]   # training seeds used for the stability test


# --- validation / test split of the 81 labelled channels ---
VAL_FRACTION = 0.25  # 25% of channels are used ONLY for tuning, rest for final test
SPLIT_SEED = 0   # fixed channel split (see results/split.json)
