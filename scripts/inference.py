"""
Battery SOH Inference Module.

Loads trained DualChannelLSTM model and predicts SOH from (X_d, X_c) sequences.

Usage:
    from inference import load_model, predict_soh
    model = load_model('path/to/model.pth')
    soh_pred = predict_soh(model, X_d, X_c)
"""

import torch
import numpy as np


# ============================================
# Model definition (must match training)
# ============================================
class DualChannelLSTM(torch.nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.d_lstm = torch.nn.LSTM(input_size, hidden_size, num_layers,
                                    batch_first=True, dropout=dropout)
        self.c_lstm = torch.nn.LSTM(input_size, hidden_size, num_layers,
                                    batch_first=True, dropout=dropout)
        self.fc = torch.nn.Linear(hidden_size * 2, 1)

    def forward(self, x_d, x_c):
        _, (h_d, _) = self.d_lstm(x_d)
        _, (h_c, _) = self.c_lstm(x_c)
        out = torch.cat([h_d[-1], h_c[-1]], dim=1)
        return self.fc(out).squeeze(-1)


# ============================================
# Config (must match training config_groupkfold.py)
# ============================================
N_FEATURES = 23
HIDDEN_SIZE = 32
N_LAYERS = 2
DROPOUT = 0.0  # dropout is disabled during inference


def load_model(model_path, device=None):
    """
    Load trained DualChannelLSTM from a .pth file.

    Parameters
    ----------
    model_path : str
        Path to the .pth model weights file.
    device : torch.device or None
        Device to load model to. Auto-detects CUDA if available.

    Returns
    -------
    model : DualChannelLSTM in eval mode.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DualChannelLSTM(N_FEATURES, HIDDEN_SIZE, N_LAYERS, DROPOUT).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model


def predict_soh(model, X_d, X_c, batch_size=64):
    """
    Predict SOH from dual-channel sequences.

    Parameters
    ----------
    model : DualChannelLSTM
        Loaded model in eval mode.
    X_d : np.ndarray, shape (n_samples, time_steps, n_features)
        Discharge channel sequences.
    X_c : np.ndarray, shape (n_samples, time_steps, n_features)
        Charge channel sequences.
    batch_size : int
        Batch size for inference.

    Returns
    -------
    soh_pred : np.ndarray, shape (n_samples,)
        Predicted SOH values.
    """
    device = next(model.parameters()).device
    n = len(X_d)
    preds = []

    for i in range(0, n, batch_size):
        batch_d = torch.tensor(X_d[i:i + batch_size], dtype=torch.float32).to(device)
        batch_c = torch.tensor(X_c[i:i + batch_size], dtype=torch.float32).to(device)

        with torch.no_grad():
            out = model(batch_d, batch_c)
        preds.append(out.cpu().numpy())

    return np.concatenate(preds)
