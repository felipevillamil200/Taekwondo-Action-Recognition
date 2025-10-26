import torch
import torch.nn as nn

class ActionLSTM(nn.Module):
    """
    Modelo LSTM para clasificación de acciones a partir de secuencias de poses.
    input_dim: número de características por frame (33 keypoints * 3 coords = 99)
    hidden: tamaño de la capa oculta
    layers: número de capas LSTM
    num_classes: cantidad de clases de acción a predecir
    """
    def __init__(self, input_dim=99, hidden=128, layers=2, num_classes=6, dropout=0.2, bidirectional=True):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional
        )
        self.fc = nn.Linear(hidden * (2 if bidirectional else 1), num_classes)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        y, _ = self.lstm(x)
        # Tomamos la última salida temporal
        y = y[:, -1, :]
        out = self.fc(y)
        return out
