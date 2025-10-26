import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from models.classifier.lstm_model import ActionLSTM

# === CONFIGURACIÓN ===
X = np.load("training/X.npy")
y = np.load("training/y.npy")
EPOCHS = 30
BATCH_SIZE = 32
LR = 1e-3
NUM_CLASSES = len(np.unique(y))

# Dataset
X_tensor = torch.from_numpy(X).float()
y_tensor = torch.from_numpy(y).long()
dataset = TensorDataset(X_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Modelo
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ActionLSTM(num_classes=NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

print(f"Entrenando en {device.upper()} con {len(dataset)} muestras...")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        loss = criterion(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Época {epoch+1}/{EPOCHS} - Pérdida: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), "models/weights/action_lstm.pt")
print("✅ Modelo guardado en models/weights/action_lstm.pt")
