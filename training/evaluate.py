import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from models.classifier.lstm_model import ActionLSTM

# === CARGA DE DATOS ===
X = np.load("training/X.npy")
y = np.load("training/y.npy")
NUM_CLASSES = len(np.unique(y))

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ActionLSTM(num_classes=NUM_CLASSES).to(device)
model.load_state_dict(torch.load("models/weights/action_lstm.pt", map_location=device))
model.eval()

preds = []
with torch.no_grad():
    for seq in X_test:
        x = torch.from_numpy(seq).float().unsqueeze(0).to(device)
        out = model(x)
        preds.append(out.argmax(dim=1).cpu().item())

print("=== Resultados ===")
print(classification_report(y_test, preds))
print("Matriz de confusión:")
print(confusion_matrix(y_test, preds))
