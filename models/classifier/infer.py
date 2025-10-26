import torch, numpy as np
from models.classifier.lstm_model import ActionLSTM

class ActionInfer:
    def __init__(self, ckpt_path, device='cpu', class_names=None):
        self.device = device
        self.model = ActionLSTM(num_classes=len(class_names)).to(device)
        self.loaded_ok = True
        try:
            self.model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=True)
        except Exception as e:
            print(f'⚠️ No se pudo cargar el modelo con strict=True: {e}')
            # Reintenta en modo tolerante para permitir demo
            try:
                self.model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
            except Exception as e2:
                print(f'⚠️ Carga tolerante también falló: {e2}')
                self.loaded_ok = False
            else:
                self.loaded_ok = False  # cargó, pero dimensiones no coinciden -> demo
        self.model.eval()
        self.class_names = class_names

    @torch.no_grad()
    def predict_window(self, seq_feats):
        x = torch.from_numpy(seq_feats).float().unsqueeze(0).to(self.device)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        return self.class_names[idx], float(probs[idx]), probs
