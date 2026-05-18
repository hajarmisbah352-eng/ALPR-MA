
import os, cv2, json, time, glob, torch, warnings
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

# ── Charger data_dictionary.json ────────────────────────────────
DICT_PATH = None
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files:
        if f.startswith("data_dictionary"):
            DICT_PATH = os.path.join(root, f)
            break

with open(DICT_PATH, encoding='utf-8') as f:
    dd = json.load(f)

CLASSES     = dd['classes']
char2idx    = dd['char2idx']
idx2char    = {int(k): v for k, v in dd['idx2char'].items()}
arabic_map  = dd['arabic_mapping']
NUM_CLASSES = dd['num_classes_without_blank']
BLANK_IDX   = dd['blank_token']['index']
T_STEPS     = dd['model']['sequence_length']

IDX_TO_ARABIC = {
    int(k): arabic_map.get(v, v)
    for k, v in dd['idx2char'].items()
}

# ── val_transform ────────────────────────────────────────────────
val_transform = transforms.Compose([
    transforms.Resize((32, 128)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

# ── Architecture CRNN ────────────────────────────────────────────
class CRNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES + 1,
                 hidden_size=256, num_layers=2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, (2, 1), padding=0),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )
        self.bilstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=False,
            bidirectional=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(0.2)
        self.fc      = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        feat = self.cnn(x)
        feat = feat.squeeze(2)
        feat = feat.permute(2, 0, 1)
        out, _ = self.bilstm(feat)
        out = self.dropout(out)
        out = self.fc(out)
        return F.log_softmax(out, dim=2)

# ── Fonctions utilitaires ────────────────────────────────────────
def get_rectified_plate(image_bgr, box_coords):
    try:
        x1, y1, x2, y2 = map(int, box_coords)
    except Exception:
        return None
    plate_crop = image_bgr[y1:y2, x1:x2]
    if plate_crop is None or plate_crop.size == 0:
        return None
    rectified  = cv2.resize(plate_crop, (128, 32))
    gray_plate = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
    return gray_plate

def prepare_tensor(gray_plate):
    pil_img = Image.fromarray(gray_plate)
    tensor  = val_transform(pil_img).unsqueeze(0)
    return tensor

def greedy_decode_arabic(log_probs):
    indices = log_probs.argmax(dim=2).permute(1, 0)
    results = []
    for seq in indices:
        tokens, prev = [], BLANK_IDX
        for idx in seq.tolist():
            if idx != BLANK_IDX and idx != prev and idx < NUM_CLASSES:
                arabic_char = IDX_TO_ARABIC.get(idx, idx2char.get(idx, '?'))
                tokens.append(arabic_char)
            prev = idx
        results.append(''.join(tokens))
    return results

# ── Classe principale ────────────────────────────────────────────
class LicensePlatePipeline:

    def __init__(self, yolo_path, crnn_path, conf_threshold=0.3):
        self.conf_threshold = conf_threshold
        self.detector = YOLO(yolo_path)
        self.ocr = CRNN(num_classes=NUM_CLASSES + 1)
        state = torch.load(crnn_path, map_location='cpu')
        if isinstance(state, dict) and 'model_state_dict' in state:
            state = state['model_state_dict']
        self.ocr.load_state_dict(state)
        self.ocr.eval()
        print("✅ Pipeline chargé")

    def detect_plate(self, image_bgr):
        results = self.detector.predict(
            source=image_bgr, conf=self.conf_threshold, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None, None
        boxes    = results[0].boxes
        best_idx = boxes.conf.argmax()
        box      = boxes.xyxy[best_idx].cpu().numpy()
        conf     = float(boxes.conf[best_idx].cpu().numpy())
        return list(map(int, box)), conf

    def run(self, image_input):
        """
        Accepte image_path (str) OU numpy array (BGR).
        Retourne un dict unifié pour l'API.
        """
        t0 = time.time()

        # ← ADAPTATION : accepter path ou numpy
        if isinstance(image_input, str):
            image = cv2.imread(image_input)
        else:
            image = image_input  # numpy array depuis l'API

        result = {
            "plate_text"   : None,
            "bbox"         : None,
            "confidence"   : None,
            "processing_ms": None,
            "status"       : "no_plate_detected"
        }

        bbox, conf = self.detect_plate(image)
        if bbox is None:
            result["processing_ms"] = round((time.time() - t0) * 1000, 2)
            return result

        result["bbox"]       = bbox
        result["confidence"] = round(conf, 3)

        tensor, gray_crop = self._normalize(image, bbox)
        if tensor is None:
            result["processing_ms"] = round((time.time() - t0) * 1000, 2)
            return result

        result["plate_text"]    = self._ocr(tensor)
        result["status"]        = "success"
        result["processing_ms"] = round((time.time() - t0) * 1000, 2)
        return result

    def _normalize(self, image_bgr, bbox):
        gray = get_rectified_plate(image_bgr, bbox)
        if gray is None:
            return None, None
        return prepare_tensor(gray), gray

    def _ocr(self, tensor):
        with torch.no_grad():
            log_probs = self.ocr(tensor)
        texts = greedy_decode_arabic(log_probs)
        return texts[0] if texts else "?"
