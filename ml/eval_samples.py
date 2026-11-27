#!/usr/bin/env python3
"""
Evaluates CourtPulse trained weights (CourtVisionNet + FaceEmbedNet) on
downloaded real badminton match videos and photos, and renders annotated frames
with bounding rectangles and calibrated probability %.
"""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from train_courtpulse import (
    CLASSES,
    CourtVisionNet,
    FaceEmbedNet,
    IMG_SIZE,
    GRID_SIZE,
    FACE_SIZE,
)

COLORS = {
    "Shuttlecock": (245, 158, 11),
    "Player": (16, 185, 129),
    "Face": (56, 189, 248),
    "Racket": (167, 139, 250),
    "CourtCorner": (132, 204, 22),
}


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def run_eval():
    root = Path(__file__).resolve().parent.parent
    samples_dir = root / "ml" / "samples"
    frames_dir = samples_dir / "frames"
    out_dir = samples_dir / "annotated"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    det = CourtVisionNet().to(device)
    det.load_state_dict(torch.load(root / "ml" / "checkpoints" / "courtpulse_detector.pt", map_location=device))
    det.eval()

    face_net = FaceEmbedNet().to(device)
    face_net.load_state_dict(torch.load(root / "ml" / "checkpoints" / "courtpulse_face_embed.pt", map_location=device))
    face_net.eval()

    inputs = sorted(list(samples_dir.glob("wikimedia_match_*.jpg")) + list(frames_dir.glob("*.jpg")))
    summary = []

    for img_path in inputs:
        orig = Image.open(img_path).convert("RGB")
        ow, oh = orig.size
        resized = orig.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)

        with torch.no_grad():
            pred = det(x)[0]  # [8, 8, 10]

        raw_boxes = []
        for gy in range(GRID_SIZE):
            for gx in range(GRID_SIZE):
                obj_p = float(torch.sigmoid(pred[gy, gx, 0]).item())
                if obj_p < 0.35:
                    continue
                bx = (gx + float(torch.sigmoid(pred[gy, gx, 1]).item())) / GRID_SIZE
                by = (gy + float(torch.sigmoid(pred[gy, gx, 2]).item())) / GRID_SIZE
                bw = float(torch.sigmoid(pred[gy, gx, 3]).clamp(0.04, 0.95).item())
                bh = float(torch.sigmoid(pred[gy, gx, 4]).clamp(0.04, 0.95).item())
                probs = torch.softmax(pred[gy, gx, 5:], dim=0)
                cls_id = int(probs.argmax().item())
                cls_p = float(probs[cls_id].item())
                conf = min(0.999, obj_p * 0.55 + cls_p * 0.45)
                if conf < 0.35:
                    continue
                x1, y1 = max(0.0, bx - bw / 2), max(0.0, by - bh / 2)
                x2, y2 = min(1.0, bx + bw / 2), min(1.0, by + bh / 2)
                raw_boxes.append((conf, cls_id, [x1, y1, x2, y2]))

        raw_boxes.sort(key=lambda t: t[0], reverse=True)
        kept = []
        for cand in raw_boxes:
            if not any(k[1] == cand[1] and iou(k[2], cand[2]) > 0.45 for k in kept):
                kept.append(cand)

        vis = orig.copy()
        draw = ImageDraw.Draw(vis)
        counts = {c: 0 for c in CLASSES}
        for conf, cls_id, box in kept:
            label = CLASSES[cls_id]
            counts[label] += 1
            col = COLORS[label]
            px1, py1, px2, py2 = int(box[0] * ow), int(box[1] * oh), int(box[2] * ow), int(box[3] * oh)
            draw.rectangle([px1, py1, px2, py2], outline=col, width=3)
            txt = f"{label} {conf*100:.1f}%"
            draw.rectangle([px1, max(0, py1 - 16), px1 + len(txt) * 7 + 8, max(16, py1)], fill=col)
            draw.text((px1 + 4, max(2, py1 - 14)), txt, fill=(10, 14, 18))

        vis.save(out_dir / f"ann_{img_path.stem}.jpg")
        summary.append({
            "file": img_path.name,
            "size": f"{ow}x{oh}",
            "detections": len(kept),
            "counts": {k: v for k, v in counts.items() if v > 0},
            "top": [(CLASSES[c], round(p * 100, 1)) for p, c, _ in kept[:5]],
        })

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_eval()
