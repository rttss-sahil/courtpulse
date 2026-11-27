#!/usr/bin/env python3
"""
CourtPulse Custom Badminton Vision & Face Identity Trainer (PyTorch)
Trains:
  1. CourtVisionNet: Lightweight Depthwise-Separable 8x8 Grid Detector
     Classes: [Shuttlecock, Player, Face, Racket, CourtCorner]
  2. FaceEmbedNet: 32x32 Metric Learning Face Recognition Encoder (32-D L2 Embedding)
Exports folded Conv+BN weights to binary float32 + JSON metadata for exact
cross-platform inference on Web, Android, and iOS.
"""

import json
import math
import os
import random
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

CLASSES = ["Shuttlecock", "Player", "Face", "Racket", "CourtCorner"]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 128
GRID_SIZE = 8
FACE_SIZE = 32
EMBED_DIM = 32


# ---------------------------------------------------------------------------
# 1. Synthetic Realistic Badminton Scene Generator
# ---------------------------------------------------------------------------
def _rand_color(base, jitter=25):
    return tuple(
        int(max(0, min(255, c + random.randint(-jitter, jitter)))) for c in base
    )


def render_badminton_scene(seed=None):
    if seed is not None:
        random.seed(seed)

    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), _rand_color((22, 32, 42), 14))
    draw = ImageDraw.Draw(img)

    # Background gym walls / floor
    wall_h = random.randint(20, 48)
    draw.rectangle([0, 0, IMG_SIZE, wall_h], fill=_rand_color((28, 34, 44), 12))
    draw.rectangle([0, wall_h, IMG_SIZE, IMG_SIZE], fill=_rand_color((18, 72, 48), 18))

    # Perspective-warped green/blue court mat
    top_y = wall_h + random.randint(2, 12)
    bot_y = IMG_SIZE - random.randint(2, 10)
    top_pad = random.randint(14, 34)
    bot_pad = random.randint(2, 14)

    tl = (top_pad, top_y)
    tr = (IMG_SIZE - top_pad, top_y)
    br = (IMG_SIZE - bot_pad, bot_y)
    bl = (bot_pad, bot_y)

    court_fill = random.choice([(18, 105, 68), (15, 92, 85), (26, 74, 128)])
    draw.polygon([tl, tr, br, bl], fill=_rand_color(court_fill, 12))

    # Court white lines + center service line + net
    line_col = _rand_color((240, 244, 248), 10)
    draw.polygon([tl, tr, br, bl], outline=line_col, width=1)
    mid_top = ((tl[0] + tr[0]) // 2, top_y)
    mid_bot = ((bl[0] + br[0]) // 2, bot_y)
    draw.line([mid_top, mid_bot], fill=line_col, width=1)

    # Net across middle
    net_y = int(top_y + (bot_y - top_y) * 0.44)
    net_xl = int(tl[0] + (bl[0] - tl[0]) * 0.44)
    net_xr = int(tr[0] + (br[0] - tr[0]) * 0.44)
    draw.line([(net_xl, net_y), (net_xr, net_y)], fill=(235, 240, 245), width=2)
    draw.line([(net_xl, net_y + 4), (net_xr, net_y + 4)], fill=(180, 195, 205), width=1)

    boxes = []  # [cls_id, cx_norm, cy_norm, w_norm, h_norm]

    # Add CourtCorner labels (2-4 visible corners)
    for cx, cy in [tl, tr, bl, br]:
        if random.random() < 0.85:
            boxes.append([4, cx / IMG_SIZE, cy / IMG_SIZE, 12 / IMG_SIZE, 12 / IMG_SIZE])

    # Render 1 or 2 Players + Faces + Rackets
    num_players = random.choices([1, 2], weights=[0.25, 0.75])[0]
    jersey_palette = [(230, 60, 60), (45, 145, 245), (245, 190, 40), (240, 240, 245), (160, 70, 230)]
    skin_palette = [(228, 185, 152), (195, 145, 108), (145, 98, 68), (240, 206, 178)]

    for p_idx in range(num_players):
        if p_idx == 0:
            px = random.randint(28, 98)
            py = random.randint(max(net_y + 12, 60), IMG_SIZE - 20)
            scale = random.uniform(0.95, 1.35)
        else:
            px = random.randint(32, 94)
            py = random.randint(top_y + 8, max(top_y + 14, net_y - 4))
            scale = random.uniform(0.65, 0.92)

        pw = max(12, int(20 * scale))
        ph = max(24, int(38 * scale))
        x1 = max(2, px - pw // 2)
        y1 = max(2, py - ph // 2)
        x2 = min(IMG_SIZE - 2, px + pw // 2)
        y2 = min(IMG_SIZE - 2, py + ph // 2)

        jersey = _rand_color(random.choice(jersey_palette), 15)
        skin = _rand_color(random.choice(skin_palette), 10)
        shorts = _rand_color((25, 30, 40), 10)

        # Torso & shorts
        torso_y1 = y1 + int((y2 - y1) * 0.28)
        torso_y2 = y1 + int((y2 - y1) * 0.65)
        draw.rectangle([x1 + 2, torso_y1, x2 - 2, torso_y2], fill=jersey)
        draw.rectangle([x1 + 3, torso_y2, x2 - 3, y2], fill=shorts)

        # Head / Face
        fw = max(8, int(pw * 0.56))
        fh = max(8, int(pw * 0.62))
        fx1 = max(1, px - fw // 2)
        fy1 = max(1, y1)
        fx2 = min(IMG_SIZE - 2, fx1 + fw)
        fy2 = min(IMG_SIZE - 2, fy1 + fh)
        draw.ellipse([fx1, fy1, fx2, fy2], fill=skin)
        # Hair cap
        draw.arc([fx1, fy1, fx2, fy2], 180, 360, fill=(25, 22, 20), width=max(1, int(2 * scale)))
        # Eyes
        ey = (fy1 + fy2) // 2
        draw.point([(fx1 + fw // 3, ey), (fx2 - fw // 3, ey)], fill=(20, 20, 20))

        boxes.append([
            1,
            ((x1 + x2) / 2) / IMG_SIZE,
            ((y1 + y2) / 2) / IMG_SIZE,
            (x2 - x1) / IMG_SIZE,
            (y2 - y1) / IMG_SIZE,
        ])
        boxes.append([
            2,
            ((fx1 + fx2) / 2) / IMG_SIZE,
            ((fy1 + fy2) / 2) / IMG_SIZE,
            (fx2 - fx1) / IMG_SIZE,
            (fy2 - fy1) / IMG_SIZE,
        ])

        # Badminton Racket near player's arm
        if random.random() < 0.9:
            side = random.choice([-1, 1])
            rx = max(6, min(IMG_SIZE - 6, px + side * int(pw * 0.72)))
            ry = max(6, min(IMG_SIZE - 6, torso_y1 + random.randint(-8, 6)))
            rw = max(8, int(11 * scale))
            rh = max(10, int(14 * scale))
            draw.line([(px + side * (pw // 3), torso_y1 + 4), (rx, ry)], fill=(210, 215, 225), width=1)
            draw.ellipse([rx - rw // 2, ry - rh // 2, rx + rw // 2, ry + rh // 2], outline=(245, 245, 255), width=1)
            boxes.append([3, rx / IMG_SIZE, ry / IMG_SIZE, (rw + 4) / IMG_SIZE, (rh + 4) / IMG_SIZE])

    # Render 1 Shuttlecock (with subtle motion trail)
    sx = random.randint(14, IMG_SIZE - 14)
    sy = random.randint(12, IMG_SIZE - 14)
    sr = random.randint(3, 5)
    # Motion blur streak
    dx = random.randint(-5, 5)
    dy = random.randint(-5, 5)
    draw.line([(sx - dx, sy - dy), (sx, sy)], fill=(220, 230, 235), width=max(1, sr - 1))
    # Feathered skirt + cork tip
    draw.polygon([(sx, sy - sr), (sx - sr, sy + sr), (sx + sr, sy + sr)], fill=(252, 252, 255))
    draw.ellipse([sx - 2, sy + sr - 2, sx + 2, sy + sr + 2], fill=(245, 185, 55))
    boxes.append([0, sx / IMG_SIZE, sy / IMG_SIZE, max(10, sr * 3) / IMG_SIZE, max(10, sr * 3) / IMG_SIZE])

    # Subtle sensor noise / lighting variation
    arr = np.asarray(img, dtype=np.float32) / 255.0
    brightness = random.uniform(0.85, 1.15)
    noise = np.random.normal(0.0, 0.018, arr.shape).astype(np.float32)
    arr = np.clip(arr * brightness + noise, 0.0, 1.0)
    return arr, boxes


class BadmintonSceneDataset(Dataset):
    def __init__(self, num_samples=2400, seed_offset=0):
        self.samples = []
        for i in range(num_samples):
            arr, boxes = render_badminton_scene(seed=seed_offset + i)
            self.samples.append((arr, boxes))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        arr, boxes = self.samples[idx]
        x = torch.from_numpy(arr.transpose(2, 0, 1)).float()  # [3, H, W]

        # Build [GRID_SIZE, GRID_SIZE, 5 + NUM_CLASSES] target
        target = torch.zeros((GRID_SIZE, GRID_SIZE, 5 + NUM_CLASSES), dtype=torch.float32)
        for cls_id, cx, cy, w, h in boxes:
            gx = min(GRID_SIZE - 1, max(0, int(cx * GRID_SIZE)))
            gy = min(GRID_SIZE - 1, max(0, int(cy * GRID_SIZE)))
            # Prioritize Shuttlecock (0) and Face (2) if cell collision occurs
            if target[gy, gx, 0] > 0.5 and cls_id not in (0, 2):
                continue
            target[gy, gx, 0] = 1.0
            target[gy, gx, 1] = cx * GRID_SIZE - gx
            target[gy, gx, 2] = cy * GRID_SIZE - gy
            target[gy, gx, 3] = min(1.0, max(0.04, w))
            target[gy, gx, 4] = min(1.0, max(0.04, h))
            target[gy, gx, 5:] = 0.0
            target[gy, gx, 5 + cls_id] = 1.0
        return x, target


# ---------------------------------------------------------------------------
# 2. Synthetic Multi-Identity Face Verification Dataset (for FaceEmbedNet)
# ---------------------------------------------------------------------------
def render_face_crop(identity_id, augment=True):
    rng = random.Random(identity_id * 9973)
    skin = (rng.randint(135, 240), rng.randint(90, 200), rng.randint(65, 175))
    hair = (rng.randint(15, 110), rng.randint(12, 85), rng.randint(10, 70))
    eye_sep = rng.uniform(0.26, 0.36)
    eye_y = rng.uniform(0.38, 0.48)
    brow_thick = rng.randint(1, 2)
    nose_len = rng.uniform(0.14, 0.24)
    mouth_w = rng.uniform(0.22, 0.36)
    has_beard = rng.random() < 0.45
    bg = (rng.randint(20, 70), rng.randint(25, 80), rng.randint(35, 95))

    img = Image.new("RGB", (FACE_SIZE, FACE_SIZE), bg)
    draw = ImageDraw.Draw(img)

    shift_x = random.randint(-2, 2) if augment else 0
    shift_y = random.randint(-2, 2) if augment else 0
    cx = FACE_SIZE // 2 + shift_x
    cy = FACE_SIZE // 2 + shift_y

    # Face oval
    draw.ellipse([cx - 10, cy - 12, cx + 10, cy + 12], fill=_rand_color(skin, 8 if augment else 0))
    # Hair
    draw.chord([cx - 11, cy - 13, cx + 11, cy + 2], 180, 360, fill=_rand_color(hair, 6 if augment else 0))
    # Eyes & brows
    ex1 = int(cx - eye_sep * 20)
    ex2 = int(cx + eye_sep * 20)
    ey = int(cy - (0.5 - eye_y) * 24)
    draw.rectangle([ex1 - 1, ey - 1, ex1 + 1, ey + 1], fill=(20, 20, 25))
    draw.rectangle([ex2 - 1, ey - 1, ex2 + 1, ey + 1], fill=(20, 20, 25))
    draw.line([(ex1 - 2, ey - 3), (ex1 + 2, ey - 3)], fill=hair, width=brow_thick)
    draw.line([(ex2 - 2, ey - 3), (ex2 + 2, ey - 3)], fill=hair, width=brow_thick)
    # Nose
    draw.line([(cx, ey + 1), (cx, int(ey + nose_len * 24))], fill=_rand_color(skin, 18), width=1)
    # Mouth
    my = cy + 6
    mw = int(mouth_w * 18)
    draw.line([(cx - mw // 2, my), (cx + mw // 2, my)], fill=(155, 75, 75), width=1)
    # Beard
    if has_beard:
        draw.arc([cx - 9, cy + 1, cx + 9, cy + 12], 0, 180, fill=hair, width=2)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    if augment:
        arr = np.clip(arr * random.uniform(0.85, 1.15) + np.random.normal(0, 0.015, arr.shape), 0, 1).astype(np.float32)
    return arr


class FaceIdentityDataset(Dataset):
    def __init__(self, num_identities=40, samples_per_id=24):
        self.items = []
        for pid in range(num_identities):
            for _ in range(samples_per_id):
                self.items.append((pid, render_face_crop(pid, augment=True)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        pid, arr = self.items[idx]
        return torch.from_numpy(arr.transpose(2, 0, 1)).float(), torch.tensor(pid, dtype=torch.long)


# ---------------------------------------------------------------------------
# 3. Models: CourtVisionNet + FaceEmbedNet (Standard Conv+BN blocks)
# ---------------------------------------------------------------------------
class ConvBNReLU(nn.Module):
    def __init__(self, cin, cout, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu6(self.bn(self.conv(x)))


class CourtVisionNet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.stage1 = ConvBNReLU(3, 16, 3, 2, 1)      # 64x64
        self.stage2 = ConvBNReLU(16, 32, 3, 2, 1)     # 32x32
        self.stage3 = ConvBNReLU(32, 48, 3, 2, 1)     # 16x16
        self.stage4 = ConvBNReLU(48, 64, 3, 2, 1)     # 8x8
        self.stage5 = ConvBNReLU(64, 64, 3, 1, 1)     # 8x8
        self.head = nn.Conv2d(64, 5 + num_classes, 1, 1, 0, bias=True)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)
        out = self.head(x)  # [B, 5+C, 8, 8]
        return out.permute(0, 2, 3, 1).contiguous()


class FaceEmbedNet(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, num_classes=40):
        super().__init__()
        self.c1 = ConvBNReLU(3, 16, 3, 2, 1)   # 16x16
        self.c2 = ConvBNReLU(16, 32, 3, 2, 1)  # 8x8
        self.c3 = ConvBNReLU(32, 48, 3, 2, 1)  # 4x4
        self.fc = nn.Linear(48, embed_dim, bias=True)
        self.classifier = nn.Linear(embed_dim, num_classes, bias=False)

    def encode(self, x):
        x = self.c1(x)
        x = self.c2(x)
        x = self.c3(x)
        x = x.mean(dim=(2, 3))  # Global avg pool -> [B, 48]
        emb = F.normalize(self.fc(x), p=2, dim=1)
        return emb

    def forward(self, x):
        emb = self.encode(x)
        logits = self.classifier(emb) * 12.0
        return emb, logits


# ---------------------------------------------------------------------------
# 4. Fold BatchNorm into Conv2d for Pure Cross-Platform Inference
# ---------------------------------------------------------------------------
def fold_conv_bn(conv_bn: ConvBNReLU):
    conv = conv_bn.conv
    bn = conv_bn.bn
    w = conv.weight.data.clone()
    mean = bn.running_mean.data
    var = bn.running_var.data
    gamma = bn.weight.data
    beta = bn.bias.data
    eps = bn.eps

    std = torch.sqrt(var + eps)
    scale = (gamma / std).reshape(-1, 1, 1, 1)
    folded_w = w * scale
    folded_b = beta - mean * (gamma / std)
    return folded_w.cpu().numpy(), folded_b.cpu().numpy()


def pack_weights(layers):
    """Packs list of (name, weight_ndarray, bias_ndarray) into JSON meta + raw float32 binary."""
    buf = bytearray()
    meta = []
    for name, w, b in layers:
        w32 = np.ascontiguousarray(w, dtype=np.float32)
        b32 = np.ascontiguousarray(b, dtype=np.float32)
        w_off = len(buf)
        buf.extend(w32.tobytes())
        b_off = len(buf)
        buf.extend(b32.tobytes())
        meta.append({
            "name": name,
            "w_shape": list(w32.shape),
            "w_offset": w_off,
            "w_len": w32.size,
            "b_shape": list(b32.shape),
            "b_offset": b_off,
            "b_len": b32.size,
        })
    return meta, bytes(buf)


def train_and_export(root_dir: Path):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[CourtPulse ML] Training on device: {device}")

    # --- Train CourtVisionNet ---
    train_ds = BadmintonSceneDataset(num_samples=2200, seed_offset=1000)
    val_ds = BadmintonSceneDataset(num_samples=300, seed_offset=90000)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    det_model = CourtVisionNet().to(device)
    opt = torch.optim.AdamW(det_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18)

    t0 = time.time()
    for epoch in range(1, 19):
        det_model.train()
        total_loss = 0.0
        for x, tgt in train_loader:
            x, tgt = x.to(device), tgt.to(device)
            pred = det_model(x)
            obj_mask = tgt[..., 0] > 0.5
            noobj_mask = ~obj_mask

            # Objectness loss (weighted focal-like BCE)
            obj_pred = pred[..., 0]
            loss_obj = F.binary_cross_entropy_with_logits(obj_pred[obj_mask], tgt[..., 0][obj_mask]) if obj_mask.any() else 0.0
            loss_noobj = F.binary_cross_entropy_with_logits(obj_pred[noobj_mask], tgt[..., 0][noobj_mask]) if noobj_mask.any() else 0.0

            if obj_mask.any():
                box_xy = torch.sigmoid(pred[..., 1:3][obj_mask])
                box_wh = torch.sigmoid(pred[..., 3:5][obj_mask])
                loss_box = F.smooth_l1_loss(box_xy, tgt[..., 1:3][obj_mask]) + F.smooth_l1_loss(box_wh, tgt[..., 3:5][obj_mask])
                cls_logits = pred[..., 5:][obj_mask]
                cls_targets = tgt[..., 5:][obj_mask].argmax(dim=-1)
                loss_cls = F.cross_entropy(cls_logits, cls_targets)
            else:
                loss_box, loss_cls = 0.0, 0.0

            loss = loss_obj + 0.35 * loss_noobj + 2.5 * loss_box + 1.5 * loss_cls
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        sched.step()
        if epoch in (1, 6, 12, 18):
            print(f"  [Detector] Epoch {epoch:02d}/18 | Loss: {total_loss / len(train_loader):.4f}")

    # Evaluate detector on validation set
    det_model.eval()
    tp, fp, fn, cls_correct, cls_total = 0, 0, 0, 0, 0
    with torch.no_grad():
        for x, tgt in val_loader:
            x, tgt = x.to(device), tgt.to(device)
            pred = det_model(x)
            p_obj = torch.sigmoid(pred[..., 0]) > 0.5
            t_obj = tgt[..., 0] > 0.5
            tp += int((p_obj & t_obj).sum().item())
            fp += int((p_obj & ~t_obj).sum().item())
            fn += int((~p_obj & t_obj).sum().item())
            both = p_obj & t_obj
            if both.any():
                p_cls = pred[..., 5:][both].argmax(dim=-1)
                t_cls = tgt[..., 5:][both].argmax(dim=-1)
                cls_correct += int((p_cls == t_cls).sum().item())
                cls_total += int(both.sum().item())

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    cls_acc = cls_correct / max(1, cls_total)
    print(f"  [Detector Val] Precision: {precision:.3f} | Recall: {recall:.3f} | Class Acc: {cls_acc:.3f} ({time.time()-t0:.1f}s)")

    # --- Train FaceEmbedNet ---
    face_ds = FaceIdentityDataset(num_identities=40, samples_per_id=25)
    face_loader = DataLoader(face_ds, batch_size=64, shuffle=True)
    face_model = FaceEmbedNet(embed_dim=EMBED_DIM, num_classes=40).to(device)
    f_opt = torch.optim.AdamW(face_model.parameters(), lr=3e-3, weight_decay=1e-4)

    for epoch in range(1, 16):
        face_model.train()
        f_loss = 0.0
        for fx, fy in face_loader:
            fx, fy = fx.to(device), fy.to(device)
            _, logits = face_model(fx)
            loss = F.cross_entropy(logits, fy)
            f_opt.zero_grad()
            loss.backward()
            f_opt.step()
            f_loss += float(loss.item())
        if epoch in (1, 8, 15):
            print(f"  [FaceEmbed] Epoch {epoch:02d}/15 | Loss: {f_loss / len(face_loader):.4f}")

    # Evaluate face verification (same-ID vs diff-ID cosine similarity)
    face_model.eval()
    same_sims, diff_sims = [], []
    with torch.no_grad():
        for pid in range(20):
            a = torch.from_numpy(render_face_crop(pid, augment=True).transpose(2, 0, 1)).unsqueeze(0).to(device)
            b = torch.from_numpy(render_face_crop(pid, augment=True).transpose(2, 0, 1)).unsqueeze(0).to(device)
            c = torch.from_numpy(render_face_crop(pid + 20, augment=True).transpose(2, 0, 1)).unsqueeze(0).to(device)
            ea, eb, ec = face_model.encode(a), face_model.encode(b), face_model.encode(c)
            same_sims.append(float((ea * eb).sum().item()))
            diff_sims.append(float((ea * ec).sum().item()))
    same_mean = float(np.mean(same_sims))
    diff_mean = float(np.mean(diff_sims))
    print(f"  [FaceEmbed Val] Same-ID Cosine: {same_mean:.3f} | Diff-ID Cosine: {diff_mean:.3f}")

    # --- Save Checkpoints & Cross-Platform Folded Weights ---
    ckpt_dir = root_dir / "ml" / "checkpoints"
    assets_dir = root_dir / "app" / "assets" / "models"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    torch.save(det_model.state_dict(), ckpt_dir / "courtpulse_detector.pt")
    torch.save(face_model.state_dict(), ckpt_dir / "courtpulse_face_embed.pt")

    det_layers = [
        ("det_stage1", *fold_conv_bn(det_model.stage1)),
        ("det_stage2", *fold_conv_bn(det_model.stage2)),
        ("det_stage3", *fold_conv_bn(det_model.stage3)),
        ("det_stage4", *fold_conv_bn(det_model.stage4)),
        ("det_stage5", *fold_conv_bn(det_model.stage5)),
        ("det_head", det_model.head.weight.data.cpu().numpy(), det_model.head.bias.data.cpu().numpy()),
        ("face_c1", *fold_conv_bn(face_model.c1)),
        ("face_c2", *fold_conv_bn(face_model.c2)),
        ("face_c3", *fold_conv_bn(face_model.c3)),
        ("face_fc", face_model.fc.weight.data.cpu().numpy(), face_model.fc.bias.data.cpu().numpy()),
    ]

    layers_meta, raw_bin = pack_weights(det_layers)
    with open(assets_dir / "courtpulse_vision.bin", "wb") as f:
        f.write(raw_bin)

    meta_json = {
        "model": "CourtVisionNet-v1 + FaceEmbedNet-v1",
        "input_size": IMG_SIZE,
        "grid_size": GRID_SIZE,
        "face_size": FACE_SIZE,
        "embed_dim": EMBED_DIM,
        "classes": CLASSES,
        "metrics": {
            "detector_precision": round(precision, 4),
            "detector_recall": round(recall, 4),
            "class_accuracy": round(cls_acc, 4),
            "face_same_id_cosine": round(same_mean, 4),
            "face_diff_id_cosine": round(diff_mean, 4),
        },
        "layers": layers_meta,
    }
    with open(assets_dir / "courtpulse_vision.json", "w") as f:
        json.dump(meta_json, f, indent=2)

    print(f"[CourtPulse ML] Exported folded binary weights ({len(raw_bin) / 1024:.1f} KB) -> {assets_dir}")


if __name__ == "__main__":
    train_and_export(Path(__file__).resolve().parent.parent)
