#!/usr/bin/env python3
"""Where vehicles are seen: detection centres from a stage-1 file over a frame, with a 40-px grid and
labels, to draw leg and box polygons by. Optional: overlay a config's polygons.
  det_heatmap.py DETS FRAME.png OUT.jpg [--config CONFIG.json] [--max-frames 3000]"""
import argparse, csv, gzip, json
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('dets'); ap.add_argument('frame'); ap.add_argument('out')
ap.add_argument('--config'); ap.add_argument('--max-frames', type=int, default=3000)
a = ap.parse_args()
img = cv2.imread(a.frame); h, w = img.shape[:2]; heat = np.zeros((h, w), np.float32)
with gzip.open(a.dets, 'rt') as f:
    f.readline()
    for r in csv.DictReader(f):
        if r['group'] != 'vehicle' or int(r['frame']) > a.max_frames: continue
        cx = int(float(r['x']) + float(r['w']) / 2); cy = int(float(r['y']) + float(r['h']) / 2)
        if 0 <= cx < w and 0 <= cy < h: heat[cy, cx] += 1
heat = cv2.GaussianBlur(heat, (0, 0), 3); heat = np.clip(heat / (np.percentile(heat[heat > 0], 95) + 1e-6), 0, 1)
col = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
mask = (heat > 0.05)[..., None]
img = np.where(mask, (0.45 * img + 0.55 * col).astype(np.uint8), img)
for x in range(0, w, 40):
    cv2.line(img, (x, 0), (x, h), (255, 255, 255), 1); cv2.putText(img, str(x), (x + 1, 10), cv2.FONT_HERSHEY_PLAIN, 0.7, (255, 255, 255), 1)
for y in range(0, h, 40):
    cv2.line(img, (0, y), (w, y), (255, 255, 255), 1); cv2.putText(img, str(y), (1, y + 10), cv2.FONT_HERSHEY_PLAIN, 0.7, (255, 255, 255), 1)
if a.config:
    cfg = json.load(open(a.config))
    for k, p in cfg.get('legs', {}).items():
        cv2.polylines(img, [np.array(p, np.int32)], True, (0, 255, 0), 2); cv2.putText(img, k, tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if cfg.get('box'): cv2.polylines(img, [np.array(cfg['box'], np.int32)], True, (0, 255, 255), 2)
    for oc in cfg.get('occluders', []): cv2.polylines(img, [np.array(oc['poly'], np.int32)], True, (255, 0, 255), 1)
cv2.imwrite(a.out, img)
