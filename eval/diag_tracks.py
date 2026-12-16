#!/usr/bin/env python3
"""Diagnose where single-leg tracks end: draws, for each track that touched one leg only, its last
point (red) and its first point (green) on a frame, and prints a 40-px grid of end points per leg.
  diag_tracks.py DETS CONFIG FRAME.png OUT.jpg [--t1 900]"""
import os, sys, json, collections, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'counter'))
import cv2, numpy as np
import tmc

ap = argparse.ArgumentParser(); ap.add_argument('dets'); ap.add_argument('config'); ap.add_argument('frame'); ap.add_argument('out')
ap.add_argument('--t1', type=float, default=900); ap.add_argument('--no-stitch', action='store_true')
a = ap.parse_args()
cfg = json.load(open(a.config)); by, fps = tmc.read_dets(a.dets)
by = {f: d for f, d in by.items() if f < a.t1 * fps}
tr = tmc.track(by, int(cfg.get('max_gap_frames', 12)))
if not a.no_stitch: tr = tmc.stitch(tr, cfg["legs"], cfg.get("box"), fps)
img = cv2.imread(a.frame)
for k, p in cfg['legs'].items():
    cv2.polylines(img, [np.array(p, np.int32)], True, (255, 255, 0), 1)
    cv2.putText(img, k, tuple(p[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
cv2.polylines(img, [np.array(cfg['box'], np.int32)], True, (0, 255, 255), 1)
ends = collections.Counter(); lens = collections.Counter()
for t in tr:
    if len(t['pts']) < int(cfg.get('min_hits', 4)): continue
    seq = [s for s, _ in tmc.legs_of(t, cfg['legs'], cfg.get('box')) if s != 'X']
    if len(set(seq)) >= 2: continue
    if not seq: continue
    x, y = int(t['pts'][-1][1]), int(t['pts'][-1][2])
    cv2.circle(img, (x, y), 1, (0, 0, 255), -1)
    x0, y0 = int(t['pts'][0][1]), int(t['pts'][0][2]); cv2.circle(img, (x0, y0), 1, (0, 255, 0), -1)
    ends[(seq[0], x // 40 * 40, y // 40 * 40)] += 1; lens[seq[0]] += len(t['pts'])
cv2.imwrite(a.out, img)
for leg in 'NESW':
    top = sorted(((v, k[1], k[2]) for k, v in ends.items() if k[0] == leg), reverse=True)[:6]
    print(leg, 'single-leg tracks end most at (x,y,count):', [(x, y, v) for v, x, y in top])
