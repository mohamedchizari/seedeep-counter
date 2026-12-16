#!/usr/bin/env python3
"""Draw, for one entry leg, where its unresolved tracks end (red dots) and the paths of its tracks that were
counted, coloured by movement (TH green, RT magenta, LT blue).
  diag_leg.py DETS CONFIG FRAME.png OUT.jpg LEG [--tracker ByteTrack] [--t1 960]"""
import os, sys, json, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'counter'))
import cv2, numpy as np
import tmc
ap = argparse.ArgumentParser(); ap.add_argument('dets'); ap.add_argument('config'); ap.add_argument('frame'); ap.add_argument('out'); ap.add_argument('leg')
ap.add_argument('--tracker', default='ByteTrack'); ap.add_argument('--t1', type=float, default=960)
a = ap.parse_args(); cfg = json.load(open(a.config)); legs, box = cfg['legs'], cfg.get('box')
by, fps = tmc.read_dets(a.dets); by = {f: d for f, d in by.items() if f < a.t1 * fps}
tr = tmc.track(by, 12) if a.tracker == 'greedy' else tmc.track_lib(by, fps, a.tracker)
tr = tmc.stitch(tr, legs, box, fps)
img = cv2.imread(a.frame)
for k, p in legs.items(): cv2.polylines(img, [np.array(p, np.int32)], True, (255, 255, 0), 1)
cv2.polylines(img, [np.array(box, np.int32)], True, (0, 255, 255), 1)
col = {'TH': (0, 200, 0), 'RT': (255, 0, 255), 'LT': (255, 120, 0), 'UT': (0, 128, 255)}
n = {'unres': 0}
for t in tr:
    if len(t['pts']) < 4: continue
    lg = [s for s, _ in tmc.legs_of(t, legs, box) if s != 'X']
    if not lg or lg[0] != a.leg: continue
    ex = [s for s in lg if s != a.leg]
    if not ex:
        p = t['pts'][-1]; cv2.circle(img, (int(p[1]), int(p[2])), 2, (0, 0, 255), -1); n['unres'] += 1
    else:
        mv = tmc.movement(a.leg, ex[-1]); n[mv] = n.get(mv, 0) + 1
        pts = np.array([[int(p[1]), int(p[2])] for p in t['pts']], np.int32)
        cv2.polylines(img, [pts], False, col[mv], 1)
cv2.imwrite(a.out, img); print(n)
