#!/usr/bin/env python3
"""Stage 1 of a turning-movement count: run the detector over a video once and save every
vehicle and person detection, so the tracking and counting stage can be re-run without it.

Small vehicles seen from high up are too small for EfficientDet-Lite0 at the model's 320 x 320
input when the whole frame is shrunk to fit, so the frame can be cut into overlapping tiles,
each run on its own and the boxes joined back (same group, IoU above 0.5: the higher score is kept).

  tmc_detect.py VIDEO OUT.csv.gz [--tiles 2x2] [--overlap 0.25] [--every 1] [--start S] [--seconds N]
                [--score 0.25] --model PATH [--debug-frames 60,400 --debug-dir DIR]

Output: gzip CSV, one row per detection: frame, t_s, group (vehicle|person), cls, score, x, y, w, h
(full-frame pixels). A header comment line records the settings.
"""
import argparse, csv, gzip, os, sys, time
import cv2, numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mptasks
from mediapipe.tasks.python import vision

VEHICLES = {'car', 'truck', 'bus', 'motorcycle', 'bicycle'}


def tiles_for(w, h, spec, overlap):
    if spec in ('1', '1x1', 'none'):
        return [(0, 0, w, h)]
    nx, ny = (int(v) for v in spec.lower().split('x'))
    tw = int(round(w / (nx - (nx - 1) * overlap))); th = int(round(h / (ny - (ny - 1) * overlap)))
    xs = [int(round(i * (w - tw) / max(nx - 1, 1))) for i in range(nx)]
    ys = [int(round(j * (h - th) / max(ny - 1, 1))) for j in range(ny)]
    return [(x, y, tw, th) for y in ys for x in xs]


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0])); ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih; u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def merge(dets, thr=0.5):
    dets = sorted(dets, key=lambda d: -d['score']); keep = []
    for d in dets:
        if all(not (k['group'] == d['group'] and iou(k['box'], d['box']) > thr) for k in keep):
            keep.append(d)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('out')
    ap.add_argument('--tiles', default='2x2'); ap.add_argument('--overlap', type=float, default=0.25)
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--seconds', type=float, default=0); ap.add_argument('--score', type=float, default=0.25)
    ap.add_argument('--model', required=True)
    ap.add_argument('--debug-frames', default=''); ap.add_argument('--debug-dir', default='')
    a = ap.parse_args()
    opts = vision.ObjectDetectorOptions(base_options=mptasks.BaseOptions(model_asset_path=a.model),
                                        running_mode=vision.RunningMode.IMAGE, score_threshold=a.score, max_results=40)
    det = vision.ObjectDetector.create_from_options(opts)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit('cannot open ' + a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tl = tiles_for(w, h, a.tiles, a.overlap)
    dbg = {int(float(s) * fps) for s in a.debug_frames.split(',') if s}
    if a.start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))
    i = int(a.start * fps); last = int((a.start + a.seconds) * fps) if a.seconds > 0 else None
    t0 = time.time(); n = 0; nd = 0
    tmp = a.out + '.part'
    with gzip.open(tmp, 'wt', newline='') as f:
        f.write('# tmc_detect video=%s fps=%.3f size=%dx%d tiles=%s overlap=%.2f every=%d score=%.2f model=%s\n'
                % (os.path.basename(a.video), fps, w, h, a.tiles, a.overlap, a.every, a.score, os.path.basename(a.model)))
        wr = csv.writer(f); wr.writerow(['frame', 't_s', 'group', 'cls', 'score', 'x', 'y', 'w', 'h'])
        while True:
            if last is not None and i >= last:
                break
            ok, frame = cap.read()
            if not ok:
                break
            if i % a.every:
                i += 1; continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            found = []
            for (x0, y0, tw, th) in tl:
                crop = np.ascontiguousarray(rgb[y0:y0 + th, x0:x0 + tw])
                res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                for d in res.detections:
                    c = d.categories[0].category_name
                    g = 'vehicle' if c in VEHICLES else 'person' if c == 'person' else None
                    if g is None:
                        continue
                    b = d.bounding_box
                    found.append(dict(group=g, cls=c, score=d.categories[0].score,
                                      box=(b.origin_x + x0, b.origin_y + y0, b.width, b.height)))
            found = merge(found)
            for d in found:
                wr.writerow([i, round(i / fps, 3), d['group'], d['cls'], round(d['score'], 3)] + [int(v) for v in d['box']])
            nd += len(found)
            if i in dbg and a.debug_dir:
                os.makedirs(a.debug_dir, exist_ok=True)
                img = frame.copy()
                for (x0, y0, tw, th) in tl:
                    cv2.rectangle(img, (x0, y0), (x0 + tw - 1, y0 + th - 1), (128, 128, 128), 1)
                for d in found:
                    x, y, bw, bh = (int(v) for v in d['box'])
                    col = (0, 200, 255) if d['group'] == 'vehicle' else (255, 80, 0)
                    cv2.rectangle(img, (x, y), (x + bw, y + bh), col, 1)
                cv2.imwrite(os.path.join(a.debug_dir, 'det_%s_f%d.jpg' % (a.tiles, i)), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                print('debug frame %d: %d vehicles, %d people' % (i, sum(d['group'] == 'vehicle' for d in found), sum(d['group'] == 'person' for d in found)), flush=True)
            n += 1; i += 1
            if n % 1000 == 0:
                el = time.time() - t0
                print('  frame %d (%.0f s of video), %d detections, %.1f ms a frame' % (i, i / fps, nd, el * 1000 / n), flush=True)
    os.replace(tmp, a.out)
    print('done: %d frames looked at, %d detections, %.0f s, tiles %d -> %s' % (n, nd, time.time() - t0, len(tl), a.out))


if __name__ == '__main__':
    main()
