#!/usr/bin/env python3
"""Stage 1 (motion route): find moving vehicles by background subtraction, for fixed cameras where
the detector misses small vehicles seen from high up (NGSIM Peachtree camera 1: EfficientDet-Lite0
found 3 of about 20 vehicles in a frame). No model, no licence beyond OpenCV's.

Writes the same gzip CSV as tmc_detect.py (frame, t_s, group, cls, score, x, y, w, h), cls 'blob'.

  tmc_motion.py VIDEO OUT.csv.gz --config CONFIG.json [--every 1] [--start S] [--seconds N]
                [--debug-frames 60,400 --debug-dir DIR]

CONFIG.json keys used here: "road" (polygon, full-frame pixels: only motion inside it counts),
"min_area" and "max_area" (blob area in pixels, defaults 60 and 4000), "var_threshold" (MOG2,
default 25), "history" (MOG2 frames, default 300), "warmup_s" (seconds of video the background is
learnt from before counting starts, default 20).
"""
import argparse, csv, gzip, json, os, sys, time
import cv2, numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('out'); ap.add_argument('--config', required=True)
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--seconds', type=float, default=0)
    ap.add_argument('--debug-frames', default=''); ap.add_argument('--debug-dir', default='')
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit('cannot open ' + a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.array(cfg['road'], np.int32)], 255)
    bg = cv2.createBackgroundSubtractorMOG2(history=int(cfg.get('history', 300)),
                                            varThreshold=float(cfg.get('var_threshold', 25)), detectShadows=True)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)); k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    amin, amax = cfg.get('min_area', 60), cfg.get('max_area', 4000)
    dbg = {int(float(s) * fps) for s in a.debug_frames.split(',') if s}
    warm = int(cfg.get('warmup_s', 20) * fps)          # frames to learn the background before the start
    s0 = max(0, int(a.start * fps) - warm)
    if s0 == 0 and warm:                                 # at the very start there is nothing before it to learn from:
        for _ in range(warm):                            # learn from the first warmup_s seconds, then go back to frame 0
            ok, fr0 = cap.read()
            if not ok: break
            bg.apply(fr0)
        cap.release(); cap = cv2.VideoCapture(a.video)
    if s0: cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
    i = s0; first = int(a.start * fps); last = int((a.start + a.seconds) * fps) if a.seconds > 0 else None
    t0 = time.time(); n = nd = 0; tmp = a.out + '.part'
    with gzip.open(tmp, 'wt', newline='') as f:
        f.write('# tmc_motion video=%s fps=%.3f size=%dx%d every=%d config=%s\n'
                % (os.path.basename(a.video), fps, w, h, a.every, json.dumps(cfg, separators=(',', ':'))))
        wr = csv.writer(f); wr.writerow(['frame', 't_s', 'group', 'cls', 'score', 'x', 'y', 'w', 'h'])
        while True:
            if last is not None and i >= last: break
            ok, frame = cap.read()
            if not ok: break
            fg = bg.apply(frame)
            if i < first or i % a.every:
                i += 1; continue
            fg = np.where(fg == 255, 255, 0).astype(np.uint8)          # drop shadows (127)
            fg = cv2.bitwise_and(fg, mask)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k3)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k5, iterations=2)
            nlab, lab, stats, cent = cv2.connectedComponentsWithStats(fg, connectivity=8)
            found = []
            for j in range(1, nlab):
                x, y, bw, bh, area = stats[j]
                if amin <= area <= amax and bw >= 4 and bh >= 4:
                    found.append((int(x), int(y), int(bw), int(bh), int(area)))
            for (x, y, bw, bh, area) in found:
                wr.writerow([i, round(i / fps, 3), 'vehicle', 'blob', round(min(1.0, area / 400.0), 3), x, y, bw, bh])
            nd += len(found)
            if i in dbg and a.debug_dir:
                os.makedirs(a.debug_dir, exist_ok=True)
                img = frame.copy()
                cv2.polylines(img, [np.array(cfg['road'], np.int32)], True, (128, 128, 128), 1)
                for (x, y, bw, bh, area) in found:
                    cv2.rectangle(img, (x, y), (x + bw, y + bh), (0, 200, 255), 1)
                cv2.imwrite(os.path.join(a.debug_dir, 'motion_f%d.jpg' % i), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                cv2.imwrite(os.path.join(a.debug_dir, 'motion_mask_f%d.png' % i), fg)
                print('debug frame %d: %d blobs' % (i, len(found)), flush=True)
            n += 1; i += 1
            if n % 2000 == 0:
                print('  frame %d (%.0f s), %d blobs, %.1f ms a frame' % (i, i / fps, nd, (time.time() - t0) * 1000 / n), flush=True)
    os.replace(tmp, a.out)
    print('done: %d frames, %d blobs, %.0f s -> %s' % (n, nd, time.time() - t0, a.out))


if __name__ == '__main__':
    main()
