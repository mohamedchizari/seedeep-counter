#!/usr/bin/env python3
"""Stage 1, detector route with RF-DETR. The sizes offered (nano, small, medium, large) are the ones
rfdetr releases under the Apache License 2.0; its Atto, Femto, Pico, XL and 2XL models carry the
PML 1.0 licence and are not offered. The package downloads a size's weights the first time it is
used. On the NGSIM Peachtree frame where EfficientDet-Lite0 found 3 of about 20 vehicles, RF-DETR
Nano made 22 vehicle detections on the whole frame (not checked one by one).

Writes the same gzip CSV as tmc_detect.py: frame, t_s, group, cls, score, x, y, w, h.

  tmc_detect_rfdetr.py VIDEO OUT.csv.gz [--size nano|small|medium|large] [--threshold 0.3] [--every 1] [--start S] [--seconds N]
"""
import argparse, csv, gzip, os, sys, time
import cv2
from PIL import Image
import rfdetr
from rfdetr.utilities.class_names import COCO_CLASSES

VEH = {'car', 'truck', 'bus', 'motorcycle', 'bicycle'}
SIZES = {'nano': 'RFDETRNano', 'small': 'RFDETRSmall', 'medium': 'RFDETRMedium', 'large': 'RFDETRLarge'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('video'); ap.add_argument('out')
    ap.add_argument('--size', default='nano', choices=sorted(SIZES)); ap.add_argument('--threshold', type=float, default=0.3)
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--start', type=float, default=0); ap.add_argument('--seconds', type=float, default=0)
    a = ap.parse_args()
    model = getattr(rfdetr, SIZES[a.size])()
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened(): sys.exit('cannot open ' + a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if a.start > 0: cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))
    i = int(a.start * fps); last = int((a.start + a.seconds) * fps) if a.seconds > 0 else None
    t0 = time.time(); n = nd = 0; tmp = a.out + '.part'
    with gzip.open(tmp, 'wt', newline='') as f:
        f.write('# tmc_detect_rfdetr video=%s fps=%.3f size=%dx%d model=RF-DETR-%s threshold=%.2f every=%d\n'
                % (os.path.basename(a.video), fps, w, h, a.size, a.threshold, a.every))
        wr = csv.writer(f); wr.writerow(['frame', 't_s', 'group', 'cls', 'score', 'x', 'y', 'w', 'h'])
        while True:
            if last is not None and i >= last: break
            ok, frame = cap.read()
            if not ok: break
            if i % a.every: i += 1; continue
            d = model.predict(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), threshold=a.threshold)
            for (x1, y1, x2, y2), c, s in zip(d.xyxy, d.class_id, d.confidence):
                name = COCO_CLASSES.get(int(c))
                if name is None: continue
                g = 'vehicle' if name in VEH else 'person' if name == 'person' else None
                if g is None: continue
                wr.writerow([i, round(i / fps, 3), g, name, round(float(s), 3), int(x1), int(y1), int(x2 - x1), int(y2 - y1)]); nd += 1
            n += 1; i += 1
            if n % 1000 == 0:
                print('  frame %d (%.0f s), %d detections, %.0f ms a frame' % (i, i / fps, nd, (time.time() - t0) * 1000 / n), flush=True)
    os.replace(tmp, a.out)
    print('done: %d frames, %d detections, %.0f s -> %s' % (n, nd, time.time() - t0, a.out))


if __name__ == '__main__':
    main()
