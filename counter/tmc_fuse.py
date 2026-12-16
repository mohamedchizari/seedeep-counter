#!/usr/bin/env python3
"""Stage 1, fused: detector boxes (tmc_detect_rfdetr.py) plus the motion blobs (tmc_motion.py) that no
detector vehicle box explains. The detector keeps stopped cars and splits close ones; the motion route sees
vehicles the detector misses from straight above. A blob is added only if no detector vehicle box of that
frame overlaps it (IoU at or above IOU) and its centre lies in no detector box.

  tmc_fuse.py DETECTOR.csv.gz MOTION.csv.gz OUT.csv.gz [--iou 0.1]
"""
import argparse, csv, gzip, collections, os

def load(p):
    by = collections.defaultdict(list); head = ''
    with gzip.open(p, 'rt') as f:
        head = f.readline().strip()
        for r in csv.DictReader(f):
            by[int(r['frame'])].append(r)
    return by, head

def box(r): return (float(r['x']), float(r['y']), float(r['w']), float(r['h']))

def iou(a, b):
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    u = a[2] * a[3] + b[2] * b[3] - iw * ih
    return iw * ih / u if u > 0 else 0.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('det'); ap.add_argument('motion'); ap.add_argument('out'); ap.add_argument('--iou', type=float, default=0.1)
    a = ap.parse_args()
    D, hd = load(a.det); M, hm = load(a.motion)
    fps = next((t[4:] for t in hd.split() if t.startswith('fps=')), '10.000')
    fm = next((t[4:] for t in hm.split() if t.startswith('fps=')), fps)
    if abs(float(fm) - float(fps)) > 1e-3:
        raise SystemExit('the two files have different frame rates (%s and %s)' % (fps, fm))
    nd = nm = na = 0
    tmp = a.out + '.part'
    with gzip.open(tmp, 'wt', newline='') as f:
        f.write('# tmc_fuse fps=%s det=[%s] motion=[%s] iou=%.2f\n' % (fps, hd.lstrip('# ')[:200], hm.lstrip('# ')[:120], a.iou))
        w = csv.writer(f); w.writerow(['frame', 't_s', 'group', 'cls', 'score', 'x', 'y', 'w', 'h'])
        for fr in sorted(set(D) | set(M)):
            dv = [r for r in D.get(fr, []) if r['group'] == 'vehicle']
            for r in D.get(fr, []):
                w.writerow([r[k] for k in ('frame', 't_s', 'group', 'cls', 'score', 'x', 'y', 'w', 'h')]); nd += 1
            db = [box(r) for r in dv]
            for r in M.get(fr, []):
                nm += 1; b = box(r); cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                if any(iou(b, d) >= a.iou or (d[0] <= cx <= d[0] + d[2] and d[1] <= cy <= d[1] + d[3]) for d in db): continue
                w.writerow([r['frame'], r['t_s'], 'vehicle', 'blob', r['score'], r['x'], r['y'], r['w'], r['h']]); na += 1
    os.replace(tmp, a.out)
    print('detector rows %d, motion blobs %d, blobs added %d -> %s' % (nd, nm, na, a.out))


if __name__ == '__main__':
    main()
