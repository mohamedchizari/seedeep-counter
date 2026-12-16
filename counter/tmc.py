#!/usr/bin/env python3
"""Stage 2 of a turning-movement count: track the vehicles found by stage 1 (tmc_detect_rfdetr.py,
tmc_motion.py, tmc_fuse.py or tmc_detect.py), find where each one entered and left the intersection,
and count left / through / right turns per approach in 15-minute bins (the U-turn columns stay at 0).

  tmc.py DETECTIONS.csv.gz CONFIG.json OUT_DIR [--start-clock HH:MM:SS] [--bin-minutes 15]
         [--t0 SECONDS] [--t1 SECONDS] [--tracker greedy|auto|ByteTrack|OCSORT|CBIoU|SORT]
         [--infer] [--turn-infer] [--no-stitch]

DETECTIONS.csv.gz: a stage-1 file. Its first line is a comment holding "fps=<frames a second>" (the
first such value on the line is used; 10 if there is none), then the columns frame, t_s, group, cls,
score, x, y, w, h. Only rows of group "vehicle" are used.

CONFIG.json, in full-frame pixels: "legs" {"N","E","S","W"}: one polygon per leg of the intersection,
each covering that leg's road just outside the intersection; "box": the intersection itself;
"occluders" (optional): a list of {"poly", "exit", "from"}: a vehicle from a leg listed in "from"
(every leg if "from" is absent) that is lost inside "poly" is taken to have left by the leg "exit";
"max_gap_frames" (greedy tracker, default 12), "min_hits" (shortest track counted, default 4),
"min_leg_points" (points in a row inside a leg for a visit to count, default 1).

A vehicle's approach is the first leg its centre is seen in, its exit the last other leg. The movement
follows from the two: entering from the north leg and leaving by the west leg is a right turn, by the
south leg through, by the east leg a left turn. A vehicle that leaves by the leg it came in by is not
counted as a U-turn: it goes to unresolved.csv with the other tracks that touched one leg. Which way a vehicle
turns does not depend on the side of the road traffic keeps to. Approach names follow the direction of
travel (from the north leg = SB). The legs are compass directions: north is set by whoever draws them.

Writes movements.csv (one row per counted vehicle), unresolved.csv (tracks that touched one leg
only), tmc.csv (bin x approach x movement), tmc.xlsx (the usual layout, if openpyxl is present),
and summary.json.
"""
import argparse, csv, gzip, json, math, os, collections, datetime as dt

ORDER = ['N', 'E', 'S', 'W']
APPROACH = {'N': 'SB', 'E': 'WB', 'S': 'NB', 'W': 'EB'}
MOVES = ['LT', 'TH', 'RT', 'UT']


def inside(pt, poly):
    x, y = pt; c = False; n = len(poly)
    for k in range(n):
        x1, y1 = poly[k]; x2, y2 = poly[(k + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            c = not c
    return c


def movement(entry, exit_):
    d = (ORDER.index(exit_) - ORDER.index(entry)) % 4
    return {0: 'UT', 1: 'LT', 2: 'TH', 3: 'RT'}[d]


def centroid(poly):
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def poly_dist(pt, poly):
    if inside(pt, poly): return 0.0
    x, y = pt; best = 1e18; n = len(poly)
    for k in range(n):
        (x1, y1), (x2, y2) = poly[k], poly[(k + 1) % n]
        dx, dy = x2 - x1, y2 - y1; L = dx * dx + dy * dy or 1e-12
        u = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L))
        best = min(best, math.hypot(x - (x1 + u * dx), y - (y1 + u * dy)))
    return best


def infer_leg(t, legs, box, at_end, exclude, min_px=8.0, k=10, near_px=40.0, w_near=1.0):
    """The leg a vehicle was heading to (at_end) or came from (not at_end), for a vehicle lost under a
    tree or a sign: score = cosine between its motion in the box and the leg's direction from the box
    centre, plus up to w_near for how close the point where it was lost (or first seen) is to the leg.
    None when it hardly moved or no leg scores above 0.5."""
    pts = t['pts']
    seg = pts[-k:] if at_end else pts[:k]
    hx, hy = seg[-1][1] - seg[0][1], seg[-1][2] - seg[0][2]
    if math.hypot(hx, hy) < min_px: return None
    if not at_end: hx, hy = -hx, -hy
    px, py = (seg[-1][1], seg[-1][2]) if at_end else (seg[0][1], seg[0][2])
    cx, cy = centroid(box)
    best = None
    for k_, p in legs.items():
        if k_ in exclude: continue
        lx, ly = centroid(p); lx -= cx; ly -= cy; n = math.hypot(lx, ly) or 1
        c = (hx * lx + hy * ly) / (n * math.hypot(hx, hy))
        if c <= 0: continue
        s = c + w_near * max(0.0, 1.0 - poly_dist((px, py), p) / near_px)
        if best is None or s > best[0]: best = (s, k_)
    return best[1] if best and best[0] > 0.5 else None


def turn_of(t, k=10, min_px=8.0, th_deg=35.0):
    """'TH', 'LT' or 'RT' from the change between a track's first and last headings (image y points down;
    the image is a rotation of the map, so a clockwise turn on screen is a right turn). None if too short."""
    pts = t['pts']
    if len(pts) < 2 * k: return None
    a, b = pts[:k], pts[-k:]
    ix, iy = a[-1][1] - a[0][1], a[-1][2] - a[0][2]; ox, oy = b[-1][1] - b[0][1], b[-1][2] - b[0][2]
    if math.hypot(ix, iy) < min_px or math.hypot(ox, oy) < min_px: return None
    ang = math.degrees(math.atan2(ix * oy - iy * ox, ix * ox + iy * oy))
    if abs(ang) < th_deg: return 'TH'
    return 'RT' if ang > 0 else 'LT'


def leg_for(entry=None, exit_=None, mv='TH'):
    d = {'TH': 2, 'LT': 1, 'RT': 3, 'UT': 0}[mv]
    if entry is not None: return ORDER[(ORDER.index(entry) + d) % 4]
    return ORDER[(ORDER.index(exit_) - d) % 4]


def heads_to(t, leg_poly, at_end=True, k=10):
    """Cosine between the track's motion at its end (or start, reversed) and the direction to a leg's centre."""
    pts = t['pts']; seg = pts[-k:] if at_end else pts[:k]
    hx, hy = seg[-1][1] - seg[0][1], seg[-1][2] - seg[0][2]
    px, py = (seg[-1][1], seg[-1][2]) if at_end else (seg[0][1], seg[0][2])
    if not at_end: hx, hy = -hx, -hy
    lx, ly = centroid(leg_poly); lx -= px; ly -= py
    n = math.hypot(hx, hy) * math.hypot(lx, ly)
    return (hx * lx + hy * ly) / n if n else -1.0


def read_dets(path):
    by = collections.defaultdict(list); fps = None
    with gzip.open(path, 'rt') as f:
        head = f.readline()
        for tok in head.split():
            if tok.startswith('fps=') and fps is None: fps = float(tok[4:])
        for r in csv.DictReader(f):
            if r['group'] != 'vehicle': continue
            x, y, w, h = (float(r[k]) for k in ('x', 'y', 'w', 'h'))
            by[int(r['frame'])].append(dict(cx=x + w / 2, cy=y + h / 2, w=w, h=h, cls=r['cls'], score=float(r['score'])))
    return by, fps or 10.0


def track(by, max_gap, gate_min=14.0):
    tracks, live, nid = [], [], 0
    for fr in sorted(by):
        dets = by[fr]
        cand = []
        for ti, t in enumerate(live):
            gap = fr - t['last_f']
            px = t['pts'][-1][1] + t['vx'] * gap; py = t['pts'][-1][2] + t['vy'] * gap
            diag = math.hypot(t['pts'][-1][3], t['pts'][-1][4])
            gate = max(gate_min, 0.8 * diag) + 2.0 * gap
            for di, d in enumerate(dets):
                dist = math.hypot(d['cx'] - px, d['cy'] - py)
                if dist <= gate:
                    cand.append((dist, ti, di))
        cand.sort(); used_t, used_d = set(), set()
        for dist, ti, di in cand:
            if ti in used_t or di in used_d: continue
            used_t.add(ti); used_d.add(di)
            t, d = live[ti], dets[di]
            gap = fr - t['last_f']
            vx = (d['cx'] - t['pts'][-1][1]) / gap; vy = (d['cy'] - t['pts'][-1][2]) / gap
            a = 0.5 if len(t['pts']) > 1 else 1.0
            t['vx'] = (1 - a) * t['vx'] + a * vx; t['vy'] = (1 - a) * t['vy'] + a * vy
            t['pts'].append((fr, d['cx'], d['cy'], d['w'], d['h'])); t['last_f'] = fr; t['cls'][d['cls']] += 1
        for di, d in enumerate(dets):
            if di in used_d: continue
            nid += 1
            live.append(dict(id=nid, pts=[(fr, d['cx'], d['cy'], d['w'], d['h'])], last_f=fr, vx=0.0, vy=0.0,
                             cls=collections.Counter([d['cls']])))
        keep = []
        for t in live:
            (keep if fr - t['last_f'] <= max_gap else tracks).append(t)
        live = keep
    return tracks + live


def track_lib(by, fps, name, thr=0.3):
    """Tracking by the Apache-2.0 'trackers' package (Roboflow): ByteTrack, OC-SORT, C-BIoU or SORT, one update
    per video frame, empty frames included. Returns tracks in the same shape as track()."""
    import numpy as np, supervision as sv, trackers as T
    cls_map = {'ByteTrack': T.ByteTrackTracker, 'OCSORT': T.OCSORTTracker, 'CBIoU': T.CBIoUTracker, 'SORT': T.SORTTracker}
    kw = dict(lost_track_buffer=int(3 * fps), frame_rate=fps)
    if name == 'ByteTrack':
        kw.update(track_activation_threshold=thr, high_conf_det_threshold=0.5, minimum_iou_threshold=0.1, minimum_consecutive_frames=2)
    tr = cls_map[name](**kw)
    out = {}
    if not by: return []
    for fr in range(min(by), max(by) + 1):
        dets = by.get(fr, [])
        if dets:
            xyxy = np.array([[d['cx'] - d['w'] / 2, d['cy'] - d['h'] / 2, d['cx'] + d['w'] / 2, d['cy'] + d['h'] / 2] for d in dets], dtype=float)
            D = sv.Detections(xyxy=xyxy, confidence=np.array([d['score'] for d in dets], dtype=float),
                              class_id=np.zeros(len(dets), dtype=int), data={'cls': np.array([d['cls'] for d in dets])})
        else:
            D = sv.Detections.empty()
        R = tr.update(D, timestamp=fr / fps)
        if R.tracker_id is None: continue
        for k in range(len(R)):
            tid = int(R.tracker_id[k])
            if tid < 0: continue
            x1, y1, x2, y2 = (float(v) for v in R.xyxy[k])
            c = str(R.data['cls'][k]) if 'cls' in R.data else 'vehicle'
            t = out.get(tid)
            if t is None:
                out[tid] = t = dict(id=tid, pts=[], last_f=fr, vx=0.0, vy=0.0, cls=collections.Counter())
            t['pts'].append((fr, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)); t['last_f'] = fr; t['cls'][c] += 1
    return list(out.values())


def legs_of(t, legs, box, min_pts=1):
    """The legs (and 'X' for the box) a track's centre passed through, in order, each with the frame it
    entered; a leg visit counts only when at least min_pts points in a row fall inside it (a box that
    clips a lane's edge for a frame or two is not a visit)."""
    runs = []
    for (fr, x, y, w, h) in t['pts']:
        where = next((k for k, p in legs.items() if inside((x, y), p)), None)
        if where is None and box is not None and inside((x, y), box): where = 'X'
        if runs and runs[-1][0] == where: runs[-1][2] += 1
        else: runs.append([where, fr, 1])
    seq = []
    for where, fr, n in runs:
        if where is None or (where != 'X' and n < min_pts): continue
        if not seq or seq[-1][0] != where: seq.append((where, fr))
    return seq


def _vel(pts, k=6):
    a, b = pts[max(0, len(pts) - k)], pts[-1]
    g = b[0] - a[0]
    return ((b[1] - a[1]) / g, (b[2] - a[2]) / g) if g > 0 else (0.0, 0.0)


def stitch(tracks, legs, box, fps=10.0, move_gap_s=5.0, move_dist=30.0, stop_gap_s=120.0, stop_dist=14.0):
    """Join a track that ends before reaching a second leg to a later one that starts where it would be:
    for a moving vehicle (lost under a tree or a sign), where its last speed would carry it within
    move_gap_s seconds; for a stopped one (taken into the background at a red light), within stop_dist
    pixels of where it stopped, within stop_gap_s seconds. A later track that already has two legs of
    its own is never joined to another."""
    tracks = sorted(tracks, key=lambda t: t['pts'][0][0])
    starts = collections.defaultdict(list)
    for t in tracks: starts[t['pts'][0][0]].append(t)
    def nlegs(t):
        return len({s for s, _ in legs_of(t, legs, box) if s != 'X'})
    done = {id(t): nlegs(t) >= 2 for t in tracks}
    absorbed = set(); mg, sg = int(move_gap_s * fps), int(stop_gap_s * fps)
    for t in tracks:
        if id(t) in absorbed: continue
        for _ in range(6):
            if nlegs(t) >= 2: break
            f_end, x, y = t['pts'][-1][0], t['pts'][-1][1], t['pts'][-1][2]
            vx, vy = _vel(t['pts']); sp = math.hypot(vx, vy); best = None
            for f in range(f_end + 1, f_end + max(mg, sg) + 1):
                g = f - f_end
                for u in starts.get(f, []):
                    if id(u) in absorbed or u is t or done[id(u)]: continue
                    ux, uy = u['pts'][0][1], u['pts'][0][2]
                    if sp > 0.5 and g <= mg:
                        d = math.hypot(ux - (x + vx * g), uy - (y + vy * g))
                        if d > move_dist + 0.2 * sp * g: continue
                        if len(u['pts']) >= 4:
                            wx, wy = _vel(u['pts'][:4], 4)
                            if wx * vx + wy * vy <= 0: continue
                    elif sp <= 0.5 and g <= sg:
                        d = math.hypot(ux - x, uy - y)
                        if d > stop_dist: continue
                    else:
                        continue
                    if best is None or d < best[0]: best = (d, u)
                if best and g >= 3: break
            if not best: break
            u = best[1]; absorbed.add(id(u))
            t['pts'] += u['pts']; t['cls'] += u['cls']
    return [t for t in tracks if id(t) not in absorbed]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dets'); ap.add_argument('config'); ap.add_argument('out')
    ap.add_argument('--start-clock', default='00:00:00'); ap.add_argument('--bin-minutes', type=float, default=15)
    ap.add_argument('--t0', type=float, default=0); ap.add_argument('--t1', type=float, default=1e12)
    ap.add_argument('--no-stitch', action='store_true'); ap.add_argument('--tracker', default='greedy', choices=['auto', 'greedy', 'ByteTrack', 'OCSORT', 'CBIoU', 'SORT']); ap.add_argument('--turn-infer', action='store_true', help='with --infer: take the missing leg from the turn between first and last heading'); ap.add_argument('--infer', action='store_true', help='guess the missing leg of a vehicle lost in the box, or first seen in it, from its heading')
    a = ap.parse_args()
    cfg = json.load(open(a.config)); legs = cfg['legs']; box = cfg.get('box')
    by, fps = read_dets(a.dets)
    by = {f: d for f, d in by.items() if a.t0 * fps <= f < a.t1 * fps}
    tracker = a.tracker
    if tracker == 'auto':                     # vehicle rows inside --t0/--t1: mostly detector boxes -> ByteTrack, mostly motion blobs -> greedy (set on the development sites)
        n_all = sum(len(d) for d in by.values()); n_blob = sum(1 for d in by.values() for x in d if x['cls'] == 'blob')
        tracker = 'ByteTrack' if n_all and (n_all - n_blob) / n_all >= 0.5 else 'greedy'
        print('auto tracker: %s (detector share %.2f)' % (tracker, (n_all - n_blob) / n_all if n_all else 0))
    tracks = track(by, int(cfg.get('max_gap_frames', 12))) if tracker == 'greedy' else track_lib(by, fps, tracker)
    n_raw = len(tracks)
    if not a.no_stitch:
        tracks = stitch(tracks, legs, box, fps)
    os.makedirs(a.out, exist_ok=True)
    moves, unres = [], []
    h0, m0, s0 = (int(v) for v in a.start_clock.split(':'))
    for t in tracks:
        if len(t['pts']) < int(cfg.get('min_hits', 4)): continue
        seq = legs_of(t, legs, box, int(cfg.get('min_leg_points', 1)))
        lg = [(s, f) for s, f in seq if s != 'X']
        if not lg: continue
        entry, f_in = lg[0]
        exits = [(s, f) for s, f in lg if s != entry]
        cls = t['cls'].most_common(1)[0][0]
        inferred = ''
        if not exits:                                            # lost under a marked occluder: it left by the leg behind it
            lx, ly = t['pts'][-1][1], t['pts'][-1][2]
            for oc in cfg.get('occluders', []):
                if entry in oc.get('from', ORDER) and oc['exit'] != entry and inside((lx, ly), oc['poly']):
                    exits = [(oc['exit'], t['pts'][-1][0])]; inferred = 'occluder'; break
        if not exits and a.infer and box is not None:
            inbox = [f for s, f in seq if s == 'X']
            if inbox and inbox[-1] > f_in:                       # went into the box after its leg, then was lost
                mv_ = turn_of(t) if a.turn_infer else None
                guess = leg_for(entry=entry, mv=mv_) if mv_ else None
                if guess is None or guess not in legs or heads_to(t, legs[guess], True) < 0.3:
                    guess = infer_leg(t, legs, box, True, {entry})
                if guess: exits = [(guess, t['pts'][-1][0])]; inferred = 'exit'
            elif inbox and inbox[0] < f_in:                      # first seen in the box, then left by this leg
                mv_ = turn_of(t) if a.turn_infer else None
                guess = leg_for(exit_=entry, mv=mv_) if mv_ else None
                if guess is None or guess not in legs or heads_to(t, legs[guess], False) < 0.3:
                    guess = infer_leg(t, legs, box, False, {entry})
                if guess:
                    exits = [(entry, f_in)]; entry = guess; inferred = 'entry'
        if not exits:
            unres.append(dict(track=t['id'], leg=entry, t_s=round(f_in / fps, 1), n=len(t['pts'])))
            continue
        exit_, f_out = exits[-1]
        # time stamp: when the vehicle left its approach (first point after its last point in the approach leg)
        own = [f for s, f in seq if s == entry]
        if own:
            f_stamp = next((f for s, f in seq if f > max(own)), f_out)
        else:
            f_stamp = t['pts'][0][0]
        tt = f_stamp / fps
        clock = (dt.datetime(2000, 1, 1, h0, m0, s0) + dt.timedelta(seconds=tt)).strftime('%H:%M:%S')
        moves.append(dict(track=t['id'], t_s=round(tt, 1), clock=clock, entry_leg=entry, exit_leg=exit_,
                          approach=APPROACH[entry], movement=movement(entry, exit_),
                          cls=cls, n=len(t['pts']), inferred=inferred))
    moves.sort(key=lambda m: m['t_s'])
    with open(os.path.join(a.out, 'movements.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(moves[0].keys()) if moves else ['track']); w.writeheader(); w.writerows(moves)
    with open(os.path.join(a.out, 'unresolved.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['track', 'leg', 't_s', 'n']); w.writeheader(); w.writerows(unres)
    binsec = a.bin_minutes * 60
    tab = collections.Counter((int(m['t_s'] // binsec), m['approach'], m['movement']) for m in moves)
    cols = [(ap_, mv) for ap_ in ('SB', 'WB', 'NB', 'EB') for mv in MOVES]
    with open(os.path.join(a.out, 'tmc.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['bin_start'] + ['%s_%s' % c for c in cols] + ['total'])
        for b in sorted({k[0] for k in tab}):
            st = (dt.datetime(2000, 1, 1, h0, m0, s0) + dt.timedelta(seconds=b * binsec)).strftime('%H:%M')
            vals = [tab[(b,) + c] for c in cols]
            w.writerow([st] + vals + [sum(vals)])
    try:
        import openpyxl
        wb = openpyxl.Workbook(); ws = wb.active; ws.title = 'TMC'
        ws.append(['Interval'] + [c[0] for c in cols] + ['Total'])
        ws.append([''] + [c[1] for c in cols] + [''])
        for b in sorted({k[0] for k in tab}):
            st = (dt.datetime(2000, 1, 1, h0, m0, s0) + dt.timedelta(seconds=b * binsec)).strftime('%H:%M')
            vals = [tab[(b,) + c] for c in cols]; ws.append([st] + vals + [sum(vals)])
        wb.save(os.path.join(a.out, 'tmc.xlsx'))
    except ImportError:
        pass
    summ = dict(tracks_raw=n_raw, tracks=len(tracks), counted=len(moves), unresolved=len(unres), fps=fps,
                by_movement=dict(collections.Counter('%s-%s' % (m['approach'], m['movement']) for m in moves)),
                unresolved_by_leg=dict(collections.Counter(u['leg'] for u in unres)), inferred=dict(collections.Counter(m['inferred'] or 'none' for m in moves)))
    json.dump(summ, open(os.path.join(a.out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
