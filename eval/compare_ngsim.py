#!/usr/bin/env python3
"""Compare tmc.py's movements.csv with the NGSIM truth for the same intersection.

The video and the trajectory file run on different clocks, so the offset is found first: the
per-10-second counts of each movement in both are compared at every offset in a range, and
the offset with the least total difference is used (the second best is printed too, since
signal cycles repeat). Then, over the truth's window, counts per movement and per 5 minutes.

  compare_ngsim.py MOVEMENTS.csv TRUTH.csv [--lo 0] [--hi 600] [--skip 0] [--window 900] [--step 10]

Truth seconds SKIP to WINDOW are compared. The offset is chosen by the same comparison that is then
scored, so it is fitted to the truth being scored.
"""
import argparse, csv, collections

def load(path, tkey):
    return [(float(r[tkey]), r['approach'], r['movement']) for r in csv.DictReader(open(path))]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('moves'); ap.add_argument('truth')
    ap.add_argument('--lo', type=float, default=0); ap.add_argument('--hi', type=float, default=600)
    ap.add_argument('--window', type=float, default=900); ap.add_argument('--skip', type=float, default=0, help='leave out the first SKIP seconds of the truth (vehicles already inside at its start are missing there)'); ap.add_argument('--step', type=float, default=10)
    a = ap.parse_args()
    ours = load(a.moves, 't_s'); tru = [r for r in load(a.truth, 't_s') if a.skip <= r[0] < a.window]
    keys = sorted({(x[1], x[2]) for x in ours + tru})
    tc = collections.Counter((int(t // a.step), ap_, mv) for t, ap_, mv in tru)
    nb = int(a.window // a.step)
    scores = []
    off = a.lo
    while off <= a.hi:
        oc = collections.Counter((int((t - off) // a.step), ap_, mv) for t, ap_, mv in ours if a.skip <= t - off < a.window)
        err = sum(abs(oc[(b,) + k] - tc[(b,) + k]) for b in range(nb) for k in keys)
        scores.append((err, off)); off += 1.0
    scores.sort(); best = scores[0][1]
    second = next((s for s in scores if abs(s[1] - best) > 30), (0, best))
    print('offset (video s minus truth s): best %.0f (error %d), next best away from it %.0f (error %d)' % (best, scores[0][0], second[1], second[0]))
    o = [(t - best, ap_, mv) for t, ap_, mv in ours if a.skip <= t - best < a.window]
    co = collections.Counter((x[1], x[2]) for x in o); ct = collections.Counter((x[1], x[2]) for x in tru)
    print('\nmovement   truth  ours   diff   diff%')
    tot_abs = 0
    for k in sorted(set(co) | set(ct)):
        d = co[k] - ct[k]; tot_abs += abs(d)
        print('%-9s %6d %5d %6d %7s' % ('-'.join(k), ct[k], co[k], d, ('%+.0f%%' % (100 * d / ct[k])) if ct[k] else 'n/a'))
    T, O = sum(ct.values()), sum(co.values())
    if not T: raise SystemExit('no truth vehicle in seconds %g to %g' % (a.skip, a.window))
    print('%-9s %6d %5d %6d %+.0f%%' % ('TOTAL', T, O, O - T, 100 * (O - T) / T))
    print('sum of |movement differences| / truth total (WAPE): %.1f%%' % (100 * tot_abs / T))
    ca = collections.Counter(x[1] for x in o); ta = collections.Counter(x[1] for x in tru)
    print('by approach (truth vs ours): ' + ', '.join('%s %d vs %d' % (k, ta[k], ca[k]) for k in sorted(ta)))
    b5o = collections.Counter(int(x[0] // 300) for x in o); b5t = collections.Counter(int(x[0] // 300) for x in tru)
    print('by 5 minutes (truth vs ours): ' + ', '.join('%d: %d vs %d' % (b, b5t[b], b5o[b]) for b in sorted(b5t)))

if __name__ == '__main__':
    main()
