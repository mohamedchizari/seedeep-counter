#!/usr/bin/env python3
"""Ground truth for Peachtree intersection 1 (Peachtree and 10th St NE) from each vehicle's
origin and destination zones (NGSIM O_Zone, D_Zone; Figure 4 of the Cambridge Systematics
data analysis report): the study area is the Peachtree corridor, so a 10th Street vehicle's path
is cut at the intersection and the codes Direction / Movement and the vehicle's own heading do not
give its turn; the zones do.

Zones at intersection 1: 101 enters from the south (NB), 201 leaves to the south; 102 enters from
the east (WB), 202 leaves to the east; 123 enters from the west (EB), 223 leaves to the west.
Every other zone is north of intersection 1.

  ngsim_truth_zones.py TRAJECTORIES.csv OUT_DIR
Writes truthzones_block<A|B>_int1.csv: vehicle, t_s (first row in intersection 1, or the first row
at all for a vehicle that never has Int_ID 1 rows but whose zones pass it), approach, movement.
The Peachtree rows hold the 12:45 pm and 4:00 pm periods, whose Global_Time values overlap, so they
are told apart by row order: the rows of one period, then the other, each in vehicle order. Block B
starts where the vehicle numbers start again, and the script stops if they start again more than
once. Other orders (rows sorted by vehicle number across both periods, say) are not caught and give
a wrong truth. In the file used for TMC.md, block A was 12:45 pm and block B
4:00 pm (matched against the report's through counts). Rows of other sites (the Location column of
the full NGSIM table) are skipped.
"""
import csv, sys, os, collections

S_IN, S_OUT, E_IN, E_OUT, W_IN, W_OUT = '101', '201', '102', '202', '123', '223'

def classify(o, d):
    if o == S_IN:
        return 'NB', {S_OUT: 'UT', E_OUT: 'RT', W_OUT: 'LT'}.get(d, 'TH')
    if o == E_IN:
        return 'WB', {S_OUT: 'LT', W_OUT: 'TH', E_OUT: 'UT'}.get(d, 'RT')
    if o == W_IN:
        return 'EB', {E_OUT: 'TH', S_OUT: 'RT', W_OUT: 'UT'}.get(d, 'LT')
    if d in (S_OUT, E_OUT, W_OUT):
        return 'SB', {S_OUT: 'TH', E_OUT: 'LT', W_OUT: 'RT'}[d]
    return None, None

def main(path, out_dir):
    first = {}; any_t = {}; zones = {}; block, prev, t0 = 'A', None, {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r.get('Location', 'peachtree') != 'peachtree': continue     # the full NGSIM table holds every site
            v = int(r['Vehicle_ID'])
            if prev is not None and v < prev - 50:
                if block == 'B':
                    raise SystemExit('the vehicle numbers start again more than once: the rows must hold one period, then the other, each in vehicle order')
                block = 'B'
            prev = v; t = int(r['Global_Time']); t0[block] = min(t0.get(block, t), t)
            k = (block, v, int(r['Total_Frames']))
            zones[k] = (r['O_Zone'], r['D_Zone'])
            any_t[k] = min(any_t.get(k, t), t)
            if int(r['Int_ID']) == 1: first[k] = min(first.get(k, t), t)
    out = collections.defaultdict(list); odd = collections.Counter()
    for k, (o, d) in zones.items():
        ap, mv = classify(o, d)
        if ap is None: continue
        t = first.get(k)
        if t is None: odd['passes by zones, no Int_ID 1 row'] += 1; t = any_t[k]
        out[k[0]].append(dict(block=k[0], vehicle_id=k[1], t_s=round((t - t0[k[0]]) / 1000, 1), approach=ap, movement=mv, o_zone=o, d_zone=d))
    os.makedirs(out_dir, exist_ok=True)
    for b, xs in sorted(out.items()):
        xs.sort(key=lambda r: r['t_s'])
        fn = os.path.join(out_dir, 'truthzones_block%s_int1.csv' % b)
        with open(fn, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(xs[0].keys())); w.writeheader(); w.writerows(xs)
        c = collections.Counter((r['approach'], r['movement']) for r in xs if r['t_s'] < 900)
        print('block %s: %d vehicles pass intersection 1 (%d in the first 900 s) -> %s' % (b, len(xs), sum(c.values()), fn))
        for ap_ in ('NB', 'SB', 'EB', 'WB'):
            print('  %s: ' % ap_ + ', '.join('%s %d' % (m, c[(ap_, m)]) for m in ('LT', 'TH', 'RT', 'UT') if c[(ap_, m)]))
    print('notes:', dict(odd))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
