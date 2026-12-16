#!/usr/bin/env python3
"""Ground truth for one NGSIM intersection from origin and destination zones, for any site:
a JSON map gives, for each leg of the intersection, its entry zones and exit zones; every zone not
named is taken as lying beyond the leg named "else" (the rest of the corridor).

  ngsim_truth_zonemap.py TRAJECTORIES.csv ZONEMAP.json OUT.csv [--from-ms MS --to-ms MS] [--int-id N]
                       [--location NAME]

ZONEMAP.json example (Lankershim intersection 4):
  {"legs": {"N": {"in": ["108"], "out": ["208"]}, "W": {"in": ["109"], "out": ["209"]},
            "E": {"in": ["107"], "out": ["207"]}}, "else": "S"}
A vehicle counts when its origin or its destination is a named leg; one whose origin and destination
are the same leg counts (as a U-turn) only if it has rows with Int_ID == N. t_s is its first row with
Int_ID == N if it has one, else its first row; seconds from --from-ms.
The NGSIM trajectory table holds every site, told apart by its Location column: give --location
(for example lankershim) unless the file holds one site only. With rows of more than one site and no
--location, the script stops.
"""
import argparse, csv, json, collections

ORDER = ['N', 'E', 'S', 'W']; APPROACH = {'N': 'SB', 'E': 'WB', 'S': 'NB', 'W': 'EB'}

def movement(entry, exit_):
    return {0: 'UT', 1: 'LT', 2: 'TH', 3: 'RT'}[(ORDER.index(exit_) - ORDER.index(entry)) % 4]

ap = argparse.ArgumentParser(); ap.add_argument('traj'); ap.add_argument('zonemap'); ap.add_argument('out')
ap.add_argument('--from-ms', type=int, default=0); ap.add_argument('--to-ms', type=int, default=1 << 62); ap.add_argument('--int-id', type=int, default=0)
ap.add_argument('--location', help='keep only the rows whose Location column holds this value')
a = ap.parse_args(); zm = json.load(open(a.zonemap))
zin = {z: L for L, d in zm['legs'].items() for z in d['in']}; zout = {z: L for L, d in zm['legs'].items() for z in d['out']}
first, first_int, zones, locs = {}, {}, {}, set()
for r in csv.DictReader(open(a.traj, newline='')):
    loc = r.get('Location')
    if a.location and loc is not None and loc != a.location: continue
    locs.add(loc)
    t = int(r['Global_Time'])
    if not (a.from_ms <= t < a.to_ms): continue
    k = (int(r['Vehicle_ID']), int(r['Total_Frames']))
    zones[k] = (r['O_Zone'], r['D_Zone']); first[k] = min(first.get(k, t), t)
    if a.int_id and r['Int_ID'].strip().isdigit() and int(r['Int_ID']) == a.int_id: first_int[k] = min(first_int.get(k, t), t)
if not a.location and len(locs - {None}) > 1:
    raise SystemExit('the file holds rows of more than one site (%s): give --location' % ', '.join(sorted(x for x in locs if x)))
rows = []
for k, (o, d) in zones.items():
    lo, ld = zin.get(o, zm['else']), zout.get(d, zm['else'])
    if lo == zm['else'] and ld == zm['else']: continue          # never at this intersection
    if lo == ld and k not in first_int: continue                # same side both ways and never in it: turned back elsewhere
    mv = movement(lo, ld)
    t = first_int.get(k, first[k])
    rows.append(dict(vehicle_id=k[0], t_s=round((t - a.from_ms) / 1000, 1), approach=APPROACH[lo], movement=mv,
                     o_zone=o, d_zone=d, seen_in_int=int(k in first_int)))
if not rows: raise SystemExit('no vehicle passes this intersection in the rows and time range given')
rows.sort(key=lambda r: r['t_s'])
with open(a.out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
c = collections.Counter((r['approach'], r['movement']) for r in rows)
print('%d vehicles -> %s' % (len(rows), a.out))
for ap_ in ('NB', 'SB', 'EB', 'WB'):
    print('  %s: ' % ap_ + ', '.join('%s %d' % (m, c[(ap_, m)]) for m in ('LT', 'TH', 'RT', 'UT') if c[(ap_, m)]))
print('  not seen in the intersection rows:', sum(1 for r in rows if not r['seen_in_int']))
