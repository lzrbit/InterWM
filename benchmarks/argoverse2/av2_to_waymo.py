"""Convert Argoverse 2 motion-forecasting scenarios into Waymo Open Motion `scenario_pb2.Scenario`
TFRecords so that the unchanged open-loop pipeline (open_loop/evaluate.py) can run on them.

Requires pyarrow, pandas, tensorflow and waymo-open-dataset.

python av2_to_waymo.py --src <av2>/motion-forecasting/val --dst <out dir>

Mapping:
  * AV2 "AV" track -> sdc (ego). 10 Hz, 110 steps (11 s); same sampling rate as WOMD.
  * object_type: vehicle/bus -> VEHICLE(1); pedestrian -> PEDESTRIAN(2); cyclist/motorcyclist -> CYCLIST(3);
    static/background/construction/riderless_bicycle/unknown are dropped (no dynamic actor semantics).
  * AV2 has no box sizes -> class defaults (vehicle 4.7x2.0x1.6 m, bus 12x2.6x3.2, ped 0.8x0.8x1.8, cyclist 2.0x0.8x1.7).
  * Lane centerlines / boundaries resampled to 0.5 m spacing (the WOMD convention assumed by the map encoder).
  * Lane type: VEHICLE/BUS -> SURFACE_STREET(2), BIKE -> BIKE_LANE(3). AV2 has no speed limits -> 30 mph constant.
  * Lane mark types -> WOMD RoadLine types; NONE mark with no neighbour lane on that side -> road edge boundary.
  * drivable_areas outlines -> ROAD_EDGE_BOUNDARY road edges; pedestrian_crossings -> crosswalk polygons.
  * No traffic-light / stop-sign info in AV2 -> empty dynamic_map_states for every step.
"""
import os, sys, json, glob, argparse
import numpy as np
import pandas as pd
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
from waymo_open_dataset.protos import scenario_pb2, map_pb2

TYPE = {'vehicle': 1, 'bus': 1, 'pedestrian': 2, 'cyclist': 3, 'motorcyclist': 3}
SIZE = {'vehicle': (4.7, 2.0, 1.6), 'bus': (12.0, 2.6, 3.2), 'pedestrian': (0.8, 0.8, 1.8),
        'cyclist': (2.0, 0.8, 1.7), 'motorcyclist': (2.2, 0.9, 1.7)}
EGO_SIZE = (4.8, 2.1, 1.8)
MARK = {  # AV2 lane mark -> WOMD RoadLine.type
    'DASHED_WHITE': 1, 'SOLID_WHITE': 2, 'DOUBLE_SOLID_WHITE': 3, 'DASHED_YELLOW': 4,
    'DOUBLE_DASH_YELLOW': 5, 'SOLID_YELLOW': 6, 'DOUBLE_SOLID_YELLOW': 7, 'SOLID_DASH_YELLOW': 8,
    'DASH_SOLID_YELLOW': 8, 'SOLID_DASH_WHITE': 2, 'DASH_SOLID_WHITE': 1, 'DOUBLE_DASH_WHITE': 1,
}
SPEED_MPH = 30.0


def resample(pts, step=0.5):
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return pts
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-3:
        return pts[:1]
    n = max(int(np.floor(s[-1] / step)) + 1, 2)
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, pts[:, k]) for k in range(pts.shape[1])], axis=1)


def xyz(lst):
    return np.array([[p['x'], p['y'], p.get('z', 0.0)] for p in lst])


def add_poly(field, pts):
    for x, y, z in pts:
        mp = field.add(); mp.x, mp.y, mp.z = float(x), float(y), float(z)


def convert(scen_dir):
    pq = glob.glob(os.path.join(scen_dir, 'scenario_*.parquet'))[0]
    mj = glob.glob(os.path.join(scen_dir, 'log_map_archive_*.json'))[0]
    df = pd.read_parquet(pq)
    m = json.load(open(mj))
    sc = scenario_pb2.Scenario()
    sc.scenario_id = str(df.scenario_id.iloc[0])
    T = int(df.num_timestamps.iloc[0])
    sc.timestamps_seconds.extend([0.1 * i for i in range(T)])
    sc.current_time_index = 49

    # ---------------- tracks ----------------
    tracks = []
    for tid, g in df.groupby('track_id', sort=False):
        ot = g.object_type.iloc[0]
        if tid != 'AV' and ot not in TYPE:
            continue
        tracks.append((tid, ot, g.set_index('timestep')))
    tracks.sort(key=lambda x: x[0] != 'AV')  # AV first
    for k, (tid, ot, g) in enumerate(tracks):
        tr = sc.tracks.add()
        tr.id = k
        tr.object_type = 1 if tid == 'AV' else TYPE[ot]
        L, W, H = EGO_SIZE if tid == 'AV' else SIZE[ot]
        for t in range(T):
            st = tr.states.add()
            if t in g.index:
                r = g.loc[t]
                st.center_x, st.center_y, st.center_z = float(r.position_x), float(r.position_y), 0.0
                st.heading = float(r.heading)
                st.velocity_x, st.velocity_y = float(r.velocity_x), float(r.velocity_y)
                st.length, st.width, st.height = L, W, H
                st.valid = True
            else:
                st.valid = False
    sc.sdc_track_index = 0
    assert tracks[0][0] == 'AV'

    # ---------------- map ----------------
    lanes = m['lane_segments']
    next_id = 10 ** 10
    for lid, ls in lanes.items():
        lid = int(lid)
        ctr = resample(xyz(ls['centerline']))
        mf = sc.map_features.add(); mf.id = lid
        ln = mf.lane
        ln.speed_limit_mph = SPEED_MPH
        ln.type = 3 if ls['lane_type'] == 'BIKE' else 2
        ln.interpolating = False
        add_poly(ln.polyline, ctr)
        ln.entry_lanes.extend([int(x) for x in ls['predecessors'] if str(x) in lanes])
        ln.exit_lanes.extend([int(x) for x in ls['successors'] if str(x) in lanes])
        for side in ('left', 'right'):
            nb = ls[f'{side}_neighbor_id']
            if nb is not None and str(nb) in lanes:
                n = getattr(ln, f'{side}_neighbors').add()
                n.feature_id = int(nb)
                n.self_start_index, n.self_end_index = 0, len(ctr) - 1
                n.neighbor_start_index = 0
                n.neighbor_end_index = len(resample(xyz(lanes[str(nb)]['centerline']))) - 1
            mark = ls[f'{side}_lane_mark_type']
            bpts = resample(xyz(ls[f'{side}_lane_boundary']))
            if mark in MARK:
                bid = next_id; next_id += 1
                rf = sc.map_features.add(); rf.id = bid
                rf.road_line.type = MARK[mark]; add_poly(rf.road_line.polyline, bpts)
                b = getattr(ln, f'{side}_boundaries').add()
                b.lane_start_index, b.lane_end_index = 0, len(ctr) - 1
                b.boundary_feature_id, b.boundary_type = bid, MARK[mark]
            elif nb is None and not ls['is_intersection']:
                bid = next_id; next_id += 1
                rf = sc.map_features.add(); rf.id = bid
                rf.road_edge.type = 1; add_poly(rf.road_edge.polyline, bpts)
                b = getattr(ln, f'{side}_boundaries').add()
                b.lane_start_index, b.lane_end_index = 0, len(ctr) - 1
                b.boundary_feature_id, b.boundary_type = bid, 0  # 0 is read as a road edge by the map encoder
    for _, da in m['drivable_areas'].items():
        pts = xyz(da['area_boundary'])
        pts = resample(np.vstack([pts, pts[:1]]))
        rf = sc.map_features.add(); rf.id = next_id; next_id += 1
        rf.road_edge.type = 1; add_poly(rf.road_edge.polyline, pts)
    for cid, pc in m['pedestrian_crossings'].items():
        e1, e2 = xyz(pc['edge1']), xyz(pc['edge2'])
        poly = np.vstack([e1[0], e1[-1], e2[-1], e2[0]])
        cf = sc.map_features.add(); cf.id = int(cid)
        add_poly(cf.crosswalk.polygon, poly)
    for _ in range(T):
        sc.dynamic_map_states.add()
    return sc, df.city.iloc[0]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='AV2 split folder with one sub-folder per scenario')
    ap.add_argument('--dst', required=True, help='output folder for the TFRecords')
    ap.add_argument('--ids', default=None, help='optional text file with the scenario ids to convert')
    ap.add_argument('--per_file', type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    dirs = sorted(d for d in glob.glob(a.src + '/*') if len(glob.glob(d + '/*')) == 2)
    if a.ids:
        keep = set(open(a.ids).read().split())
        dirs = [d for d in dirs if os.path.basename(d) in keep]
    meta = open(os.path.join(a.dst, 'scenarios.tsv'), 'w')
    n_shards = (len(dirs) + a.per_file - 1) // a.per_file
    ok = 0
    for s in range(n_shards):
        out = os.path.join(a.dst, f'av2_val.tfrecord-{s:05d}-of-{n_shards:05d}')
        with tf.io.TFRecordWriter(out) as w:
            for d in dirs[s * a.per_file:(s + 1) * a.per_file]:
                try:
                    sc, city = convert(d)
                except Exception as e:
                    print('fail', d, e, flush=True); continue
                w.write(sc.SerializeToString()); ok += 1
                meta.write(f'{sc.scenario_id}\t{os.path.basename(out)}\t{city}\t{len(sc.tracks)}\n')
        print(f'{out}: total ok {ok}', flush=True)
    meta.close()
    print('done', ok, 'of', len(dirs))
