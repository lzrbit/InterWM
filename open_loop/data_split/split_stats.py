"""Statistics of the WOMD samples used to train and validate the open-loop model.

Reads the released split files (numpy and pandas only) and prints the tables of README.md.

    python split_stats.py [--out stats.md]

Inputs (this folder and scene_disjoint/):
    clips.csv.gz       one row per 7 s clip used: scenario_id, t, split (train / val),
                       pedestrian / cyclist among the 10 agents nearest to the ego at t
    scenarios.csv.gz   all scenarios of the local training_20s shards: scenario_id, shard, num_steps
    scene_ids_main_116.txt, scene_ids_pool_2122.txt   scene-disjoint test sets of the benchmarks
"""
import os
import argparse

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(HERE, 'scene_disjoint')
HIST, FUT, STRIDE = 20, 50, 10


def pct(x):
    return f'{100 * x:.1f}'


def table(rows, header):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in rows]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clips', default=os.path.join(HERE, 'clips.csv.gz'))
    parser.add_argument('--scenarios', default=os.path.join(HERE, 'scenarios.csv.gz'))
    parser.add_argument('--out', default=None, help='optional markdown file')
    args = parser.parse_args()

    clips = pd.read_csv(args.clips, dtype={'scenario_id': str})
    scen = pd.read_csv(args.scenarios, dtype={'scenario_id': str})
    test_main = set(open(os.path.join(SPLITS, 'scene_ids_main_116.txt')).read().split())
    test_pool = set(open(os.path.join(SPLITS, 'scene_ids_pool_2122.txt')).read().split())
    out = []

    # 1. from raw scenarios to clips
    scen['candidates'] = scen.num_steps.map(lambda n: len(range(HIST, n - FUT, STRIDE)))
    used = set(clips.scenario_id)
    assert used <= set(scen.scenario_id), 'clips.csv.gz contains scenarios missing from scenarios.csv.gz'
    rows = [
        ['training_20s shards', f'{scen.shard.nunique():,}', f'{scen[scen.scenario_id.isin(used)].shard.nunique():,}'],
        ['scenarios', f'{len(scen):,}', f'{len(used):,}'],
        ['candidate clips (2 s history + 5 s future, stride 1 s)', f'{scen.candidates.sum():,}', f'{len(clips):,}'],
    ]
    out.append('### Samples\n\n' + table(rows, ['', 'available', 'used (train + val)']))
    out.append(f'Clips kept after route extraction (step 1) and the feasibility filter (step 2): '
               f'{pct(len(clips) / scen.candidates.sum())} % of the candidates.')

    # 2. train / validation split
    tr, va = clips[clips.split == 'train'], clips[clips.split == 'val']
    s_tr, s_va = set(tr.scenario_id), set(va.scenario_id)
    rows = []
    for name, df, s in (('train', tr, s_tr), ('validation', va, s_va)):
        shared = len(s & s_tr) if name == 'validation' else None
        rows.append([name, f'{len(df):,}', pct(len(df) / len(clips)), f'{len(s):,}',
                     '-' if shared is None else f'{shared:,} ({pct(shared / len(s))} %)',
                     pct(df.pedestrian.mean()), pct(df.cyclist.mean()), pct((df.pedestrian | df.cyclist).mean())])
    df = clips[clips.scenario_id.isin(test_main)]
    rows.append(['scene-disjoint test (main)', f'{len(df):,}', '-', f'{len(test_main):,}', f'{len(test_main & s_tr):,}',
                 pct(df.pedestrian.mean()), pct(df.cyclist.mean()), pct((df.pedestrian | df.cyclist).mean())])
    rows.append(['scene-disjoint test (pool)', '-', '-', f'{len(test_pool):,}', f'{len(test_pool & s_tr):,}',
                 '-', '-', '-'])
    out.append('### Split\n\n' + table(rows, ['set', 'clips', '% clips', 'scenarios', 'scenarios shared with train',
                                             'pedestrian %', 'cyclist %', 'pedestrian or cyclist %']))

    # 3. clips per start time
    ct = clips.pivot_table(index='t', columns='split', values='scenario_id', aggfunc='size').fillna(0).astype(int)
    rows = [[f'{t / 10:.0f}', f'{r.train:,}', f'{r.val:,}'] for t, r in ct.iterrows()]
    out.append('### Clips per current time in the 20 s scenario\n\n' + table(rows, ['t (s)', 'train', 'validation']))

    # 4. clips per scenario
    n = clips.groupby('scenario_id').size()
    out.append(f'Clips per used scenario: mean {n.mean():.2f}, median {n.median():.0f}, min {n.min()}, max {n.max()}.')

    text = '\n\n'.join(out) + '\n'
    print(text)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(text)


if __name__ == '__main__':
    main()
