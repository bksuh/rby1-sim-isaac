"""Cumulative, completed 12-seed rounds with population standard deviations."""
import argparse
import json
from pathlib import Path
import statistics


def stats(values):
    values=list(values)
    return {'n':len(values),'mean_s':statistics.mean(values) if values else None,
            'std_s':statistics.pstdev(values) if values else None}


def collect(base):
    rows=[]
    for folder in sorted(base.glob('round_*')):
        path=folder/'results.json'
        if not path.exists():continue
        runs=json.loads(path.read_text())
        if len(runs)!=12 or {r['seed'] for r in runs}!=set(range(12)):continue
        change=json.loads((folder/'change.json').read_text()) if (folder/'change.json').exists() else {}
        first_three={str(r['seed']):r.get('milestones',{}).get('first_three_s') for r in runs
                     if r.get('milestones',{}).get('state')=='verified'}
        rows.append({'round':folder.name,'seeds':12,'placed':sum(r['gt']['count'] for r in runs),
                     'placed_per_seed':{'mean':statistics.mean(r['gt']['count'] for r in runs),
                                        'std':statistics.pstdev(r['gt']['count'] for r in runs)},
                     'full_successes':sum(r['gt']['count']==5 for r in runs),
                     'wall':stats(r['wall_s'] for r in runs),
                     'full_success_wall':stats(r['wall_s'] for r in runs if r['gt']['count']==5),
                     'compute_wait':stats(r['wait_s'] for r in runs if r.get('wait_s') is not None),
                     'first_three':stats(t for t in first_three.values() if t is not None),
                     'first_three_by_seed':first_three,
                     'reported_failures':sum(r.get('state')!='completed' for r in runs),
                     'loaded_source_verified':all((r.get('loaded_code') or {}).get('ok',False) for r in runs),
                     'changes_ko':change.get('summary_ko',change.get('change','; '.join(change.get('changes',[]))))})
    return rows


def table(rows):
    def fmt(s):return f"{s['mean_s']:.1f} ± {s['std_s']:.1f}" if s['n'] else '—'
    lines=['| 회차 | 배치 수 | 개/시드 평균 ± 표준편차 | 5/5 완료 | 전체 시간 평균 ± 표준편차(s) | 5/5 완료 시간(s) | 최초 3개 시간(s) / 도달 수 | 직전 대비 변경 |',
           '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        count=r['placed_per_seed']
        lines.append(f"| {r['round']} | {r['placed']}/60 | {count['mean']:.2f} ± {count['std']:.2f} | {r['full_successes']}/12 | {fmt(r['wall'])} | {fmt(r['full_success_wall'])} | {fmt(r['first_three'])} / {r['first_three']['n']}/12 | {r['changes_ko']} |")
    return '\n'.join(lines)


def first_three_table(rows):
    lines=['| 시드 | '+' | '.join(r['round'] for r in rows)+' |',
           '|---:|'+'---:|'*len(rows)]
    for seed in range(12):
        cells=[]
        for row in rows:
            values=row['first_three_by_seed']
            value=values.get(str(seed))
            cells.append(f'{value:.1f}' if value is not None else
                         ('미달' if str(seed) in values else '미집계'))
        lines.append(f'| {seed} | '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def write(base):
    base=Path(base).resolve();rows=collect(base)
    report={'time_basis':'Job wall time, excluding warmup and inter-run gaps; includes early failures.',
            'std_basis':'Population standard deviation across the completed 12-seed suite; successful-only column uses its own subset.',
            'success_basis':'Post-run GT slot occupancy; no GT used by controller.',
            'rows':rows,'table':table(rows),'first_three_table':first_three_table(rows)}
    path=base/'round_history.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False));tmp.replace(path)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('base',type=Path)
    parser.add_argument('--first-three',action='store_true',
                        help='Show first-three placement time by seed and round, in seconds')
    args=parser.parse_args()
    report=write(args.base)
    print(report['first_three_table' if args.first_three else 'table'])
