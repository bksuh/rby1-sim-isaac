"""Compare paired socket rounds without rewarding early failures as speedups."""
import argparse,json,statistics,subprocess
from pathlib import Path


def read(folder):
    return {int(r['seed']):r for r in json.loads((folder/'results.json').read_text())}


def summary(rows):
    rs=list(rows.values());full=[r for r in rs if r['gt']['count']==5]
    waits=[r['wait_s'] for r in rs if r.get('wait_s') is not None]
    first_three=[r['milestones']['first_three_s'] for r in rs
                 if r.get('milestones',{}).get('state')=='verified'
                 and r['milestones'].get('first_three_s') is not None]
    return {'seeds':len(rs),'placed':sum(r['gt']['count'] for r in rs),'full_successes':len(full),
            'mean_wall_s':statistics.mean(r['wall_s'] for r in rs),
            'std_wall_s':statistics.pstdev(r['wall_s'] for r in rs),
            'mean_compute_wait_s':statistics.mean(waits) if waits else None,
            'std_compute_wait_s':statistics.pstdev(waits) if waits else None,
            'mean_full_success_wall_s':statistics.mean(r['wall_s'] for r in full) if full else None,
            'std_full_success_wall_s':statistics.pstdev(r['wall_s'] for r in full) if full else None,
            'first_three_reached':len(first_three),
            'mean_first_three_s':statistics.mean(first_three) if first_three else None,
            'std_first_three_s':statistics.pstdev(first_three) if first_three else None,
            'placed_per_minute':60*sum(r['gt']['count'] for r in rs)/sum(r['wall_s'] for r in rs),
            'loaded_source_verified':all(r.get('loaded_code',{}).get('ok',False) for r in rs)}


def compare(before,after):
    a,b=read(before),read(after);common=sorted(a.keys()&b.keys());pairs=[]
    for seed in common:
        x,y=a[seed],b[seed]
        bias=lambda r:json.loads((Path(r['trial'])/'true_bias.json').read_text())
        pairs.append({'seed':seed,'before_count':x['gt']['count'],'after_count':y['gt']['count'],
                      'before_wall_s':x['wall_s'],'after_wall_s':y['wall_s'],
                      'before_wait_s':x['wait_s'],'after_wait_s':y['wait_s'],
                      'before_first_three_s':x.get('milestones',{}).get('first_three_s'),
                      'after_first_three_s':y.get('milestones',{}).get('first_three_s'),
                      'encoder_noise_identical':bias(x)==bias(y)})
    both=[p for p in pairs if p['before_count']==p['after_count']==5]
    report={'before':str(before),'after':str(after),'before_summary':summary(a),
            'after_summary':summary(b),'pairs':pairs,'common_full_success_seeds':[p['seed'] for p in both]}
    if both:
        report['common_full_success_wall_s']={k:statistics.mean(p[k+'_wall_s'] for p in both) for k in ('before','after')}
    both_three=[p for p in pairs if p['before_first_three_s'] is not None and p['after_first_three_s'] is not None]
    report['common_first_three_seeds']=[p['seed'] for p in both_three]
    if both_three:
        report['common_first_three_s']={k:statistics.mean(p[k+'_first_three_s'] for p in both_three) for k in ('before','after')}
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('before',type=Path);ap.add_argument('after',type=Path)
    args=ap.parse_args()
    if any('milestones' not in r for r in read(args.after).values()):
        from rviz_suite import ros_command
        subprocess.run(ros_command(['/usr/bin/python3',str(Path(__file__).with_name('socket_milestones.py')),str(args.after.resolve())]),check=True)
    report=compare(args.before.resolve(),args.after.resolve())
    path=args.after/'comparison.json';path.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='pairs'},indent=2))
    for p in report['pairs']:
        print(f"seed {p['seed']:2d}: {p['before_count']}/5 -> {p['after_count']}/5; wall {p['before_wall_s']:.1f} -> {p['after_wall_s']:.1f}s; wait {p['before_wait_s']} -> {p['after_wait_s']}s; same noise={p['encoder_noise_identical']}")
    import socket_round_history
    print(socket_round_history.write(args.after.parent)['table'])

if __name__=='__main__':main()
