"""Group socket trials by observed control situation, never by seed in policy.

This offline report reads existing logs only. Counts by track are controller
reports; per-seed GT totals stay separate because estimated identities may swap.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

PART = r'([a-z_]+_socket)'


def analyze(result):
    text=(Path(result['trial'])/'job.log').read_text()
    initial=re.search(r'^sockets: (.*)$',text,re.M)
    parts={name+'_socket':{'initial':rest,'track':'direct','events':[]} for name,rest in
           re.findall(r'(\w+) (up|down|side|standing|unseen)',initial.group(1) if initial else '')}
    def event(name,kind):
        row=parts.setdefault(name,{'initial':'unknown','track':'direct','events':[]})
        row['events'].append(kind)
        if kind in ('grasp_retry','exhausted','blocked_setback','held_halt','unreachable_slot','cannot_turn'):
            row['track']='recovery'
        elif row['track']!='recovery' and kind in ('handover','turnover','table_relay'):
            row['track']='reorientation'
    for line in text.splitlines():
        for pattern,kind in (
            (rf'HANDOVER NORMAL SPEED: {PART}', 'handover'),
            (rf'{PART}: .* hand tilted it', 'turnover'),
            (rf'{PART}: relayed:', 'table_relay'),
            (rf'SOCKET RETRY DEFER {PART}:', 'grasp_retry'),
            (rf'SOCKET RETRY EXHAUSTED {PART}:', 'exhausted'),
            (rf'{PART}: set-back descent blocked', 'blocked_setback'),
            (rf'{PART}: still in the .*hand', 'held_halt'),
            (rf'{PART}: no way into a free', 'unreachable_slot'),
            (rf'{PART}: no hand can pick it and tip it over', 'cannot_turn'),
            (rf'{PART}: IN BIN', 'policy_placed'),
        ):
            m=re.search(pattern,line)
            if m:event(m.group(1),kind)
    for row in parts.values():
        row['policy_placed']='policy_placed' in row['events']
        row['event_counts']=dict(Counter(row.pop('events')))
        row['grips']=[]
        row['handover_directions']=[]
        row['bin_targets']=[]
    current_handover=None
    for line in text.splitlines():
        m=re.search(rf'HANDOVER NORMAL SPEED: {PART}',line)
        if m:current_handover=m.group(1)
        m=re.search(r'\[handover (left|right)->(left|right):',line)
        if m and current_handover in parts:
            parts[current_handover]['handover_directions'].append('->'.join(m.groups()))
        m=re.search(rf'GRIP CENTRE {PART} in (left|right):.*gap ([\d.]+) mm',line)
        if m and m.group(1) in parts:
            parts[m.group(1)]['grips'].append(m.group(2)+(' / 84mm' if float(m.group(3))>75 else ' / 66mm'))
        m=re.search(rf'SLOT SELECT {PART}: ([^,]+), yaw ([\d.-]+)',line)
        if m and m.group(1) in parts:
            parts[m.group(1)]['bin_targets'].append({'slot':m.group(2),'yaw_deg':float(m.group(3))})
    audit=Path(result['trial'])/'grasps.jsonl'
    if audit.exists():
        for line in audit.read_text().splitlines():
            g=json.loads(line)
            if g['event']!='socket_release_check' or g['name'] not in parts:continue
            E,T=np.asarray(g['ee']),np.asarray(g['target'])
            angle=float(np.degrees(np.arccos(np.clip((np.trace(E[:3,:3].T@T[:3,:3])-1)/2,-1,1))))
            row=parts[g['name']]
            row['max_release_tracking_deg']=max(row.get('max_release_tracking_deg',0.),angle)
    for row in parts.values():
        row['grips']=sorted(set(row['grips']))
        row['handover_directions']=sorted(set(row['handover_directions']))
    return {'seed':result['seed'],'gt_count':result['gt']['count'],
            'wall_s':result['wall_s'],'wait_s':result['wait_s'],'parts':parts}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('round',type=Path);args=ap.parse_args()
    rows=[analyze(r) for r in json.loads((args.round/'results.json').read_text())]
    tracks={k:{'parts':0,'policy_placed':0,'events':Counter()} for k in ('direct','reorientation','recovery')}
    for row in rows:
        for p in row['parts'].values():
            t=tracks[p['track']];t['parts']+=1;t['policy_placed']+=int(p['policy_placed']);t['events'].update(p['event_counts'])
    initial={}
    for row in rows:
        for p in row['parts'].values():
            t=initial.setdefault(p['initial'],{'parts':0,'policy_placed':0,'recovery_parts':0})
            t['parts']+=1;t['policy_placed']+=int(p['policy_placed']);t['recovery_parts']+=int(p['track']=='recovery')
    families={}
    for row in rows:
        for p in row['parts'].values():
            key=json.dumps({'initial':p['initial'],'grips':p['grips'],'handover':p['handover_directions']},sort_keys=True)
            family=families.setdefault(key,{'parts':0,'policy_placed':0,'events':Counter()})
            family['parts']+=1;family['policy_placed']+=int(p['policy_placed']);family['events'].update(p['event_counts'])
    report={'initial_posture':initial,'observed_families':families,'meaning':'Post-run categories, based on observed events. Path/family membership may include events after a failure; do not interpret it as prospective success probability. Placement counts are controller reports, not independently verified GT identity. See separate per-seed GT counts.',
            'tracks':tracks,'trials':rows}
    (args.round/'tracks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'initial_posture':initial,'events_by_path':tracks},indent=2))


if __name__=='__main__':main()
