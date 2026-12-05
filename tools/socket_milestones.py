"""Time to released, GT-verified placements from existing events and ROS bags.

Run with system Python after sourcing ROS. This reads recordings only and never
adds simulator work. Completion timestamps include the existing hand retreat.
"""
import argparse
from bisect import bisect_left
import json
from pathlib import Path
import re

from rviz_suite import LIVE, atomic_json, evaluate_parts

VERSION = 2
MAX_SAMPLE_OFFSET = .5
MAX_PREVIOUS_OFFSET = .15


def release_events(events):
    rows = []
    for event in events:
        message = event.get('message', '')
        if not re.search(r'_socket: (?:IN BIN|MISSED) \(', message):
            continue
        match = re.search(r'truth \(log only\): (\w+) ', message)
        if not match:
            raise ValueError('Placement completion lacks its diagnostic physical identity')
        rows.append({'time':event['time'], 'part':match.group(1)+'_socket', 'message':message})
    return rows


def measure(result, events, samples):
    """Only already released physical parts can contribute, even for two hands."""
    samples = sorted(samples, key=lambda sample:sample['time'])
    stamps = [sample['time'] for sample in samples]
    released = set()
    milestones = {}
    checks = []
    for event in release_events(events):
        if not result['job_start'] <= event['time'] <= result['job_end']:
            continue
        released.add(event['part'])
        index = bisect_left(stamps, event['time'])
        if index == len(stamps) or stamps[index]-event['time'] > MAX_SAMPLE_OFFSET:
            # A completed placement ends with an open-gripper retreat and
            # settling. Its last publisher sample may precede the log by a
            # few milliseconds, followed by an idle computation with no new
            # physics/publish. Allow at most one 10 Hz publisher interval plus
            # scheduling margin; never use an old held-at-release snapshot.
            if index and event['time']-stamps[index-1] <= MAX_PREVIOUS_OFFSET:
                index -= 1
            else:
                checks.append({**event, 'state':'missing_gt_sample'})
                continue
        sample = samples[index]
        parts = {name:T for name,T in sample['parts'].items() if name in released}
        gt = evaluate_parts({'parts':parts})
        elapsed = event['time']-result['job_start']
        checks.append({**event, 'state':'verified', 'elapsed_s':elapsed,
                       'gt_sample_offset_s':sample['time']-event['time'],
                       'count':gt['count'], 'placements':gt['placements']})
        for count in range(1, gt['count']+1):
            milestones.setdefault(str(count), elapsed)
    complete = all(check['state']=='verified' for check in checks)
    return {'version':VERSION, 'first_three_s':milestones.get('3'),
            'state':'verified' if complete else 'incomplete_gt_coverage',
            'first_reached_s':milestones, 'checks':checks,
            'time_basis':'Job start to placement-completion log, after release and hand retreat; includes calibration. GT checked in first subsequent ROS sample within 0.5 s, or the last preceding sample within 0.15 s when publishing pauses for computation. First reach, not a promise of final retention.',
            'success_basis':'Same GT slot/height/upright/yaw and one-to-one matching as final evaluation; only physical identities with release-completion events count.'}


def bag_samples(folder):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from visualization_msgs.msg import MarkerArray
    from scipy.spatial.transform import Rotation
    import numpy as np
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(folder/'bag'),storage_id='mcap'),
                rosbag2_py.ConverterOptions('', ''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/live_markers']))
    rows = []
    while reader.has_next():
        _, data, stamp = reader.read_next()
        parts = {}
        for marker in deserialize_message(data,MarkerArray).markers:
            name = Path(marker.mesh_resource).parent.name
            if marker.ns != 'parts' or not name.endswith('_socket'):
                continue
            p, q = marker.pose.position, marker.pose.orientation
            T = np.eye(4)
            T[:3,:3] = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
            T[:3,3] = [p.x,p.y,p.z]
            parts[name] = T.tolist()
        if parts:
            rows.append({'time':stamp/1e9, 'parts':parts})
    return rows


def update_round(folder):
    results_path = folder/'results.json'
    results = json.loads(results_path.read_text())
    for result in results:
        previous = result.get('milestones',{})
        if previous.get('version') == VERSION or (previous.get('version') == 1 and previous.get('state') == 'verified'):
            continue
        seed_folder = folder/f"seed_{result['seed']:02d}"
        events = [json.loads(line) for line in
                  (LIVE/'jobs'/result['job_id']/'events.jsonl').read_text().splitlines()]
        result['milestones'] = measure(result,events,bag_samples(seed_folder))
        atomic_json(seed_folder/'milestones.json',result['milestones'])
        atomic_json(seed_folder/'result.json',result)
        value = result['milestones']['first_three_s']
        print(f"{folder.name} seed {result['seed']}: first three {value if value is not None else 'unreached'}; {result['milestones']['state']}",flush=True)
    atomic_json(results_path,results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders',nargs='+',type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        update_round(folder)
