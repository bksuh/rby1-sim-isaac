"""Read existing RViz snapshots to audit actual jaw symmetry; never actuates."""
import argparse
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True, help='Existing job stem to observe')
    parser.add_argument('--seconds', type=float, default=120)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]/'runs/live'
    rows = []; stamp = None; deadline = time.monotonic()+args.seconds
    while time.monotonic() < deadline:
        try:
            new_stamp = (root/'live.json').stat().st_mtime_ns
            if new_stamp != stamp:
                record = json.loads((root/'live.json').read_text())
                row = {'wall': time.time(), 'ticks': record.get('ticks'), 'note': record.get('note'), 'hands': {}}
                for side in ('l', 'r'):
                    first, second = [record['q'][f'gripper_finger_{side}{i}'] for i in (1, 2)]
                    row['hands'][side] = {'first_m': first, 'second_m': second,
                        'centre_error_mm': abs(first+second)*500, 'gap_mm': (second-first)*1000}
                rows.append(row); stamp = new_stamp
        except (OSError, KeyError, ValueError):
            pass
        if (root/'jobs'/f'{args.job}.txt').exists():
            break
        time.sleep(.15)
    result = {'job': args.job, 'samples': len(rows), 'source': 'measured joints in live.json',
              'limit': 'RViz snapshots only; not all physics ticks', 'hands': {}, 'rows': rows}
    for side in ('l', 'r'):
        hands = [r['hands'][side] for r in rows]
        if hands:
            result['hands'][side] = {'max_centre_error_mm': max(h['centre_error_mm'] for h in hands),
                'min_gap_mm': min(h['gap_mm'] for h in hands), 'max_gap_mm': max(h['gap_mm'] for h in hands)}
    output = root/f'gripper_symmetry_{args.job}.json'
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}, indent=2))
    print(output)


if __name__ == '__main__':
    main()
