"""Prepare isolated assets and the stereo rig recorded in upstream RViz metadata."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--course', type=Path, default=ROOT.parents[1] / 'RT758-RBY1-Assembly')
    ap.add_argument('--astra', type=Path, default=ROOT.parent / 'rby1_fast_astra')
    args = ap.parse_args()
    sim = ROOT / 'runtime/course/sim'
    if not sim.exists():
        shutil.copytree(args.course / 'sim', sim, ignore=shutil.ignore_patterns('__pycache__', 'assembly.usda'))
        rig = sim / 'rig.py'
        with rig.open('a') as f:
            f.write('''
# The colleague's published six-eye rig (final/rviz/stereo.json).
import json as _json
_cams = _json.loads((ROOT / "camera_rig.json").read_text())["cams"]
MOUNTS = {k: transform(np.asarray(c["R"]), c["p"]) for k, c in _cams.items()}
RESOLUTION = {k: (c["w"], c["h"]) for k, c in _cams.items()}
STEREO = {k: float(np.linalg.norm(MOUNTS[k + "_r"][:3, 3] - MOUNTS[k][:3, 3])) for k in FRAMES}
''')
        shutil.copy2(ROOT / 'final/rviz/stereo.json', sim / 'camera_rig.json')
        p = sim / 'scene.py'
        s = p.read_text().replace('CAMERAS = {key:f"{ROBOT_PATH}/{link}/sensor" for key,link in FRAMES.items()}',
            'CAMERAS = {key:f"{ROBOT_PATH}/{FRAMES[key.removesuffix(chr(95)+chr(114))]}/sensor_{key}" for key in MOUNTS}')
        s = s.replace('13 if key=="head" else 10', '13 if key.startswith("head") else 10')
        s = s.replace('    home_links = forward(HOME)', '''    grip = UsdShade.Material.Define(s, "/World/Grip")
    gm = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
    gm.CreateStaticFrictionAttr(2.5)
    gm.CreateDynamicFrictionAttr(2.2)
    PhysxSchema.PhysxMaterialAPI.Apply(grip.GetPrim()).CreateFrictionCombineModeAttr("max")
    home_links = forward(HOME)''')
        s = s.replace('contact(coll,material)', 'contact(coll, grip if name.startswith("ee_finger") else material)')
        p.write_text(s)
        p = sim / '_2_scene.py'
        s = p.read_text().replace('from rig import HOME', 'from rig import HOME, RESOLUTION')
        s = s.replace('resolution=(640,480)', 'resolution=RESOLUTION[name]')
        s = s.replace('rgba.shape != (480,640,4)', 'rgba.shape[:2] != tuple(reversed(cam.get_resolution()))')
        p.write_text(s)
    for src, dst in [(args.astra / 'models', ROOT / 'models'),
                     (args.astra / 'third_party/FoundationPose', ROOT / 'third_party/FoundationPose')]:
        if not dst.exists():
            if src.name == 'models':
                dst.mkdir()
                for name in ('fp_trt', 'fast_foundationstereo'):
                    subprocess.run(['cp', '-a', '--reflink=auto', str(src / name), str(dst / name)], check=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(['cp', '-a', '--reflink=auto', str(src), str(dst)], check=True)
    cnn = ROOT / 'models/fa_multiview.pt'
    if not cnn.exists():
        subprocess.run(['cp', '--reflink=auto', str(args.astra / 'models/fa_multiview.pt'), str(cnn)], check=True)
    venv = ROOT / '.venv_ffs'
    if not venv.exists():
        venv.symlink_to(args.astra / '.venv_ffs', target_is_directory=True)
    # Two URDF copies serve ROS/Pinocchio and cuRobo. Their mesh paths are local.
    for rel in ('final/rviz/rby1_abs.urdf', 'final/curobo/rby1_aligned.urdf'):
        p = ROOT / rel
        p.write_text(p.read_text().replace('/home/hyoseok/rt758-assembly', str(sim.parent)))
    p = ROOT / 'final/curobo/rby1.yml'
    p.write_text(p.read_text().replace('/home/hyoseok/rt758-assembly', str(sim.parent))
                 .replace('/home/hyoseok/rby1-sim-isaac', str(ROOT)))
    manifest = {
        'upstream': 'ac61040fbdfb1f94a74c0820c2a9848a80a97113',
        'course_source': str(args.course),
        'course_commit': subprocess.check_output(['git', '-C', str(args.course), 'rev-parse', 'HEAD'], text=True).strip(),
        'rig_source': 'final/rviz/stereo.json',
        'rig_note': 'External colleague simulator absent; course simulator reconstructed using published camera metadata and socketflow physics settings.',
        'files': {str(p.relative_to(ROOT)): sha(p) for folder in ('final/models', 'models')
                  for p in sorted((ROOT / folder).rglob('*')) if p.is_file() and p.suffix in ('.pt', '.engine')},
    }
    (ROOT / 'docs/assets.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
