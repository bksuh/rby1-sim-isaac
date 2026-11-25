"""Dev study: how do the parts come to rest after the course's layout and gravity? (no motion; the report reads the true part poses)."""
import numpy as np


def act(obs):
    return {"__done__": True}


def report(truth, out):
    from scipy.spatial.transform import Rotation
    lines = []
    for name, p in sorted(truth["parts"].items()):
        R = Rotation.from_quat([p["quat"][1], p["quat"][2], p["quat"][3], p["quat"][0]]).as_matrix()
        z = R[:, 2]                                   # the part's +z: towards the pin tip / the socket opening
        tilt = np.degrees(np.arccos(np.clip(z[2], -1, 1)))
        face = "up" if tilt < 20 else "down" if tilt > 160 else "side" if abs(tilt - 90) < 20 else "TILTED"
        lines.append(f"REST {name:14s} {face:6s} tilt {tilt:5.1f} deg  at ({p['pos'][0]:.3f}, {p['pos'][1]:.3f}, {p['pos'][2]:.3f})")
    return "\n".join(lines)
