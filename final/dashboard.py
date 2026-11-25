"""RT758 dashboard: the three cameras with the part estimates drawn in, the picture of the vision step running now, a top view of the bench with every part estimate, the events.
It only reads the folder the policy writes (final/viz.py); dev_run.py starts it with --gui.
  DISPLAY=:1 /usr/bin/python3 final/dashboard.py /tmp/rt758_dev/live
"""
import json
import os
import sys

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parts_model as PM  # noqa: E402

ZONES = {"pegs": ((0.28, 0.58, -0.37, -0.04), (255, 140, 60)), "sockets": ((0.28, 0.58, 0.04, 0.37), (40, 190, 255)), "bin": ((0.595, 0.815, -0.18, 0.18), (90, 200, 90))}   # BGR
KIND = {"peg": (255, 140, 60), "socket": (40, 190, 255)}
X0, X1, Y0, Y1, PX = 0.20, 0.86, -0.42, 0.42, 520     # map extent [m] and pixels per metre


def to_px(x, y):
    """Top view as the robot sees it: +x (away from the robot) up, +y (robot's left) to the left."""
    return int((Y1 - y) * PX), int((X1 - x) * PX)


def top_view(parts):
    img = np.full((int((X1 - X0) * PX), int((Y1 - Y0) * PX), 3), 245, np.uint8)
    for name, ((xa, xb, ya, yb), c) in ZONES.items():
        cv2.rectangle(img, to_px(xb, yb), to_px(xa, ya), c, 1)
        cv2.putText(img, name, (to_px(xb, yb)[0] + 3, to_px(xb, yb)[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    cv2.circle(img, to_px(0.0, 0.0), 6, (80, 80, 80), -1)
    for p in parts:
        T = np.array(p["T"])
        pts = np.vstack([c @ T[:3, :3].T + T[:3, 3] for c in PM.corners(p["kind"])])
        hull = cv2.convexHull(np.array([to_px(x, y) for x, y, _ in pts], np.int32))
        held = p.get("where", "table") != "table"
        if held:
            cv2.polylines(img, [hull], True, KIND[p["kind"]], 2, cv2.LINE_AA)
        else:
            cv2.fillConvexPoly(img, hull, KIND[p["kind"]], cv2.LINE_AA)
        o, a = T[:3, 3], T[:3, 3] + T[:3, 2] * 0.05            # mating axis
        cv2.arrowedLine(img, to_px(o[0], o[1]), to_px(a[0], a[1]), (40, 40, 220), 2, cv2.LINE_AA, tipLength=0.3)
        label = " ".join(s for s in (p.get("shape"), p.get("face"), p.get("where") if held else "") if s)
        u, v = to_px(o[0], o[1])
        cv2.putText(img, label, (u + 8, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    return img


class View(QtWidgets.QLabel):
    def __init__(self, caption):
        super().__init__(caption)
        self.setMinimumSize(320, 240)
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setStyleSheet("background: #1b1c1f; color: #9aa0a6;")
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self.img = None

    def set_bgr(self, img):
        self.img = np.ascontiguousarray(img[:, :, ::-1])
        self._paint()

    def resizeEvent(self, e):
        self._paint()
        super().resizeEvent(e)

    def _paint(self):
        if self.img is None:
            return
        h, w = self.img.shape[:2]
        q = QtGui.QImage(self.img.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        self.setPixmap(QtGui.QPixmap.fromImage(q).scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))


def boxed(title, widget):
    g = QtWidgets.QGroupBox(title)
    QtWidgets.QVBoxLayout(g).addWidget(widget)
    return g


class Dashboard(QtWidgets.QWidget):
    def __init__(self, folder):
        super().__init__()
        self.folder, self.seen = folder, {}
        self.setWindowTitle("RT758 dashboard")
        self.resize(1500, 900)
        self.cams = {k: View(f"{k} (no image yet)") for k in ("head", "left", "right")}
        self.proc, self.map = View("no vision step yet"), View("")
        self.proc_box = boxed("vision step", self.proc)
        self.log = QtWidgets.QPlainTextEdit(readOnly=True)
        grid = QtWidgets.QGridLayout(self)
        for i, (k, title) in enumerate((("head", "head camera"), ("left", "left wrist camera"), ("right", "right wrist camera"))):
            grid.addWidget(boxed(title, self.cams[k]), 0, i)
        grid.addWidget(self.proc_box, 1, 0)
        grid.addWidget(boxed("parts (top view, robot at the bottom)", self.map), 1, 1)
        grid.addWidget(boxed("events", self.log), 1, 2)
        for r in (0, 1):
            grid.setRowStretch(r, 1)
        self.timer = QtCore.QTimer(self, timeout=self.poll)
        self.timer.start(100)

    def changed(self, name):
        path = os.path.join(self.folder, name)
        try:
            t = os.stat(path).st_mtime_ns
        except FileNotFoundError:
            return None
        if self.seen.get(name) == t:
            return None
        self.seen[name] = t
        return path

    def poll(self):
        try:
            self._poll()
        except OSError:              # a new run empties the folder under our feet: try again next tick (an exception escaping a Qt slot would close the window)
            pass

    def _poll(self):
        for k, view in self.cams.items():
            path = self.changed(f"cam_{k}.jpg")
            if path:
                img = cv2.imread(path)
                if img is not None:
                    view.set_bgr(img)
        procs = [f for f in os.listdir(self.folder) if f.startswith("proc_") and f.endswith(".jpg")] if os.path.isdir(self.folder) else []
        newest = max(procs, key=lambda f: os.stat(os.path.join(self.folder, f)).st_mtime_ns, default=None)
        state = None
        path = self.changed("state.json")
        if path:
            try:
                with open(path) as f:
                    state = json.load(f)
            except (OSError, ValueError):
                state = None
        if state is not None:
            self.state = state
            self.map.set_bgr(top_view(state.get("parts", [])))
            self.log.setPlainText("\n".join(state.get("events", [])))
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())
        if newest and self.changed(newest):
            img = cv2.imread(os.path.join(self.folder, newest))
            if img is not None:
                self.proc.set_bgr(img)
                name = newest[5:-4]
                caption = getattr(self, "state", {}).get("captions", {}).get(name, "")
                self.proc_box.setTitle(f"vision step: {name}  {caption}")


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    d = Dashboard(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rt758_dev/live")
    d.show()
    sys.exit(app.exec_())
