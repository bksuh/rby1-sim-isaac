"""Slider tool for the wrist-camera bracket: moving a slider moves the camera frame (TF cam_custom_left / cam_custom_right on ee_left / ee_right, mirrored) and its view
frustum (magenta) in RViz at once; "Render in the sim" shoots the wrist views with this bracket in the running Isaac Sim (dev_server: camview.py) and shows them here.
Runs beside show_cams.py (same ROS domain).   source /opt/ros/jazzy/setup.bash; ROS_DOMAIN_ID=77 python3 final/rviz/tune_cam.py"""
import math
import os
import subprocess
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped
from PyQt5 import QtCore, QtGui, QtWidgets
from rclpy.qos import DurabilityPolicy, QoSProfile
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FX, W, H, DEPTH = 305.3, 640, 480, 0.15
SLIDERS = [("lateral from the tool axis [mm]", "y", 20, 140, 90), ("ahead of the wrist [mm]", "z", 20, 150, 70),
           ("along the fingers' axis [mm]", "x", -60, 60, 0), ("tilt in towards the axis [deg]", "tilt", 0, 60, 30)]


def bracket(side, x, y, z, tilt):
    """Optical axes (x right, y down, z forward) and position in the wrist (ee) frame; the left side mirrors y. Same formula as camview.bracket / rig.py."""
    pos = np.array([x, y if side == "right" else -y, -z])
    tool = np.array([0, 0, -1.0])
    inward = -np.array([pos[0], pos[1], 0.0])
    inward /= max(np.linalg.norm(inward), 1e-9)
    t = math.radians(tilt)
    zc = math.cos(t) * tool + math.sin(t) * inward
    xc = np.array([1.0, 0, 0]) - zc[0] * zc
    xc /= np.linalg.norm(xc)
    return np.column_stack((xc, np.cross(zc, xc), zc)), pos


def quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


class Tuner(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        rclpy.init()
        self.node = rclpy.create_node("tune_cam")
        self.tf = StaticTransformBroadcaster(self.node)
        self.mk = self.node.create_publisher(MarkerArray, "cam_custom", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.setWindowTitle("wrist camera bracket")
        lay = QtWidgets.QVBoxLayout(self)
        self.vals, self.labels = {}, {}
        for title, key, lo, hi, init in SLIDERS:
            row = QtWidgets.QHBoxLayout()
            lab = QtWidgets.QLabel()
            s = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=lo, maximum=hi, value=init)
            s.valueChanged.connect(lambda v, k=key: self.changed(k, v))
            row.addWidget(QtWidgets.QLabel(title), 2)
            row.addWidget(s, 4)
            row.addWidget(lab, 1)
            lay.addLayout(row)
            self.vals[key], self.labels[key] = init, lab
        self.readout = QtWidgets.QLabel()
        lay.addWidget(self.readout)
        btn = QtWidgets.QPushButton("Render in the sim (wrist views with this bracket)")
        btn.clicked.connect(self.render)
        lay.addWidget(btn)
        self.image = QtWidgets.QLabel("no render yet")
        self.image.setMinimumSize(640, 480)
        lay.addWidget(self.image)
        self.proc = None
        self.publish()
        self.timer = QtCore.QTimer(self, timeout=self.spin)
        self.timer.start(50)

    def changed(self, key, v):
        self.vals[key] = v
        self.publish()

    def publish(self):
        v = self.vals
        for k, lab in self.labels.items():
            lab.setText(str(v[k]))
        x, y, z, tilt = v["x"] / 1000, v["y"] / 1000, v["z"] / 1000, v["tilt"]
        self.readout.setText(f"right bracket: pos = ({x:.3f}, {y:.3f}, {-z:.3f}) m in ee_right, tilt {tilt} deg   (left mirrors y)")
        tfs, arr = [], MarkerArray()
        hx, hy = W / 2 / FX * DEPTH, H / 2 / FX * DEPTH
        corners = [(-hx, -hy, DEPTH), (hx, -hy, DEPTH), (hx, hy, DEPTH), (-hx, hy, DEPTH)]
        for i, side in enumerate(("left", "right")):
            R, p = bracket(side, x, y, z, tilt)
            t = TransformStamped()
            t.header.stamp = self.node.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = f"ee_{side}", f"cam_custom_{side}"
            t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(c) for c in p)
            qx, qy, qz, qw = quat(R)
            t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = qx, qy, qz, qw
            tfs.append(t)
            m = Marker()
            m.header.frame_id = f"cam_custom_{side}"
            m.ns, m.id, m.type, m.action = "custom", i, Marker.LINE_LIST, Marker.ADD
            m.scale.x = 0.003
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.1, 1.0, 1.0
            m.pose.orientation.w = 1.0
            pts = []
            for c in corners:
                pts += [(0, 0, 0), c]
            for a, b in zip(corners, corners[1:] + corners[:1]):
                pts += [a, b]
            m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in pts]
            arr.markers.append(m)
        self.tf.sendTransform(tfs)
        self.mk.publish(arr)

    def spin(self):
        rclpy.spin_once(self.node, timeout_sec=0)
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None
            pix = QtGui.QPixmap("/tmp/rt758_dev/camview_custom.png")
            if not pix.isNull():
                self.image.setPixmap(pix.scaled(960, 720, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
            else:
                self.image.setText("render failed (is final/dev_server.py running?)")

    def render(self):
        if self.proc is not None:
            return
        v = self.vals
        self.image.setText("rendering in Isaac Sim ...")
        pos = f"{v['x'] / 1000:.4f},{v['y'] / 1000:.4f},{-v['z'] / 1000:.4f}"
        env = {k: val for k, val in os.environ.items() if not k.startswith(("PYTHON", "ROS", "AMENT", "LD_LIBRARY"))}
        self.proc = subprocess.Popen(["/usr/bin/python3", os.path.join(ROOT, "final", "dev_job.py"), os.path.join(ROOT, "final", "camview.py"), "--bench",
                                      "--arg", "candidates=1", "--arg", f"pos={pos}", "--arg", f"tilt={v['tilt']}"], env=env, cwd=ROOT)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    w = Tuner()
    w.show()
    sys.exit(app.exec_())
