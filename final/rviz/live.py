"""RViz live view of the simulator (no GUI needed): polls the JSON that final/rviz_live.py writes and publishes the joint states, every part as its CAD mesh at the
true pose (yellow socket / blue peg), estimates as green meshes, the bin slots as green guides (footprint, cross, a vertical line up to where the hand comes from)
and a status line.  source /opt/ros/jazzy/setup.bash; ROS_DOMAIN_ID=77 python3 final/rviz/live.py   (launch.sh live)"""
import json
import os

import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image, JointState, PointCloud2, PointField
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray

from show_cams import quat_from_R

PATH = os.environ.get("RT758_RVIZ_LIVE", "/tmp/rt758_dev/live.json")
BLOCKS = os.environ.get("RT758", "/home/hyoseok/rt758-assembly") + "/sim/blocks"
FOOT = (0.084, 0.066)          # socket footprint (body x along base x in the slot)
GREEN = (0.1, 0.95, 0.2)


def pose_of(m, T):
    m.pose.position.x, m.pose.position.y, m.pose.position.z = T[0][3], T[1][3], T[2][3]
    x, y, z, w = quat_from_R([row[:3] for row in T[:3]])
    m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = x, y, z, w


class Live(Node):
    def __init__(self):
        super().__init__("rt758_live")
        self.js = self.create_publisher(JointState, "joint_states", 10)
        self.mk = self.create_publisher(MarkerArray, "live_markers", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.stamp, self.data = None, {}
        self.cloud_pub = self.create_publisher(PointCloud2, "stereo_cloud", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.img_pub = self.create_publisher(Image, "head_cam/image", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.img_stamp = None
        self.cloud_stamp = None
        self.create_timer(0.1, self.tick)

    def marker(self, ns, i, typ, color, a=1.0):
        m = Marker()
        m.header.frame_id = "base"
        m.ns, m.id, m.type, m.action = ns, i, typ, Marker.ADD
        m.color.r, m.color.g, m.color.b = color
        m.color.a = a
        m.pose.orientation.w = 1.0
        return m

    def markers(self):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        i = 0
        for name, (x, y, z) in self.data.get("slots", {}).items():
            hx, hy = FOOT[0] / 2, FOOT[1] / 2
            m = self.marker("slot", i, Marker.LINE_LIST, GREEN)
            m.scale.x = 0.003
            sq = [(x - hx, y - hy), (x + hx, y - hy), (x + hx, y + hy), (x - hx, y + hy)]
            pts = []
            for a, b in zip(sq, sq[1:] + sq[:1]):
                pts += [(*a, z + 0.001), (*b, z + 0.001)]
            pts += [(x - hx, y, z + 0.001), (x + hx, y, z + 0.001), (x, y - hy, z + 0.001), (x, y + hy, z + 0.001), (x, y, z), (x, y, z + 0.25)]
            m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in pts]
            arr.markers.append(m)
            t = self.marker("slot_label", i, Marker.TEXT_VIEW_FACING, GREEN)
            t.pose.position.x, t.pose.position.y, t.pose.position.z = x, y, z + 0.27
            t.scale.z = 0.02
            t.text = f"{name}_slot"
            arr.markers.append(t)
            i += 1
        labels = self.data.get("labels", {})
        for group, color, alpha in (("parts", None, 1.0), ("est", GREEN, 0.5), ("targets", GREEN, 0.25)):
            for name, T in self.data.get(group, {}).items():
                part = name if os.path.isdir(f"{BLOCKS}/{name}") else name.split(":")[0]
                kind = part.rsplit("_", 1)[-1]
                col = color or ((0.95, 0.8, 0.3) if kind == "socket" else (0.2, 0.5, 0.95))
                if os.path.isdir(f"{BLOCKS}/{part}"):
                    m = self.marker(group, i, Marker.MESH_RESOURCE, col, alpha)
                    m.mesh_resource = f"file://{BLOCKS}/{part}/body.stl"
                    m.scale.x = m.scale.y = m.scale.z = 1.0
                    pose_of(m, T)
                else:                                                   # shape unknown: the body box only
                    m = self.marker(group, i, Marker.CUBE, (1.0, 0.4, 0.1), 0.5)
                    m.scale.x, m.scale.y, m.scale.z = (0.084, 0.066, 0.039) if kind == "socket" else (0.072, 0.054, 0.021)
                    pose_of(m, T)
                arr.markers.append(m)
                i += 1
                if group == "est":                                          # its pose as a frame: x red, y green, z blue, 5 cm
                    for ax, col in ((0, (1.0, 0.15, 0.15)), (1, (0.15, 1.0, 0.15)), (2, (0.2, 0.4, 1.0))):
                        a_ = self.marker("est_axes", i, Marker.ARROW, col, 1.0)
                        o = [T[0][3], T[1][3], T[2][3]]
                        tip = [o[k] + 0.05 * T[k][ax] for k in range(3)]
                        a_.points = [Point(x=float(o[0]), y=float(o[1]), z=float(o[2])), Point(x=float(tip[0]), y=float(tip[1]), z=float(tip[2]))]
                        a_.scale.x, a_.scale.y, a_.scale.z = 0.004, 0.008, 0.01
                        arr.markers.append(a_)
                        i += 1
                if group == "est" and name in labels:                       # what the scan made of it, over it
                    t = self.marker("est_label", i, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0) if not labels[name].startswith("unknown") else (1.0, 0.5, 0.2))
                    t.pose.position.x, t.pose.position.y, t.pose.position.z = T[0][3], T[1][3], T[2][3] + 0.09
                    t.scale.z = 0.016
                    t.text = labels[name].replace(", ", ",").replace(" ", "_")     # RViz2 spreads words apart on spaces
                    arr.markers.append(t)
                    i += 1
        prog = int(self.data.get("progress", 0))
        for side, pts in self.data.get("paths", {}).items():               # planned hand paths, Tesla style: a ribbon ahead, the travelled part grey
            if len(pts) < 2:
                continue
            base = (0.1, 0.8, 1.0) if side == "left" else (1.0, 0.45, 0.9)
            m = self.marker("path", i, Marker.LINE_STRIP, base, 0.9)
            m.scale.x = 0.008
            from std_msgs.msg import ColorRGBA
            for k, (x, y, z) in enumerate(pts):
                m.points.append(Point(x=float(x), y=float(y), z=float(z)))
                u = k / (len(pts) - 1)
                if k < prog:
                    m.colors.append(ColorRGBA(r=0.45, g=0.45, b=0.45, a=0.5))
                else:
                    m.colors.append(ColorRGBA(r=base[0] * (1 - 0.5 * u) + 0.5 * u, g=base[1], b=base[2] * (1 - 0.3 * u), a=0.95))
            arr.markers.append(m)
            i += 1
            for k in range(0, len(pts), max(1, len(pts) // 8)):            # waypoint beads
                b_ = self.marker("path_wp", i, Marker.SPHERE, base, 0.8 if k >= prog else 0.25)
                b_.pose.position.x, b_.pose.position.y, b_.pose.position.z = pts[k]
                b_.scale.x = b_.scale.y = b_.scale.z = 0.014
                arr.markers.append(b_)
                i += 1
            g_ = self.marker("path_goal", i, Marker.SPHERE, (0.2, 1.0, 0.3), 0.9)
            g_.pose.position.x, g_.pose.position.y, g_.pose.position.z = pts[-1]
            g_.scale.x = g_.scale.y = g_.scale.z = 0.025
            arr.markers.append(g_)
            i += 1
        for name, (x, y, z) in self.data.get("stations", {}).items():      # turning stations
            c = self.marker("station", i, Marker.CYLINDER, (0.2, 0.9, 1.0), 0.35)
            c.pose.position.x, c.pose.position.y, c.pose.position.z = x, y, z + 0.001
            c.scale.x = c.scale.y = 0.06
            c.scale.z = 0.002
            arr.markers.append(c)
            i += 1
        if self.data.get("note"):
            t = self.marker("note", i, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0))
            t.pose.position.x, t.pose.position.y, t.pose.position.z = 0.3, 0.0, 1.7
            t.scale.z = 0.04
            t.text = self.data["note"].replace(" ", "_")
            arr.markers.append(t)
        return arr

    def tick(self):
        try:
            st = os.stat(PATH).st_mtime
            if st != self.stamp:
                self.data, self.stamp = json.load(open(PATH)), st
                self.mk.publish(self.markers())
        except (OSError, ValueError):
            pass
        cpath = os.path.join(os.path.dirname(PATH), "cloud.npy")
        try:
            st = os.stat(cpath).st_mtime
            if st != self.cloud_stamp:
                import numpy as np
                pts = np.load(cpath)
                self.cloud_stamp = st
                fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "rgb"))]
                self.cloud_pub.publish(PointCloud2(header=Header(frame_id="base", stamp=self.get_clock().now().to_msg()), height=1, width=len(pts), fields=fields,
                                                   is_bigendian=False, point_step=16, row_step=16 * len(pts), data=pts.astype(np.float32).tobytes(), is_dense=True))
        except (OSError, ValueError):
            pass
        ipath = os.path.join(os.path.dirname(PATH), "head.npy")         # the head camera image of the last look, estimates drawn on it
        try:
            st = os.stat(ipath).st_mtime
            if st != self.img_stamp:
                import numpy as np
                im = np.load(ipath)
                self.img_stamp = st
                self.img_pub.publish(Image(header=Header(frame_id="head", stamp=self.get_clock().now().to_msg()), height=im.shape[0], width=im.shape[1],
                                           encoding="rgb8", is_bigendian=0, step=3 * im.shape[1], data=np.ascontiguousarray(im, np.uint8).tobytes()))
        except (OSError, ValueError):
            pass
        q = self.data.get("q")
        if q:
            js = JointState()
            js.header.stamp = self.get_clock().now().to_msg()
            js.name = list(q)
            js.position = [float(v) for v in q.values()]
            self.js.publish(js)


def main():
    rclpy.init()
    rclpy.spin(Live())


if __name__ == "__main__":
    main()
