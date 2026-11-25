"""RViz view of the wrist-camera bracket candidates: joint states for the insertion pre-pose, a static TF frame per candidate camera on the gripper links (ee_left / ee_right),
a view frustum per camera (colour per candidate) and the held peg / socket as boxes. Data from scene.json (written from the Isaac-side kinematics).
  source /opt/ros/jazzy/setup.bash; ROS_DOMAIN_ID=77 python3 final/rviz/show_cams.py     (final/rviz/launch.sh starts this, robot_state_publisher and rviz2)"""
import json
import math
import os

import rclpy
from geometry_msgs.msg import Point, TransformStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"O": (0.6, 0.6, 0.6), "A": (1.0, 0.5, 0.0), "D": (0.1, 0.5, 1.0), "E": (0.1, 0.8, 0.2)}
FX, W, H, DEPTH = 305.3, 640, 480, 0.12            # wrist camera intrinsics; frustum drawn 12 cm deep


def quat_from_R(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s, 0.25 * s)
    i = max(range(3), key=lambda k: R[k][k])
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i][i] - R[j][j] - R[k][k]) * 2
    q = [0, 0, 0, 0]
    q[i] = 0.25 * s
    q[j] = (R[j][i] + R[i][j]) / s
    q[k] = (R[k][i] + R[i][k]) / s
    q[3] = (R[k][j] - R[j][k]) / s
    return tuple(q)


class Show(Node):
    def __init__(self):
        super().__init__("show_cams")
        self.data = json.load(open(os.path.join(HERE, "scene.json")))
        self.js = self.create_publisher(JointState, "joint_states", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.mk = self.create_publisher(MarkerArray, "cam_markers", latched)
        self.tf = StaticTransformBroadcaster(self)
        tfs = []
        for name, c in self.data["cams"].items():
            tfs.append(self.transform(c["parent"], f"cam_{name}", c["R"], c["p"]))
        for kind, p in self.data["parts"].items():
            T = p["T"]
            tfs.append(self.transform(p["parent"], f"held_{kind}", [row[:3] for row in T[:3]], [T[0][3], T[1][3], T[2][3]]))
        self.tf.sendTransform(tfs)
        self.mk.publish(self.markers())
        self.create_timer(0.1, self.tick)

    def transform(self, parent, child, R, p):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id, t.child_frame_id = parent, child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p
        x, y, z, w = quat_from_R(R)
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = x, y, z, w
        return t

    def markers(self):
        arr, i = MarkerArray(), 0
        hx, hy = W / 2 / FX * DEPTH, H / 2 / FX * DEPTH
        corners = [(-hx, -hy, DEPTH), (hx, -hy, DEPTH), (hx, hy, DEPTH), (-hx, hy, DEPTH)]
        for name in self.data["cams"]:
            cand = name.split("_")[0]
            m = Marker()
            m.header.frame_id = f"cam_{name}"
            m.ns, m.id, m.type, m.action = "frustum", i, Marker.LINE_LIST, Marker.ADD
            m.scale.x = 0.002
            m.color.r, m.color.g, m.color.b = COLORS[cand]
            m.color.a = 1.0
            m.pose.orientation.w = 1.0
            pts = []
            for c in corners:
                pts += [(0, 0, 0), c]
            for a, b in zip(corners, corners[1:] + corners[:1]):
                pts += [a, b]
            m.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in pts]
            arr.markers.append(m)
            i += 1
            t = Marker()
            t.header.frame_id = f"cam_{name}"
            t.ns, t.id, t.type, t.action = "label", i, Marker.TEXT_VIEW_FACING, Marker.ADD
            t.pose.position.z = -0.015
            t.pose.orientation.w = 1.0
            t.scale.z = 0.02
            t.color.r, t.color.g, t.color.b = COLORS[cand]
            t.color.a = 1.0
            t.text = cand
            arr.markers.append(t)
            i += 1
        for kind, size, col in (("socket", (0.084, 0.066, 0.039), (0.95, 0.8, 0.3)), ("peg", (0.072, 0.054, 0.021), (0.2, 0.5, 0.9))):
            m = Marker()
            m.header.frame_id = f"held_{kind}"
            m.ns, m.id, m.type, m.action = "part", i, Marker.CUBE, Marker.ADD
            m.pose.position.z = size[2] / 2
            m.pose.orientation.w = 1.0
            m.scale.x, m.scale.y, m.scale.z = size
            m.color.r, m.color.g, m.color.b = col
            m.color.a = 0.8
            arr.markers.append(m)
            i += 1
            if kind == "peg":                                  # a generic pin
                p = Marker()
                p.header.frame_id = "held_peg"
                p.ns, p.id, p.type, p.action = "part", i, Marker.CYLINDER, Marker.ADD
                p.pose.position.z = 0.021 + 0.015
                p.pose.orientation.w = 1.0
                p.scale.x = p.scale.y = 0.03
                p.scale.z = 0.03
                p.color.r, p.color.g, p.color.b = col
                p.color.a = 0.8
                arr.markers.append(p)
                i += 1
        return arr

    def tick(self):
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(self.data["q"])
        js.position = [self.data["q"][n] for n in js.name]
        self.js.publish(js)


def main():
    rclpy.init()
    rclpy.spin(Show())


if __name__ == "__main__":
    main()
