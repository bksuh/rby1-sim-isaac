"""Publishes the head stereo depth saved by stereo_view.py as coloured point clouds in the base frame: /stereo_cloud (FoundationStereo) and /gt_cloud (Isaac truth),
latched, so RViz (launch.sh stereo.json) shows them next to the camera frames.
  source /opt/ros/jazzy/setup.bash; ROS_DOMAIN_ID=77 python3 final/rviz/pub_cloud.py [/tmp/rt758_dev/stereo_view.npz]"""
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header


def cloud(depth, rgb, K, T, step=2, zmax=1.2):
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[v, u]
    ok = np.isfinite(z) & (z < zmax)
    u, v, z = u[ok], v[ok], z[ok]
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ T[:3, :3].T + T[:3, 3]
    c = rgb[v, u].astype(np.uint32)
    packed = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
    return np.column_stack([p.astype(np.float32), packed])


def message(pts, stamp):
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "rgb"))]
    return PointCloud2(header=Header(frame_id="base", stamp=stamp), height=1, width=len(pts), fields=fields, is_bigendian=False, point_step=16,
                       row_step=16 * len(pts), data=pts.tobytes(), is_dense=True)


def main():
    d = np.load(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rt758_dev/stereo_view.npz")
    rclpy.init()
    node = Node("pub_cloud")
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    now = node.get_clock().now().to_msg()
    for topic, key in (("stereo_cloud", "depth"), ("gt_cloud", "gt")):
        pts = cloud(d[key], d["left"], d["K"], d["T_cam"])
        node.create_publisher(PointCloud2, topic, latched).publish(message(pts, now))
        print(topic, len(pts), "points")
    rclpy.spin(node)


if __name__ == "__main__":
    main()
