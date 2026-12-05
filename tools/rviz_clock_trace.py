"""Read-only replay clock timestamps, used to trim videos to original job time."""
import json
from pathlib import Path
import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock

rclpy.init()
node=Node('astra_video_clock_trace')
stream=Path(sys.argv[1]).open('w')
def receive(message):
    value=message.clock.sec+message.clock.nanosec/1e9
    if value>0:
        stream.write(json.dumps({'wall':time.time(),'clock':value})+'\n');stream.flush()
subscription=node.create_subscription(Clock,'/clock',receive,
    QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT))
try:rclpy.spin(node)
except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
finally:
    stream.close();node.destroy_node()
    if rclpy.ok():rclpy.shutdown()
