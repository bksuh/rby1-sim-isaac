#!/bin/bash
# RViz view of the wrist-camera candidates (robot at the insertion pre-pose). Own ROS domain: does not touch other ROS work on this machine.
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=77
HERE="$(cd "$(dirname "$0")" && pwd)"
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$(cat "$HERE/rby1_abs.urdf")" &
RSP=$!
/usr/bin/python3 "$HERE/show_cams.py" "$@" &          # launch.sh stereo.json: the stereo rig (make_stereo.py), no bracket tuner
SHOW=$!
[ -z "$1" ] && { /usr/bin/python3 "$HERE/tune_cam.py" & TUNE=$!; }
rviz2 -d "$HERE/view.rviz"
kill $RSP $SHOW $TUNE 2>/dev/null
