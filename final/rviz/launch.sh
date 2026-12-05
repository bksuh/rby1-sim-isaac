#!/bin/bash
# RViz view of the wrist-camera candidates (robot at the insertion pre-pose). Own ROS domain: does not touch other ROS work on this machine.
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-78}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CHECKOUT="$(cd "$HERE/../.." && pwd)"
export RT758="${RT758:-$CHECKOUT/runtime/course}"
export RT758_OUT="${RT758_OUT:-$CHECKOUT/runs/live}"
export RT758_RVIZ_LIVE="${RT758_RVIZ_LIVE:-$RT758_OUT/live.json}"
ros2 run robot_state_publisher robot_state_publisher --ros-args -p robot_description:="$(cat "$HERE/rby1_abs.urdf")" &
RSP=$!
trap 'kill "$RSP" ${SHOW:-} ${TUNE:-} 2>/dev/null || true' EXIT INT TERM
if [ "$1" = "live" ]; then                              # launch.sh live: the simulator as it runs (rviz_live.py writes), stereo rig frames, slot guides
  RT758_LIVE_Q=1 /usr/bin/python3 "$HERE/show_cams.py" stereo.json &
  SHOW=$!
  /usr/bin/python3 "$HERE/live.py" &
  TUNE=$!
  rviz2 -d "$HERE/stereo.rviz"
else
/usr/bin/python3 "$HERE/show_cams.py" "$@" &          # launch.sh stereo.json: the stereo rig (make_stereo.py), no bracket tuner
SHOW=$!
[ -z "$1" ] && { /usr/bin/python3 "$HERE/tune_cam.py" & TUNE=$!; }
rviz2 -d "$HERE/view.rviz"
fi
kill $RSP $SHOW $TUNE 2>/dev/null
