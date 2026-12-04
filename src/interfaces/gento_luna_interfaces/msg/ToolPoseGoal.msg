# Cartesian target for one configured Finger TCP.
string link_name
geometry_msgs/PoseStamped pose

# Positive tolerances in metres and radians. They may be looser, but not
# stricter, than the planner server's configured tolerances.
float64 position_tolerance
float64 orientation_tolerance
