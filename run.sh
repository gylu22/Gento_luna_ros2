#!/usr/bin/env bash

############### single arm pickup and place ######################


# set -eo pipefail

# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# # 1. Activate conda environment
# if [[ -f "/home/kk/miniconda3/etc/profile.d/conda.sh" ]]; then
#   source "/home/kk/miniconda3/etc/profile.d/conda.sh"
# elif command -v conda >/dev/null 2>&1; then
#   source "$(conda info --base)/etc/profile.d/conda.sh"
# else
#   echo "Error: conda not found." >&2
#   exit 1
# fi
# conda activate pt210

# # 2. Source ROS 2 Humble and workspace setup
# source /opt/ros/humble/setup.bash
# source "${SCRIPT_DIR}/install/setup.bash"

# # 3. Run single-object pick-and-place task (auto multi-candidate)
# exec ros2 run gento_luna_manipulation pick_and_place_client \
#   --object-name target_cube \
#   --tool-frame Arm_L_Finger_TCP \
#   --frame-id base_Link \
#   --auto-candidates \
#   --approach-axis y \
#   --approach-offset 0.15 \
#   --lift-offset 0.0 0.0 0.26 \
#   --place-pose 0.15 0.85 1.05 0.7071068 0.7071068 0.0 0.0 \
#   --pre-place-offset 0.0 0.0 0.12 \
#   --retreat-offset 0.0 0.0 0.12 \
#   "$@"



# ########## seq single arm pickup and place mutiple rounds #########

# set -eo pipefail

# SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# # 1. Activate conda environment
# if [[ -f "/home/kk/miniconda3/etc/profile.d/conda.sh" ]]; then
#   source "/home/kk/miniconda3/etc/profile.d/conda.sh"
# elif command -v conda >/dev/null 2>&1; then
#   source "$(conda info --base)/etc/profile.d/conda.sh"
# else
#   echo "Error: conda not found." >&2
#   exit 1
# fi
# conda activate pt210

# # 2. Source ROS 2 Humble and workspace setup
# source /opt/ros/humble/setup.bash
# source "${SCRIPT_DIR}/install/setup.bash"

# # 3. Run sequential multi-cube pick-and-place demo
# exec ros2 run gento_luna_manipulation multi_pick_and_place_client "$@"

########### dual arm pickup and place once ############################


set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -f "/home/kk/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "/home/kk/miniconda3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  echo "Error: conda not found." >&2
  exit 1
fi
conda activate pt210

source /opt/ros/humble/setup.bash
source "${SCRIPT_DIR}/install/setup.bash"

exec ros2 run gento_luna_manipulation dual_arm_pick_place_client "$@"