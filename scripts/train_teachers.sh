#!/usr/bin/env bash
# Train one teacher per scene (G1HoticeTeacher: dual-agent, privileged observation).
#
#   bash scripts/train_teachers.sh data/assets/TypiObs/bend        # one scene
#   bash scripts/train_teachers.sh $(cat scripts/scenes_train75.txt)   # all 75 (one after another)
#
# Each teacher is written to data/logs/my_teachers/<Pool>_<scene>/, the same layout as the
# released teachers in data/logs/teachers/. Extra train_ppo.py flags can be set in EXTRA_ARGS,
# e.g. EXTRA_ARGS="--seed 1".
set -euo pipefail
cd "$(dirname "$0")/.."

[[ $# -gt 0 ]] || { echo "usage: $0 <scene folder>..." >&2; exit 1; }

for scene in "$@"; do
  name=$(echo "${scene#data/assets/}" | tr '/' '_')
  # Number of evaluation rounds of the released teachers.
  evals=6
  [[ $scene == *RealObs* ]] && evals=11
  python train_ppo.py --task G1HoticeTeacher --obs-path "$scene" \
    --run-name "my_teachers/$name" --num-evals "$evals" ${EXTRA_ARGS:-}
done
