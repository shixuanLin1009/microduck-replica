#!/usr/bin/env bash
# Train, score, export and film the HD-1910 skills in Isaac Lab, one after another.
#
#   bash scripts/train_skills.sh                        # all skills but the tossed flips
#   bash scripts/train_skills.sh hop backtumble:3000    # chosen skills, optionally :iterations
#   ENVS=64 bash scripts/train_skills.sh hop:5          # smoke test
#
# ISAACLAB is the Isaac Lab folder (default ~/IsaacLab-3.1); its runs go to logs/rsl_rl there.
# This checkout's src comes first in PYTHONPATH, so nothing has to be installed from it.
# Results go to $OUT (default logs/skills): <skill>.onnx, .json, .mp4 and .log.
# A failed skill is reported and the queue continues with the next one.
set -uo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
ISAACLAB=${ISAACLAB:-$HOME/IsaacLab-3.1}
ENVS=${ENVS:-4096}
OUT=$(realpath -m "${OUT:-$here/logs/skills}")
export PYTHONPATH="$here/src"
mkdir -p "$OUT"
cd "$ISAACLAB" || exit 1
python=.venv/bin/python

declare -A TASK=(
  [hop]=Hop [backflip]=Backflip [frontflip]=FrontFlip [dance]=Dance
  [backtumble]=BackTumble [fronttumble]=FrontTumble
  [standup]=StandUp [kick-right]=KickRight [kick-left]=KickLeft
)
declare -A RUNS=(
  [hop]=hop [backflip]=backflip [frontflip]=frontflip [dance]=dance
  [backtumble]=back_tumble [fronttumble]=front_tumble
  [standup]=standup [kick-right]=kick_right [kick-left]=kick_left
)
[ $# -gt 0 ] || set -- hop backtumble fronttumble dance standup kick-right kick-left

failed=0
for item in "$@"; do
  skill=${item%%:*} budget=()
  [[ $item == *:* ]] && budget=(--max_iterations "${item##*:}")
  task="Replica-${TASK[$skill]:?unknown skill $skill}-Flat-MicroDuck-HD1910FT"
  runs="logs/rsl_rl/microduck_hd1910ft_${RUNS[$skill]}"
  log="$OUT/$skill.log"
  started=$(mktemp)
  echo "[$(date +%T)] $skill: training with $ENVS environments"
  if .venv/bin/isaaclab train --task "$task" --rl_library rsl_rl --num_envs "$ENVS" "${budget[@]}" >"$log" 2>&1 &&
    ckpt=$(find "$runs" -name 'model_*.pt' -newer "$started" | sort -V | tail -1) && [ -n "$ckpt" ] &&
    $python "$here/scripts/skill_eval.py" "$skill" "$ckpt" --json "$OUT/$skill.json" --onnx "$OUT/$skill.onnx" >>"$log" 2>&1; then
    echo "[$(date +%T)] $skill: $ckpt"
    grep '^RESULT' "$log" | tail -1
    $python "$here/scripts/skill_eval.py" "$skill" "$ckpt" --num_envs 1 --video "$OUT/$skill.mp4" >>"$log" 2>&1 ||
      echo "[$(date +%T)] $skill: video failed, see $log"
  else
    echo "[$(date +%T)] $skill: FAILED, see $log"
    failed=1
  fi
  rm -f "$started"
done
exit $failed
