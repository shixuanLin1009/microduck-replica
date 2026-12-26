#!/usr/bin/env bash
# Train, export, evaluate and film the HD-1910 skills one after another.
#
#   bash scripts/train_skills.sh                         # all skills
#   bash scripts/train_skills.sh hop:5000 dance:7000     # chosen skill:iterations
#   ENVS=64 bash scripts/train_skills.sh hop:5           # smoke test
#
# Results go to $OUT (default logs/skills): <skill>.onnx, .json, .mp4, .log.
# A failed skill is reported and the queue continues with the next one.
set -uo pipefail
cd "$(dirname "$0")/.."
ENVS=${ENVS:-4096}
OUT=${OUT:-logs/skills}
mkdir -p "$OUT"

declare -A TASK=(
  [hop]=Hop [backflip]=Backflip [frontflip]=FrontFlip [dance]=Dance
  [standup]=StandUp [kick-right]=BallKickRight [kick-left]=BallKickLeft
)
[ $# -gt 0 ] || set -- hop:5000 backflip:6000 frontflip:6000 dance:7000 standup:6000 kick-right:3000 kick-left:3000

failed=0
for item in "$@"; do
  skill=${item%%:*} iters=${item##*:}
  name=${TASK[$skill]:?unknown skill $skill}
  task="Mjlab-$name-Flat-MicroDuck-HD1910FT"
  runs="logs/rsl_rl/microduck_hd1910ft_${name,,}"
  log="$OUT/$skill.log"
  echo "[$(date +%T)] $skill: $iters iterations, $ENVS envs"
  if uv run train "$task" --env.scene.num-envs "$ENVS" --agent.max-iterations "$iters" >"$log" 2>&1 &&
    run=$(ls -td "$runs"/*/ | head -1) &&
    ckpt=$(ls "$run"model_*.pt | sort -V | tail -1) &&
    uv run scripts/export.py "$task" --checkpoint-file "$ckpt" --onnx-file "$OUT/$skill.onnx" --num-envs 1 >>"$log" 2>&1 &&
    uv run scripts/skill_eval.py "$skill" "$OUT/$skill.onnx" --json "$OUT/$skill.json" >>"$log" 2>&1; then
    echo "[$(date +%T)] $skill: $ckpt"
    grep '^RESULT' "$log" | tail -1
    MUJOCO_GL=egl uv run scripts/skill_eval.py "$skill" "$OUT/$skill.onnx" --num-envs 4 --video "$OUT/$skill.mp4" >>"$log" 2>&1 ||
      echo "[$(date +%T)] $skill: video failed, see $log"
  else
    echo "[$(date +%T)] $skill: FAILED, see $log"
    failed=1
  fi
done
exit $failed
