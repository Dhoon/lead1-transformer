#!/bin/bash
# 5080 서버 Slurm 작업: 학습 1개 fold + best/last Threshold 곡선. GPU 작업은 이 스크립트로 큐에만 넣는다.
# 사용: mkdir -p runs/<실행이름>
#       sbatch -J <실행이름> -o runs/<실행이름>/fold0.log scripts/job.sh configs/<config>.yaml 0
set -o pipefail
CONFIG=$1
FOLD=$2
cd "$SLURM_SUBMIT_DIR" || exit 1
. ~/venvs/torch/bin/activate
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
ts() { while IFS= read -r l; do echo "$(date '+%m-%d %H:%M:%S') $l"; done; }

run() {
    echo "job $SLURM_JOB_ID commit $(git rev-parse --short HEAD) config $CONFIG fold $FOLD"
    python -m src.train.train_supervised --config "$CONFIG" --fold "$FOLD" || return 1
    OUT=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))['output_dir'])" "$CONFIG")/fold$FOLD
    # 평가 기본 Window = eval.window_days의 첫 값
    WINDOW=$(python -c "import sys, yaml; w = yaml.safe_load(open(sys.argv[1], encoding='utf-8'))['eval']['window_days']; print(w[0] if isinstance(w, list) else w)" "$CONFIG")
    python -m src.eval.threshold_curve "$OUT/best.pt" "$OUT/last.pt" --window "$WINDOW"
}
run 2>&1 | ts
code=$?
echo "exit=$code" | ts
exit $code
