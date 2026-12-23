#!/bin/bash
# run_lap.sh BOTフォルダ モデル ログ 局数 エージェント番号 マリガン表 [探索の追加設定]
# ランクマを決めた局数だけ回す。落ちたら残りの局数で再開し、終わったら ALLDONE を書く。局数はログの中の終わった対局で数える
cd "$1" || exit 1
export SVA_API_KEY="$SVA_USER_KEY" SVA_AGENT_INDEX=$5
L=$3; N=$4; touch "$L"
done_n() { grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' "$L"; }
for _ in $(seq 20); do
  n=$(done_n); [ "$n" -ge "$N" ] && break
  dotnet swbai.dll play --games $((N-n)) --bot teacher --worlds 16 --beam 64 --value-model "$2" --value-alpha 0.5 --mulligan "$6" --state-dir "${L%/*}/states" \
    --search "lethal_nodes=1000000,lethal_worlds=8,lethal_ms=30000$7" >> "$L" 2>&1 < /dev/null
  sleep 10
done
[ "$(done_n)" -ge "$N" ] && echo ALLDONE >> "$L" || echo STOPPED >> "$L"
