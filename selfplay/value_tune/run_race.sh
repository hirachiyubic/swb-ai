#!/bin/bash
# run_race.sh モデル ログ 局数 [追加の --search]：BOT2（6体中の5番）でランクマ。リーサル読みつき。落ちたら残りの局数で再開
BIN=${BIN:-/home/user/botbin}; cd "$BIN" || exit 1
export SVA_API_KEY="$SVA_USER_KEY" SVA_AGENT_INDEX=5
L=$2; N=$3; touch $L
for k in $(seq 20); do
  n=$(grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' $L); [ $n -ge $N ] && break
  dotnet swbai.dll play --games $((N-n)) --bot teacher --worlds 16 --beam 64 --value-model $1 --value-alpha 0.5 --mulligan nightmare --search lethal_nodes=1000000,lethal_worlds=8,lethal_ms=30000$4 >> $L 2>&1 < /dev/null
  sleep 10
done
n=$(grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' $L); [ $n -ge $N ] && echo ALLDONE >> $L || echo STOPPED >> $L
