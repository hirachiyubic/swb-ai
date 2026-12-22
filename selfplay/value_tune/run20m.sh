#!/bin/bash
# run20m.sh モデル ログ [前のログ]：BOT2で20局（クラス別マリガンつき。落ちたら残りの局数で再開。前のログがあれば終わるまで待つ）
[ -n "$3" ] && while ! grep -q ALLDONE $3; do sleep 5; done
cd /home/user/swb-ai/csharp
export SVA_API_KEY="$SVA_USER_KEY" SVA_AGENT_INDEX=5
L=$2; touch $L
for k in 1 2 3 4 5 6 7 8 9 10; do
  n=$(grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' $L); [ $n -ge 20 ] && break
  dotnet src/SwbAi.Cli/bin/Release/net8.0/swbai.dll play --games $((20-n)) --bot teacher --worlds 16 --beam 64 --value-model $1 --value-alpha 0.5 --mulligan nightmare --search lethal_nodes=1000000,lethal_worlds=8,lethal_ms=30000 >> $L 2>&1 < /dev/null
  sleep 10
done
n=$(grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' $L); [ $n -ge 20 ] && echo ALLDONE >> $L || echo STOPPED >> $L
