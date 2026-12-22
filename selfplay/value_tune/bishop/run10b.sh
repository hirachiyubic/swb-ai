#!/bin/bash
# run10.sh モデル ログ：10局（通信エラーなどで落ちたら残りの局数で再開）
cd /home/user/swb-ai/csharp
export SVA_API_KEY="$SVA_USER_KEY" SVA_AGENT_INDEX=6
L=$2; touch $L
for k in 1 2 3 4 5 6 7 8; do
  n=$(grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' $L); [ $n -ge 10 ] && break
  dotnet src/SwbAi.Cli/bin/Release/net8.0/swbai.dll play --games $((10-n)) --bot teacher --worlds 16 --beam 64 --value-model $1 --value-alpha 0.5 --search lethal_nodes=1000000,lethal_worlds=8,lethal_ms=30000 >> $L 2>&1 < /dev/null
  sleep 10
done
echo ALLDONE >> $L
