#!/bin/bash
# run.sh ログ 局数 モデル [追加の引数…]：落ちたら残りの局数で再開
cd /home/user/swb-ai/csharp
export SVA_API_KEY="$SVA_USER_KEY" SVA_AGENT_INDEX=6
L=$1; N=$2; M=$3; shift 3; touch $L
for k in 1 2 3 4 5 6 7 8; do
  n=$(grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' $L); [ $n -ge $N ] && break
  dotnet /home/user/b/bin/swbai.dll play --games $((N-n)) --bot teacher --worlds 16 --beam 64 --value-model $M --value-alpha 0.5 --search lethal_nodes=1000000,lethal_worlds=8,lethal_ms=30000 --mulligan bishop "$@" >> $L 2>&1 < /dev/null
  sleep 10
done
echo ALLDONE >> $L
