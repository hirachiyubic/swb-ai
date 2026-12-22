#!/bin/bash
# blk.sh ログ 局数 前のログ : 設定は /home/user/runs/cfg_<ログ名>（MODEL= EXTRA= BIN=）。前のログが終わって設定があれば始める
L=/home/user/runs/$1.log; N=$2; P=/home/user/runs/$3.log
while ! grep -qE 'ALLDONE' $P; do sleep 5; done
while [ ! -f /home/user/runs/cfg_$1 ]; do sleep 3; done
. /home/user/runs/cfg_$1; export SVA_API_KEY="$SVA_USER_KEY" SVA_AGENT_INDEX=5; touch $L; echo "# MODEL=$MODEL EXTRA=$EXTRA BIN=$BIN" >> $L; cd $BIN
for k in 1 2 3 4 5 6 7 8 9 10; do
  n=$(grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' $L); [ $n -ge $N ] && break
  dotnet $BIN/swbai.dll play --games $((N-n)) --bot teacher --worlds ${W:-16} --beam ${BM:-64} --value-model $MODEL --value-alpha 0.5 --mulligan nightmare --search lethal_nodes=1000000,lethal_worlds=8,lethal_ms=30000$EXTRA >> $L 2>&1 < /dev/null
  sleep 10
done
n=$(grep -cE '^\S+ \[[0-9]+/[0-9]+\] ' $L); [ $n -ge $N ] && echo ALLDONE >> $L || echo STOPPED >> $L
