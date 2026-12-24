#!/bin/bash
# duel.sh デッキ 種 局 並列 出力 モデル… （いつも後攻、相手は ens2）
cd /home/user/swb-ai; export SWB_FFI=$PWD/native/bin/linux-x64/libswb_ffi.so RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1; M=/home/user/models
D=$1; S=$2; N=$3; W=$4; O=$5; shift 5; A=(); for m in "$@"; do A+=(--a search:2/8:$M/$m.onnx:0.5); done
exec python3 -B selfplay/season11/duel11.py --decks /home/user/s11/meta.json --mine $D --only "$(cat /home/user/s11/keep.txt)" "${A[@]}" --foe search:2/8:$M/ens2.onnx:0.5 --games $N --seed $S --second --workers $W > /home/user/sec/w/$O 2>&1
