#!/bin/sh
# libtrunk.so を作る（gcc 13 以上）。emu を付けると、AMX の命令を真似る確認用の libtrunk_emu.so も作る
cd "$(dirname "$0")" || exit 1
F="-O3 -std=gnu17 -march=x86-64-v4 -mavx512bw -mprefer-vector-width=512 -ffast-math -fno-finite-math-only -fopenmp -shared -fPIC -Wall"
gcc $F -mamx-tile -mamx-bf16 -o libtrunk.so trunk.c -lm || exit 1
if [ "$1" = emu ]; then gcc $F -DEMU -o libtrunk_emu.so trunk.c -lm; fi
# 手を選ぶとき（微分なし）の計算。libfasttoken_v4.so は bf16 の命令がない CPU 用
G="-O3 -std=gnu17 -march=x86-64-v4 -mamx-tile -mamx-bf16 -mprefer-vector-width=512 -ffast-math -fno-finite-math-only -shared -fPIC -Wall"
gcc $G -mavx512bf16 -o libfasttoken.so fasttoken.c -lm -lpthread && gcc $G -DNO_BF16 -o libfasttoken_v4.so fasttoken.c -lm -lpthread
