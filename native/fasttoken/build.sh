#!/bin/sh
# libfasttoken.so を作る。gcc 13 以上
cd "$(dirname "$0")" && gcc -O3 -std=gnu17 -march=x86-64-v4 -mavx512bf16 -mamx-tile -mamx-bf16 -mprefer-vector-width=512 -ffast-math -fno-finite-math-only -shared -fPIC -Wall -o libfasttoken.so fasttoken.c -lm -lpthread
