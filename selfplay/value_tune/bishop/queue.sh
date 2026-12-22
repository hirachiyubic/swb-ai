#!/bin/bash
# queue.sh 前のログ名 モデル 次のログ名 ：前の10局が終わったら次を始める
while ! grep -q ALLDONE /home/user/runs/$1.log; do sleep 5; done
cp /home/user/models/$2.onnx /mnt/project-files/models/bishop_loop${3#b}.onnx
exec /home/user/tools/run10b.sh /home/user/models/$2.onnx /home/user/runs/$3.log
