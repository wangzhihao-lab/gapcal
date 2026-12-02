#!/bin/bash
S=/tmp/work
while [ ! -f $S/dl_DONE ] && [ ! -f $S/dl_STOP ]; do sleep 20; done
[ -f $S/dl_STOP ] && { echo stopped > $S/post_STATUS; exit 1; }
cd $S && python3 -I $S/post.py > $S/post.out 2>&1 && echo ok > $S/post_STATUS || echo failed > $S/post_STATUS
