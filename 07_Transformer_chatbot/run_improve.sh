#!/usr/bin/env bash
# Train the three Korean improvement runs in parallel; the baseline stays in results/ko.
export MKL_THREADING_LAYER=SEQUENTIAL
python -u -X utf8 train.py ko --output results/ko_v2000 --vocab 2000 --threads 4 > results/ko_v2000.log 2>&1 &
python -u -X utf8 train.py ko --output results/ko_reg --dropout 0.3 --label-smoothing 0.1 --threads 4 > results/ko_reg.log 2>&1 &
python -u -X utf8 train.py ko --output results/ko_v2000_reg --vocab 2000 --dropout 0.3 --label-smoothing 0.1 --threads 4 > results/ko_v2000_reg.log 2>&1 &
wait
