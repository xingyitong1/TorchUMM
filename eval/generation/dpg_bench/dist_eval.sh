#!/usr/bin/env bash

IMAGE_ROOT_PATH=$1
RESOLUTION=$2
PIC_NUM=${PIC_NUM:-4}
PROCESSES=${PROCESSES:-8}
PORT=${PORT:-29500}
MAIN_PROCESS_IP=${MAIN_PROCESS_IP:-127.0.0.1}


LAUNCH_ARGS=(
  --num_machines 1
  --num_processes "$PROCESSES"
  --main_process_ip "$MAIN_PROCESS_IP"
  --main_process_port "$PORT"
)
if [ "$PROCESSES" -gt 1 ]; then
  LAUNCH_ARGS+=(--multi_gpu)
fi

accelerate launch "${LAUNCH_ARGS[@]}" \
  ./dpg_bench/compute_dpg_bench.py \
  --image-root-path "$IMAGE_ROOT_PATH" \
  --resolution "$RESOLUTION" \
  --pic-num "$PIC_NUM" \
  --vqa-model mplug
