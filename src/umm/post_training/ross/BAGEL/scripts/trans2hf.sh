#!/bin/bash
INPUT_CHECKPOINT_PATH="/path/to/ross/checkpoints/0000250"

# 1. Construct the output path for the converted model (append _hf to the original path)
#    Example: /path/to/ross/hf_weights/ross_0000250
OUTPUT_HF_PATH="/path/to/ross/hf_weights/ross_0000250"
TEMPLATE_MODEL="/path/to/BAGEL-7B-MoT"
# Print the command that will be executed, for easy debugging
echo "############################################################"
echo "### Processing: ${INPUT_CHECKPOINT_PATH}"
echo "### Output to:  ${OUTPUT_HF_PATH}"
echo "############################################################"

# 2. Execute the Python conversion script
python scripts/trans2hf.py \
  --training_checkpoint_path "${INPUT_CHECKPOINT_PATH}" \
  --template_model_path "${TEMPLATE_MODEL}" \
  --output_path "${OUTPUT_HF_PATH}"

echo "Checkpoint for weight has been processed."
