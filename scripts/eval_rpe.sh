# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

#!/bin/bash
#SBATCH --mail-user=$USER
#SBATCH --mail-type=FAIL
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --job-name=kinaema-eval
#SBATCH --gres=gpu:1
#SBATCH --mem=60GB
#SBATCH --exclude=
#SBATCH --time=10:00:00
#SBATCH --output=out/slurm/%j.sout
#SBATCH --open-mode=append

if [[ $# -lt 2 ]]; then
    echo "Usage: ${0##*/} <checkpoint_file> <dstype: test|final-val|final-val_<N>> [additional args for eval_rpe.py]"
    exit 1
fi
ckpt_file="${1}"
dstype="${2}"

if [[ ! -f "${ckpt_file}" ]]; then
    echo "Error: checkpoint file ${ckpt_file} does not exist."
    exit 1
fi

echo "Checkpoint file: ${ckpt_file}"
echo "Dataset type: ${dstype}"
shift 2; args=$(echo "$*")

# the remaining arguments are passed to the Python script
echo "Args passed to bash ${0##*/}:"
echo "=> ${args}"

# Initializes the conda environment + sets ${N_GPUS}
source ./scripts/job_env.sh

# infer the filename from the checkpoint path
filename=$(basename -- "$ckpt_file")
filename="${filename%.*}"
output_dir="eval_rpe/${filename}/${dstype}/"

if [ "$dstype" == "test" ]; then
    python -m kinaema.tools.eval_rpe \
        -K="${ckpt_file}" \
        -o="${output_dir}" \
        -d "${DATA_ROOT_DIR}/test" \
        -n 1000 \
        -b 2 \
        $args

elif [ "$dstype" == "final-val" ]; then
    python -m kinaema.tools.eval_rpe \
        -K="${ckpt_file}" \
        -o="${output_dir}" \
        -d "${DATA_ROOT_DIR}/final-val" \
        $args

elif [[ "${dstype:0:10}" == "final-val_" ]]; then
    len="${dstype#final-val_}"
    echo "====  $dstype | len: $len"
    python -m kinaema.tools.eval_rpe \
        -K="${ckpt_file}" \
        -o="${output_dir}" \
        -d "${DATA_ROOT_DIR}/final-val" \
        -l "${len}" \
        -n 100 \
        $args

else
    echo "Unknown type: $dstype"
    exit 1
fi
