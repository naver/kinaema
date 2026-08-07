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
#SBATCH --job-name=kinaema-train
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=120GB
#SBATCH --exclude=
#SBATCH --time=120:00:00
#SBATCH --output=out/slurm/%j.sout
#SBATCH --open-mode=append

# 1st argument is the root output directory, where a subdirectory with SLURM_JOB_ID or test_<time> will be created
# verify at least 1 arguments are provided
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <output_dir> [additional args for Python script]"
    exit 1
fi
output_dir="${1}"
shift 1; args=$(echo "$*")

echo "output_dir: ${output_dir}"
echo "Other args passed to bash ${0##*/}:"
echo "=> ${args}"

# Initializes the conda environment + sets ${N_GPUS}
source ./scripts/job_env.sh

# Check if SLURM_JOB_ID is set
if [[ -z ${SLURM_JOB_ID} ]]; then
    current_time=$(date +"%Y%m%d_%H%M%S%3N")
    output_dir="${output_dir}/test_${current_time}"
else
    output_dir="${output_dir}/${SLURM_JOB_ID}"
fi
umask 0002
mkdir -p ${output_dir}

torchrun --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} --nnodes=1 --nproc_per_node=${N_GPUS} -m kinaema.tools.pretrain \
    --output_dir ${output_dir} \
    --no_contiguous_frames \
    ${args}
