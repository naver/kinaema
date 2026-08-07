# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

# Sets up the conda environment for the project and prints some info about the machine.
conda_dir="data/tools/miniforge3"
conda_env_name="kinaema_pth290_cu128"

echo "----------------------------------------------------------------------------------------------------"
hostnamectl
echo "----------------------------------------------------------------------------------------------------"
nvidia-smi
echo "----------------------------------------------------------------------------------------------------"
free -g
echo "----------------------------------------------------------------------------------------------------"
df -h /dev/shm
echo "----------------------------------------------------------------------------------------------------"
df -h /local

check_python_pkg () {
    pkg=${1}
    if python -c "import ${pkg}" &> /dev/null; then
        ver=$(python -c "import ${1}; print(${1}.__version__)")
        printf "%-30s : %s\n" "${1} version" "${ver}"
    fi
}

check_git () {
    if [ -d .git ]; then
        printf "%-30s : %s\n" "git commit SHA-1" "$(git rev-parse HEAD)"
        git status -vv
    else
        printf "This code is not in a git repo\n"
    fi;
}

remove_local_bin_from_path() {
    # locally installed packages
    # might interfere, let's exclude them
    local target="${HOME}/.local/bin"
    # Remove from the middle: replace ":$target:" with ":"
    PATH="${PATH//:$target:/:}"
    # Remove at the beginning
    PATH="${PATH/#$target:/}"
    # Remove at the end
    PATH="${PATH/%:$target/}"
    export PATH
}
remove_local_bin_from_path

echo "--------------------------------------------------"
echo "Environment & packages"
source ${conda_dir}/bin/activate base
conda activate ${conda_env_name}
printf "%-30s : %s\n" "conda environment name" "${CONDA_DEFAULT_ENV}"
printf "%-30s : %s\n" "conda environment path" "${CONDA_PREFIX}"
export LD_LIBRARY_PATH=${conda_dir}/envs/${conda_env_name}/lib/:${LD_LIBRARY_PATH}
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"

# print these info only when SLURM_JOB_ID is defined
# as they are time-consuming
if [[ ! -z ${SLURM_JOB_ID} ]]; then
    check_python_pkg "torch"
    check_python_pkg "torchvision"
    check_python_pkg "PIL"
    printf "%-30s : %s\n" "libjpeg-turbo support" "$(python -c "from PIL import features; print(features.check_feature('libjpeg_turbo'))")"
fi

echo "--------------------------------------------------"
echo "Git"
check_git

echo "--------------------------------------------------"
echo "${SLURM_JOB_NUM_NODES} nodes available"
if [[ -n ${CUDA_VISIBLE_DEVICES} ]]; then
    IFS=','; gpus=($CUDA_VISIBLE_DEVICES); unset IFS;
    export N_GPUS=${#gpus[@]}
else
    # outside SLURM, CUDA_VISIBLE_DEVICES is typically unset; count GPUs directly
    export N_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
fi
num_cores="$(python -c "import os; print(len(os.sched_getaffinity(0)))")"
echo "${N_GPUS} GPU(s) available"
echo "${num_cores} CPU cores available"
export ONEDAL_NUM_THREADS=${num_cores}
export OMP_NUM_THREADS=${num_cores}
export MKL_NUM_THREADS=${num_cores}

echo "--------------------------------------------------"
echo "Master node info:"
export MASTER_ADDR=$(hostname)
export MASTER_PORT=$(python -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()')
echo "MASTER_ADDR=${MASTER_ADDR}"
echo "MASTER_PORT=${MASTER_PORT}"

echo "--------------------------------------------------"
echo "Cache directories"
export HF_HOME=${HF_HOME:-"data/cache_hf"}
export TORCH_HOME=${TORCH_HOME:-"data/cache_torch"}
echo "HF_HOME=${HF_HOME}"
echo "TORCH_HOME=${TORCH_HOME}"

# Local model directory for pretrained models
export LOCAL_MODEL_DIR=${LOCAL_MODEL_DIR:-"data/pretrained_models"}
export DATA_ROOT_DIR=${DATA_ROOT_DIR:-"data/datasets/kinaema"}
export SCENES_ROOT_DIR=${SCENES_ROOT_DIR:-"data/scene_datasets"}

echo "--------------------------------------------------"
echo "PATH: ${PATH}"
echo "PYTHONPATH: ${PYTHONPATH}"
echo "LD_LIBRARY_PATH: ${LD_LIBRARY_PATH}"
