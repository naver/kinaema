<div align="center">
<h1>Kinaema: a recurrent sequence model for memory and pose in motion</h1>

[**Mert Bulent Sariyildiz**](https://mbsariyildiz.github.io/) · [**Philippe Weinzaepfel**](https://europe.naverlabs.com/people_user_naverlabs/philippe-weinzaepfel/) · [**Guillaume Bono**](https://europe.naverlabs.com/people_user_naverlabs/gbono/) · [**Gianluca Monaci**](https://europe.naverlabs.com/people_user_naverlabs/gmonaci/) · [**Christian Wolf**](https://europe.naverlabs.com/people_user_naverlabs/cwolf/)

NAVER LABS Europe

**NeurIPS 2025**

[[ArXiv](https://arxiv.org/abs/2510.20261)] · [[Citation](#citation)]

</div>

<!-- omit in toc -->
# Easy navigation
- [Summary](#summary)
- [Pretrained model](#pretrained-model)
- [Requirements](#requirements)
- [Installation](#installation)
  - [Conda environment](#conda-environment)
  - [Data](#data)
  - [DINOv2 weights](#dinov2-weights)
  - [Environment variables](#environment-variables)
- [Training Kinaema models](#training-kinaema-models)
- [Evaluating Kinaema models on Mem-RPE](#evaluating-kinaema-models-on-mem-rpe)
  - [Results with the released checkpoint](#results-with-the-released-checkpoint)
- [Citation](#citation)


# Summary

One key aspect of spatially aware robots is the ability to “find their bearings”, i.e. to correctly situate themselves in previously seen spaces. In this work, we focus on this particular scenario of continuous robotics operations, where information observed before an actual episode start is exploited to optimize efficiency. We introduce a new model, Kinaema, and agent, capable of integrating a stream of visual observations while moving in a potentially large scene, and upon request, processing a query image and predicting the relative position of the shown space with respect to its current position. Our model does not explicitly store an observation history, therefore does not have hard constraints on context length. It maintains an implicit latent memory, which is updated by a transformer in a recurrent way, compressing the history of sensor readings into a compact representation. We evaluate the impact of this model in a new downstream task we call “Mem-Nav”. We show that our large-capacity recurrent model maintains a useful representation of the scene, navigates to goals observed before the actual episode start, and is computationally efficient, in particular compared to classical transformers with attention over an observation history.

![Kinaema model overview](./assets/figure-1.png)

# Pretrained model

A pretrained Kinaema checkpoint is available [here](https://download.europe.naverlabs.com/kinaema/kinaema.ckpt):

```bash
curl -LO https://download.europe.naverlabs.com/kinaema/kinaema.ckpt
```

The checkpoint can be evaluated directly — see [Evaluating Kinaema models on Mem-RPE](#evaluating-kinaema-models-on-mem-rpe). For example:

```bash
bash scripts/eval_rpe.sh kinaema.ckpt test
```

# Requirements

| Component | Requirement |
|-----------|-------------|
| Python | ≥ 3.12 |
| PyTorch | 2.9.0 |
| CUDA | 12.8 |
| GPU — training | 2× A100 / H100 / H200 (≥ 80 GB VRAM)|
| GPU — evaluation | 1× A100 / H100 / H200|

Training and evaluation scripts are written for **SLURM** clusters.
Running locally is possible (see [Training](#training-kinaema-models)) but requires manually managing environment variables.

# Installation

## Conda environment

```shell
env_name="kinaema_pth290_cu128"
conda create -y -n ${env_name} python=3.12
conda activate ${env_name}
pip install -e .
```

After installing the environment, configure the required paths in [scripts/job_env.sh](scripts/job_env.sh) — see [Environment variables](#environment-variables) below.

## Data

We use [habitat-sim](https://github.com/facebookresearch/habitat-sim) to render images at specific camera poses just-in-time when data is getting loaded.
If you follow recommended installation instructions, you will end up with python version 3.9 or lower.
We have chosen to circumvent this limitation and have been able to successfully install `habitat-sim=0.3.3` with python>=3.12 and up-to-date dependencies using the following command:
```shell
conda install cmake
pip install -U attrs gitpython imageio imageio-ffmpeg matplotlib numba numpy numpy-quaternion pillow scipy tqdm
CMAKE_POLICY_VERSION_MINIMUM=3.5 pip install --ignore-requires-python --no-deps 'habitat-sim @ git+https://github.com/facebookresearch/habitat-sim@v0.3.3'
```

The numpy archives containing camera poses are available [here](https://download.europe.naverlabs.com/kinaema/kinaema_data.tar) as a tar file.
You can un-tar it to the folder of your choice, then set `DATA_ROOT_DIR` in [scripts/job_env.sh](scripts/job_env.sh) to point to the root `kinaema` directory where the data for the different splits are stored (see [Environment variables](#environment-variables)). For example:

```bash
download_dir=/path/to/download
cd ${download_dir}
curl -LO https://download.europe.naverlabs.com/kinaema/kinaema_data.tar
tar -xf kinaema_data.tar
rm kinaema_data.tar
export DATA_ROOT_DIR=${download_dir}/kinaema  # and/or set it in job_env.sh
```

> [!NOTE]
> The tar archive already includes the `kinaema` folder

Additionally, the simulator needs the 3D assets of the different scenes where data have been generated.
We used the [Gibson database for Habitat-sim](https://github.com/StanfordVL/GibsonEnv/blob/master/gibson/data/README.md)
and the [Habitat-Matterport 3D Research Dataset](https://github.com/facebookresearch/habitat-sim/blob/main/DATASETS.md#habitat-matterport-3d-research-dataset-hm3d).
Please follow these links to get detailed download instructions for each scenes dataset (license agreement for the former and matterport account creation for the latter).
Set `SCENES_ROOT_DIR` in [scripts/job_env.sh](scripts/job_env.sh) to point to the root directory where scenes datasets are stored (see [Environment variables](#environment-variables)). For example:

```bash
curl -Lo gibson_habitat_trainval.zip <link-obtained-from-stanford-after-accepting-gibson-dataset-agreement>
mkdir -p data/scene_datasets
unzip gibson_habitat_trainval.zip -d data/scene_datasets
python -m habitat_sim.utils.datasets_download --data-path=data --username <matterport-api-token-id> --password <matterport-api-token-secret> --uids hm3d_train_v0.2 hm3d_val_v0.2
export SCENES_ROOT_DIR=data/scene_datasets  # and/or set it in job_env.sh
```

## DINOv2 weights

The image encoders in Kinaema are initialized from the pretrained DINOv2 weights, which are automatically downloaded from the official repository during the first training run.
Set `LOCAL_MODEL_DIR` in [scripts/job_env.sh](scripts/job_env.sh) to a directory with sufficient space (see [Environment variables](#environment-variables)).

## Environment variables

All paths are configured in [scripts/job_env.sh](scripts/job_env.sh). Set the following before running any script:

| Variable | Purpose |
|----------|---------|
| `conda_dir` | Path to your conda/miniforge installation |
| `HF_HOME` |  Hugging Face model/dataset cache directory |
| `TORCH_HOME` | Torch hub cache directory |
| `LOCAL_MODEL_DIR` | Directory where DINOv2 pretrained weights are stored |
| `DATA_ROOT_DIR` | Root directory containing kinaema dataset splits |
| `SCENES_ROOT_DIR` | Root directory containing scenes datasets (hm3d,gibson) |

All cache/data directories should have sufficient free disk space (scene assets alone can be several hundred GB).

# Training Kinaema models

The training script is available at [scripts/train_kinaema.sh](scripts/train_kinaema.sh).
It is designed to be submittable via **SLURM** (`sbatch`), using 2× A100/H100/H200 GPUs by default.

```shell
# SLURM jobs (SLURM logs are written to out/slurm)
mkdir -p out/slurm
sbatch scripts/train_kinaema.sh /path/to/output [args]

# Local runs
bash scripts/train_kinaema.sh /path/to/output [args]
```

Checkpoints and logs are saved to `<output_dir>/<SLURM_JOB_ID>/` (or `<output_dir>/test_<timestamp>/` for local runs).
Checkpoints are saved every 25 epochs by default.

Some of the key arguments passed to `pretrain.py`:

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | `200` | Total training epochs |
| `--batch_size` | `32` | Total (effective) batch size; the per-GPU micro-batch is `batch_size / (accum_iter × n_gpus)` |
| `--accum_iter` | `8` | Gradient accumulation steps |
| `--T` | `100` | Memory window length (number of frames per sequence) |
| `--Tsub` | `50` | Lower bound on the number of frames sampled per sequence (the actual count is drawn uniformly from `[Tsub, T)`) |
| `--no_contiguous_frames` | — | Sample non-contiguous frames (off by default) |

# Evaluating Kinaema models on Mem-RPE

This repository contains the code for training and evaluating the Kinaema memory model on the Mem-RPE task (relative pose estimation from memory).
The code for training the downstream navigation agent used in the Mem-Nav experiments is not released.

Evaluating the RPE performance of a trained Kinaema model can be done via the script [scripts/eval_rpe.sh](scripts/eval_rpe.sh):

```shell
bash scripts/eval_rpe.sh /path/to/checkpoint.pth <dstype>
```

Supported values for `<dstype>`:

| `dstype` | Scenes | Description |
|----------|--------|-------------|
| `test` | HM3D val | In-distribution evaluation over whole trajectories |
| `final-val` | Gibson | Out-of-distribution evaluation over whole trajectories |
| `final-val_<N>` | Gibson | Out-of-distribution evaluation with sequence length `N` (e.g. `final-val_200`) |

You can set evaluate on trajectories of certain length with the `--seq-len` argument, e.g.:

```shell
bash scripts/eval_rpe.sh /path/to/checkpoint.pth test --seq-len=200
```

Results (an `accuracy.md` table and a `log.txt`) are saved next to the checkpoint, under `<checkpoint_dir>/eval_rpe/<checkpoint_name>/<dstype>/`.

> [!NOTE]
> While scenes are loaded you may see habitat-sim messages like `SemanticScene.cpp(...)::loadSemanticSceneDescriptor : SSD Load Failure!`. These concern semantic annotations, which are not used by this code — they are harmless and can be ignored.

## Results with the released checkpoint

The table below reports the Mem-RPE accuracy of the [released checkpoint](#pretrained-model) on the `test` set (HM3D val scenes).
Each `<dist> - <angle>` column reports the percentage of predictions with position error below `<dist>` and orientation error below `<angle>`, taken from the `ALT` table in the generated `accuracy.md`.

```shell
source ./scripts/job_env.sh
ckpt="<path/to/kinaema.ckpt>"
export DATA_ROOT_DIR="<path/to/kinaema/data>"  # see the Data section above

for seq_len in 200 800; do
    python -m kinaema.tools.eval_rpe \
        -K="${ckpt}" \
        -o="out/eval_rpe/${seq_len}" \
        -d="${DATA_ROOT_DIR}/test" \
        --seq-len=${seq_len} \
        -n=1000 \
        -b=2
done
```

| Seq-len | 1m - 10° | 1m - 90° | 2m - 90° |
|---------|----------|----------|----------|
| 200 | 27% | 48% | 70% |
| 800 | 9% | 19% | 36% |

The released checkpoint obtains slightly higher results than those reported in the paper for sequences of length 200, likely due to the retraining we performed after cleaning up the code for this release.

# Citation

```
@inproceedings{sariyildiz2025kinaema,
      title={Kinaema: a recurrent sequence model for memory and pose in motion},
      author={Mert Bulent Sariyildiz and Philippe Weinzaepfel and Guillaume Bono and Gianluca Monaci and Christian Wolf},
      year={2025},
      booktitle={{Advances in Neural Information Processing Systems (NeurIPS)}},
      url={https://arxiv.org/abs/2510.20261},
}
```
