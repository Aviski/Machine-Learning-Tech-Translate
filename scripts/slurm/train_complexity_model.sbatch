#!/bin/bash
#SBATCH --job-name=techtranslate-train
#SBATCH --account=YOUR_VT_ARC_ACCOUNT
#SBATCH --partition=a100_normal_q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --error=logs/slurm-%j.err

# NOTE: Compute nodes on VT ARC typically have no outbound internet access.
# Download raw datasets and HuggingFace model weights on a login/transfer node first,
# then run with HF_HUB_OFFLINE=1.

set -euo pipefail
mkdir -p logs

module reset
module load Python/3.11.5-GCCcore-13.2.0

source .venv/bin/activate

export HF_HOME="${TMPDIR:-$HOME/.cache}/huggingface"
export HF_HUB_OFFLINE=1

python -m techtranslate.models.train --config configs/complexity_model.yaml
