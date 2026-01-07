## Experiments with `torchtitan` on Frontier

This is a copy of the [`torchtitan`](https://github.com/pytorch/torchtitan) library that I use to run LLM training experiments on Frontier. 

### Prerequisites
* Create a python virtual environment and activate it:
```bash
python -m venv myvenv
source myvenv/bin/activate
``` 

* Install PyTorch stable built with ROCm 6.4 (my torch version is `2.9.0+rocm6.4`):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4
```

* Install the following packages:
```bash
pip install ninja packaging wheel 
```

* Install FlashAttention-2 for ROCm:
```bash
git clone https://github.com/ROCm/flash-attention.git
cd flash-attention/
GPU_ARCHS=gfx90a python setup.py install  # MI200 series
```
Here, `gfx90a` is the correct GPU architecture choice for MI250X. Before running the above, make sure to set your ROCm home directory correctly for the installation to proceed: *e.g.* `export ROCM_HOME=/opt/rocm-6.4.2` for ROCm 6.4; also set `export MAX_JOBS=112` or something large like that to speed up the installation.

* Install the `aws-ofi-rccl` plugin, which enables `rccl` (AMD ROCm's version of `nccl`) to use `libfabric` for a more performant interconnect. I provide a shell script here ([`aws_ofi_rccl.sh`](aws_ofi_rccl.sh)) to install this plugin. Simply run this script (*e.g.* `sh aws_ofi_rccl.sh`) to install the plugin (the script assumes that your ROCm version is 6.4.2 and the `libfabric` version is 1.22.0; if you're using different versions, change it accordingly).

* Install this repo in editable mode:
```bash
git clone https://github.com/eminorhan/torchtitan.git
cd torchtitan/
pip install -e .
```

### Training

**gpt-oss:** The SLURM batch script in [`train_gpt_oss.sh`](train_gpt_oss.sh) can be used to train a `gpt-oss-20b` debug model with a context size of 8192 tokens over 2 Frontier nodes (utilizing FSDP + full activation checkpointing). This script uses the training config file in [`torchtitan/experiments/gpt_oss/train_configs/debug_model.toml`](torchtitan/experiments/gpt_oss/train_configs/debug_model.toml). You can modify this config file according to your needs or desires.

**llama3:** The SLURM batch script in [`train_llama3_70b.sh`](train_llama3_70b.sh) can be used to train a `llama3-70b` debug model with a context size of 8192 tokens over 4 Frontier nodes (utilizing FSDP + full activation checkpointing + 8-way TP). This script uses the training config file in [`torchtitan/models/llama3/train_configs/llama3_70b.toml`](torchtitan/models/llama3/train_configs/llama3_70b.toml). You can modify this config file according to your needs or desires.

Please note that to be able to run the `llama3` models, you first need to download the `llama3` tokenizer as follow (you need to be logged in to your HF account):
```bash
python scripts/download_hf_assets.py --repo_id meta-llama/Llama-3.1-8B --assets tokenizer
```

### A note on IP network interfaces
For loading and saving distributed checkpoints, the code uses the `torch.distributed.checkpoint` (DCP) library. A new process group with the `gloo` backend is created for this purpose (separate from the process group used by `nccl` for training). In my experience, the IP network interface to be used by both `gloo` and `nccl` needs to be explicitly set to `hsn0` to make sure communication goes through the high speed network, *i.e.*:
```bash
export NCCL_SOCKET_IFNAME=hsn0
export GLOO_SOCKET_IFNAME=hsn0
```