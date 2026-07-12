# KalmanNet

## Feb.13, 2023 Update "batched"

Support a batch of sequences being processed simultaneously, leading to dramatic efficiency improvement.

## Link to paper

[KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics](https://arxiv.org/abs/2107.10043)

## Getting started

### Prerequisites

* [Git](https://git-scm.com/)
* [uv](https://docs.astral.sh/uv/) — the Python package/environment manager used by
  this project. Install it with:

```
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 1. Clone the repository

```
git clone https://github.com/vpgautam/KalmanNet_TSP.git
cd KalmanNet_TSP
```

### 2. Set up the environment

`uv` reads `pyproject.toml` / `uv.lock` and creates an isolated virtual
environment with the exact dependency versions (the correct Python version from
`.python-version` is installed automatically if needed):

```
uv sync
```

This creates a `.venv/` folder. You can then run any command inside the
environment with `uv run ...` (no need to manually activate `.venv`).

### 3. (Optional) Download the dataset

The large dataset is not bundled with the repo. See [Data](#data) below for how
to fetch it. Small samples in `data/samples/` are already included.

### 4. Run an experiment

The main scripts live in `src/`. For example:

```
uv run python src/main_linear_canonical.py
```

## Running code

This branch simulates architecture #2 in our paper. There are main files simulating the linear and non-linear cases respectively.

* Linear case (canonical model or constant acceleration model)

```
uv run python src/main_linear_canonical.py
uv run python src/main_linear_CA.py
```

* Non-linear Lorenz Attractor case (Discrete-Time, decimation, or Non-linear observation function)

```
uv run python src/main_lor_DT.py
uv run python src/main_lor_decimation.py
uv run python src/main_lor_DT_NLobs.py
```

## Parameter settings

* Simulations/model_name/parameters.py

Contain model settings: m, n, f/F, h/H, Q and R. 

* Simulations/config.py

Contain dataset size, training parameters and network settings.

* main files

Set flags, paths, etc.

## Data

The large IMU/WiFi dataset (**IMUWiFine**, ~30.6 GB) is **not** stored in this
repository. It is hosted on the Hugging Face Hub and downloaded on demand:

* Dataset: [issai/IMUWiFine](https://huggingface.co/datasets/issai/IMUWiFine) (license: CC-BY-4.0)

A few small sample files are committed under `data/samples/` so you can inspect
the format without downloading the full dataset. Everything else in `data/` is
git-ignored.

### Downloading the data

Requires the `huggingface_hub` package (a public dataset, so no login needed):

```
uv add huggingface_hub
```

Use the helper script to fetch a split into `data/IMU_DATA/`:

```
# Smallest split, good for a first test
python scripts/download_data.py --split val

# Other options: training | test | raw | all (~30 GB)
python scripts/download_data.py --split training
```

Downloads are resumable and hash-verified. See `scripts/download_data.py` for details.


