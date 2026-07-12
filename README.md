# KalmanNet

## Feb.13, 2023 Update "batched"

Support a batch of sequences being processed simultaneously, leading to dramatic efficiency improvement.

## Link to paper

[KalmanNet: Neural Network Aided Kalman Filtering for Partially Known Dynamics](https://arxiv.org/abs/2107.10043)

## Running code

This branch simulates architecture #2 in our paper. There are main files simulating the linear and non-linear cases respectively.

* Linear case (canonical model or constant acceleration model)

```
python3 main_linear_canonical.py
python3 main_linear_CA.py
```

* Non-linear Lorenz Attractor case (Discrete-Time, decimation, or Non-linear observation function)

```
python3 main_lor_DT.py
python3 main_lor_decimation.py
python3 main_lor_DT_NLobs.py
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


