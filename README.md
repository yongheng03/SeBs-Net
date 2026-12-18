
# SeBS-Net

SeBS-Net is a model for seven-day river water quality forecasting. It uses a fixed station and indicator calendar reference to express historical anomalies and reconstruct future concentrations. Historical anomaly statistics condition the encoder. The model predicts 42 four-hour steps from 60 historical steps.

## Repository contents

- `training/sebs_net/`: archived SeBS-Net training implementations for Songhua and Pearl.
- `training/timexer/`: archived same-input TimeXer comparisons for the two regions.
- `inference/`: compact SeBS-Net inference implementation for compatible checkpoints.
- `requirements.txt`: versions used in the archived model environment.
- `licenses/` and `vendor/`: licenses for bundled upstream code.

Prepared data are distributed separately in `SeBS-Net_Open_Data_v1.zip`. This repository contains the source code and configurations; prepared observations, checkpoints and experiment outputs are distributed separately or retained in the experiment archive.

## Set up training inputs

Use Python 3.11 and PyTorch 2.2.2 with CUDA for the archived training scripts. Install the appropriate CUDA-enabled PyTorch build for the GPU environment, and install the remaining dependencies listed in `requirements.txt`.

Extract the separate dataset ZIP. For a chosen model and region, copy `train.npz`, `val.npz`, `test.npz` and `season_initial.npy` from the matching dataset directory `prepared/<region>/` into the training directory's new `inputs/` subdirectory. Example layout:

```text
training/sebs_net/songhua/
  train.py
  inputs/
    train.npz
    val.npz
    test.npz
    season_initial.npy
```

From the repository root, run `python training/sebs_net/songhua/train.py`; substitute `pearl` for the other region or `timexer` for the comparator. The scripts verify the released array hashes before training. They require a CUDA GPU and a fresh directory without a pre-existing `run/` folder. The archived scripts preserve the retrospective checkpoint selection used in these experiments (lowest test MSE), which should not be interpreted as a held-out test protocol for a new study.

## Inference

With a trusted compact checkpoint available separately:

```text
python inference/predict.py --region songhua --checkpoint path/to/compact_checkpoint.pt --input path/to/test.npz --output outputs/songhua.npz
```

The output contains standardized concentrations. Use the matching regional scaler in the data package to recover the measurement scale. Compact inference and archived training use different checkpoint layouts.

## Acknowledgements

The implementation includes TimeXer components from THUML's Time Series Library and the STAR component from SOFTS. See the upstream notices and source metadata. We thank Qingyue Data (data.epmap.org) for providing access to environmental data.
