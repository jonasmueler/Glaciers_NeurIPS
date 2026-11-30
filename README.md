# Glacier Movement Prediction with Attention-based Recurrent Neural Networks and Satellite Data

![Parvati glacier, NDSI time series](assets/parvati.gif)

Code for the NeurIPS 2023 workshop paper *Glacier Movement Prediction with Attention-based Recurrent Neural Networks and Satellite Data* ([paper](https://www.researchgate.net/profile/Jonas-Mueller-17/publication/376807637_Glacier_Movement_Prediction_with_Attention-based_Recurrent_Neural_Networks_and_Satellite_Data/links/658983872468df72d3d82576/Glacier-Movement-Prediction-with-Attention-based-Recurrent-Neural-Networks-and-Satellite-Data.pdf)).

The pipeline downloads Landsat-8 scenes of a glacier from Microsoft's Planetary Computer, turns them into a time series of snow maps (NDSI) averaged over three-month periods, cuts the series into sequences of patches, and trains recurrent networks that predict the next four periods from the last four.

## Installation

Python 3.11 or newer. With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
source .venv/bin/activate
```

or with pip: `pip install -e .`. This installs the command `glaciers`.

## Quick start

A smoke run on a small crop (five years, small model, one epoch) takes a few minutes on a laptop CPU:

```bash
glaciers download   --config configs/smoke.yaml --data-root data/smoke
glaciers preprocess --config configs/smoke.yaml --data-root data/smoke
glaciers train      --config configs/smoke.yaml --data-root data/smoke --model sa_lstm
glaciers evaluate   --config configs/smoke.yaml --data-root data/smoke --model persistence
```

## Full pipeline

All settings are in one YAML file; `configs/parvati.yaml` holds the settings for Parvati glacier (India), 2013–2021. To use another glacier, copy it and change `data.bbox` (longitude/latitude box; `notebooks/get_coordinates.ipynb` lets you draw it on a map) and `data.years`.

| Step | Command | What it does |
|---|---|---|
| Download | `glaciers download --config C --data-root D` | Landsat-8 Collection 2 Level-2 scenes with at most `max_cloud` % cloud cover and `max_missing` missing pixels, all on one map grid |
| Preprocess | `glaciers preprocess --config C --data-root D --split S` | surface reflectance, NDSI, averages per period in date order (empty periods inside the series are interpolated), patches and the sequence index of the split |
| Train | `glaciers train --config C --data-root D --split S --model M --seed K` | trains with per-epoch validation, keeps the best checkpoint and evaluates it on the test set |
| Evaluate | `glaciers evaluate --config C --data-root D --split S --model M [--checkpoint P]` | evaluates the persistence baseline or a saved checkpoint |

Options:

- **Models (`--model`):** `sa_lstm` (LSTM encoder-decoder with self-attention), `lstm` (LSTM encoder-decoder), `convlstm` (ConvLSTM), `persistence` (repeats the last input scene).
- **Splits (`--split`):**
  - `temporal` (default): the last `n_test_scenes` periods are the test set. Training and validation sequences use only earlier periods and are separated in space, so no scene or pixel is shared between the sets.
  - `paper`: sequences are assigned to the sets at random.
- **Registration (`preprocess.registration`):** `none` (default; Level-2 scenes are already on one grid) or `ecc` (homography estimated with enhanced correlation coefficient maximisation against a template made from the scenes; for the temporal split only from scenes before the test periods).

Outputs under the data root:

```
raw/                                one .npz per downloaded scene
processed/<registration>/<split>.npz          NDSI stack, period dates, sequence index
processed/<registration>/<split>_report.json  scenes per period, interpolated and dropped periods, split sizes
runs/<registration>/<split>/<model>/seed<k>/  best.pt and metrics.json (test MSE and MAE)
```

Training logs losses per epoch and the test metrics to [Weights & Biases](https://wandb.ai); set `wandb.mode` to `offline` or `disabled` to run without an account.

## Slurm

`scripts/cluster/` has job scripts for a Slurm cluster (written for NHR@FAU `alex`; adjust partitions, paths and the proxy for other systems). `bash scripts/cluster/submit_all.sh` submits the whole chain: download, preprocessing of both splits, the persistence baseline, and three seeds of SA-LSTM-H per split.

## Tests

```bash
uv run pytest
```

## Citation

```bibtex
@inproceedings{muller2023glacier,
  title={Glacier movement prediction with attention-based recurrent neural networks and satellite data},
  author={M{\"u}ller, Jonas and Braun, Raphael and Lensch, Hendrik PA and Ludwig, Nicole},
  booktitle={Proc. NeurIPS Workshop Tackling Climate Change Mach. Learn.},
  year={2023}
}
```
