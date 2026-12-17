# Geometry-Aware Post-Hoc Uncertainty Quantification in Operator Learning

[[Paper]](https://arxiv.org/abs/2606.17513) · [[Citation]](#citation)

This repository is the official implementation of **REEF-GP**, from the paper *Geometry-Aware Post-Hoc Uncertainty Quantification in Operator Learning* (NeurIPS 2026).

REEF-GP adds uncertainty estimates to a pretrained neural operator without retraining it. It fits a Gaussian process to the residuals of the frozen operator, with a kernel built on its internal latent features. The layers are selected with CKA, and the noise model is heteroscedastic.

![Flowchart](./assets/flowchart.png)

## Code Structure

| Path | Description |
|------|-------------|
| `olgp/gpp/` | Base GP code: kernels, constraints and configuration |
| `olgp/uq/` | UQ methods: REEF-GP (`uq_ours.py`), deep ensembles, MC Dropout, Laplace, PNO, input perturbation |
| `olgp/judge/` | Judge benchmark: small models that score a frozen backbone, evaluated against the UQ methods on the same backbones |
| `olgp/baselines/` | Transolver backbone trainer and evaluator |
| `olgp/preprocessing/` | Per-dataset preprocessing (Elasticity, NACA, Pipe, Car, Ahmed) and MMD OOD scores |
| `olgp/compare_results.py` | Collects the results of all UQ methods into tables and comparison figures |
| `configs/` | Hydra configs: `problem/` for datasets, `ablation/` for backbone variants |
| `scripts/linux/` | Shell scripts to run preprocessing, training and evaluation |
| `assets/` | Figures used in this README |

## Requirements

A CUDA GPU is required (`settings.device: "cuda"` in `./configs/config_transolver.yaml`). The code was tested with Python 3.10 and CUDA 12.1. To install the requirements:

```bash
pip install -r requirements.txt
```

## Setup

Set the repository path used to read the data and store the outputs by running, from the repository root:

```bash
bash scripts/fix_paths.sh
```

Alternatively, replace the `<ROOT_FOLDER>` placeholders by hand in `./configs/machine/local.yaml` and in the shell scripts in `./scripts/linux`. `<ROOT_FOLDER>/reefgp` and `<ROOT_FOLDER>` both stand for the absolute path of this repository.

## Datasets

Download the original datasets into `./Data/<DATASET_NAME>`, i.e. `./Data/Elasticity`, `./Data/Naca`, `./Data/Pipe`, `./Data/Car` and `./Data/Ahmed`:

| Dataset        | Source |
| -------------- | ------ |
| Elasticity     | [Google Drive](https://drive.google.com/drive/folders/1YBuaoTdOSr_qzaow-G-iwvbUI7fiUzu8) |
| Airfoil (NACA) | [Google Drive](https://drive.google.com/drive/folders/1YBuaoTdOSr_qzaow-G-iwvbUI7fiUzu8) |
| Pipe           | [Google Drive](https://drive.google.com/drive/folders/1YBuaoTdOSr_qzaow-G-iwvbUI7fiUzu8) |
| ShapeNet Car   | [Data](http://www.nobuyuki-umetani.com/publication/mlcfd_data.zip) ([Umetani & Bickel, 2018](https://dl.acm.org/doi/pdf/10.1145/3197517.3201325)) |
| Ahmed Body     | [Google Drive](https://drive.google.com/drive/folders/1YBuaoTdOSr_qzaow-G-iwvbUI7fiUzu8) |

## Pipeline

The full pipeline for one dataset is:

1. Preprocess the raw data.
2. (Optional) Compute the geometry OOD scores.
3. Train and evaluate the Transolver backbone.
4. Fit REEF-GP and the UQ baselines on the frozen backbone.
5. Collect the results into tables and figures.

In the commands below, `<DATASET_NAME>` is the lowercase config name: `elasticity`, `naca`, `pipe`, `car` or `ahmed`.

### Seeds

All results are reported over 5 seeds, and the UQ methods load the pretrained backbones of seeds 0–4. Steps 1–3 must therefore be run once per seed by adding `settings.random_seed=<SEED>`, e.g.:

```bash
for s in 0 1 2 3 4; do ./scripts/linux/transolver/run_preprocess.sh problem="transolver/naca" settings.random_seed=$s; done
```

### 1. Preprocessing

```bash
./scripts/linux/transolver/run_preprocess.sh problem="transolver/<DATASET_NAME>"
```

### 2. Geometry OOD scores (optional)

To reproduce the OOD analysis (metrics per geometry-novelty quartile Q1–Q4), compute the MMD distance of each test geometry to the training set:

```bash
./scripts/linux/transolver/run_mmd.sh problem="transolver/<DATASET_NAME>"
```

This writes `<DATASET_NAME>_data_mmd.pt` next to the preprocessed data. If the file is missing, the UQ evaluation still runs and skips the per-quartile metrics.

### 3. Training the Transolver backbone

```bash
./scripts/linux/transolver/run_train.sh problem="transolver/<DATASET_NAME>"
./scripts/linux/transolver/run_eval.sh problem="transolver/<DATASET_NAME>"
```

Outputs are stored in `./Out`, and configurations are in `./configs`.

The MC Dropout and PNO baselines need their own backbones, trained with dropout:

```bash
./scripts/linux/transolver/run_train.sh problem="transolver/<DATASET_NAME>" ablation="dropout" problem.model.dropout=0.1
./scripts/linux/transolver/run_train.sh problem="transolver/<DATASET_NAME>" ablation="pno" problem.model.dropout=0.1
```

### 4. Running REEF-GP and the UQ baselines

To fit and evaluate REEF-GP on a pretrained backbone:

```bash
PYTHONPATH=. python olgp/uq/uq_ours.py --config-name config_transolver problem.uq.fit=True problem.uq.aggregation="gpoe" problem="transolver/<DATASET_NAME>"
```

`./scripts/linux/run.sh` runs this command for all five datasets. Comment out the datasets you do not need.

The UQ baselines are listed in `./scripts/linux/run_baselines.sh`. By default it runs the deep ensemble on all datasets; uncomment the lines of the other baselines (MC Dropout, PNO, Laplace, input perturbation) to run them:

```bash
./scripts/linux/run_baselines.sh
```

### 5. Comparing methods

Collect the results of all methods into tables (mean ± std over seeds, in Markdown and LaTeX) and figures comparing the predicted uncertainty of every method:

```bash
python olgp/compare_results.py --problems naca car
```

Methods that were not run are skipped. Everything is saved to `./Out/Baselines/transolver/Comparison`. If the MMD scores were computed, a table of metrics per geometry-novelty quartile (Q1–Q4) is also generated.

## Judge benchmark

A judge is a small model trained on the same task as the backbone and used only to score the backbone's errors. For a backbone prediction `f`, a judge with mean `g` and standard deviation `sigma_g` gives the score `u = sqrt((f - g)^2 + sigma_g^2)` at every mesh point. The predictive distribution is `N(f, u^2)`, or `N(f, a^2 u^2 + b^2)` with `a`, `b` fitted on the validation split. The baseline judge is an ensemble of 5 small Transolvers (`ens_transolver`); a second judge is an ensemble of 5 weight-tied Transolvers (`ens_recurrent`, see below). Everything is evaluated on the pretrained backbones of seeds 0–4 (the targets), so the backbones of step 3 and, for the reference rows, the UQ methods of step 4 must exist.

```bash
export PYTHONPATH=.
python olgp/judge/prepare.py hydra.output_subdir=null      # once: predictions of the backbones and of the UQ methods of step 4 on validation and test
python -m olgp.judge.selfcheck                             # metric checks; reproduces the stored Deep Ensemble and REEF-GP numbers
python olgp/judge/train_member.py -m judge.size=tiny,small,full judge.data=all500,rand125,central125 judge.epochs=500,100,20 judge.member=0,1,2,3,4
python olgp/judge/evaluate.py --jobs 4                     # metrics of every finished judge and of the reference methods
python olgp/judge/report.py                                # tables and figures in Out/Judge/<DATASET_NAME>/report
python olgp/judge/export_headline.py --config tiny__all500__ep500   # optional: adds this judge as a row of olgp/compare_results.py
```

The training command is the whole 3 x 3 x 3 grid (135 runs, one after the other; when it is repeated, finished runs are skipped and an interrupted run continues from its last training state, saved every `settings.checkpoint_every_s` = 60 s). `scripts/runai/run_naca_judge.sh` submits the grid to the cluster as one job per training run (one GPU each), so it uses as many GPUs as are free.

| File in `olgp/judge/` | Content |
|-----------------------|---------|
| `common.py` | Configs, folders, data splits, prediction |
| `prepare.py` | Stores what the judges are compared against |
| `train_member.py` | Trains one judge member |
| `recurrent_transolver.py` | The weight-tied Transolver of the `ens_recurrent` judges |
| `contraction.py` | The contraction penalty of the `ens_recurrent_hinge` judges |
| `tolerance.py` | Solves trained weight-tied members to tolerance instead of a fixed number of iterations (`ens_recurrent_hinge_tol`) |
| `single.py`, `spreads.py` | Single-network judges: one trained member with an estimated spread |
| `metrics.py` | Judge scores, calibration, metrics |
| `evaluate.py` | Evaluates stored judges and reference methods into `eval/results_long.csv` |
| `report.py`, `export_headline.py` | Tables and figures |
| `selfcheck.py` | Checks of the evaluation code |

The grid varies three settings of the judge, defined in `configs/config_judge.yaml`; a configuration is named `<size>__<data>__ep<epochs>`:

| Setting | Values |
|---------|--------|
| `judge.size` | `full` (the backbone's architecture, 713,665 parameters), `small` (25,969), `tiny` (3,801) |
| `judge.data` | `all500` (the backbone's training samples), `rand125` (random quarter), `central125` (the 125 training geometries closest to the others in MMD); extra data that no other method sees: `pool500`, `pool1500` |
| `judge.epochs` | `500`, `100`, `20`. One epoch is always `N_train` samples (125 steps on NACA), so a judge trained on a subset gets the same number of updates |

A judge is trained without any backbone, so each configuration has one ensemble of 5 members (training seeds 1000–1004) that scores all 5 targets. The mean ± std over the targets therefore shows the variation between backbones, not that of retraining the judge. To measure the latter, train independent repetitions (`judge.ensemble=1,2,3,4`, seeds `1000 + 5 * ensemble + member`) and pass `--pairing own` to `evaluate.py`, `report.py` and `export_headline.py`: target `s` is then scored by repetition `s`.

**Weight-tied judges (`ens_recurrent`).** The model is a Transolver whose blocks form one cell that is applied repeatedly: with the features `c = encoder(x)`, the state follows `z_{k+1} = cell(W [z_k, c] + b)` and the output is `head(z_K)`. A training step draws `K` uniformly from 3–5, starts from `z_0 = 0`, and sums the loss over the outputs of iterations 1 to `K` with weights proportional to `k`; validation and deployment use `K = 5`. Optimizer, loss, data and seeds are those of `ens_transolver`. The sizes are named `h<width>b<blocks in the cell>`:

| Width | `b1` | `b2` | `b4` | `b8` |
|-------|------|------|------|------|
| `h16` | 2,773 | 4,329 | 7,441 | 13,665 |
| `h32` | 10,373 | 16,265 | 28,049 | 51,617 |
| `h64` | 39,525 | 61,897 | 106,641 | 196,129 |

`h16b2` has the blocks of `tiny` and `h32b4` those of `small`; the extra parameters are the layer `W`. The 12 sizes are trained on `all500` for 20, 100 and 500 epochs:

```bash
python olgp/judge/train_member.py -m judge.method=ens_recurrent judge.size=h16b1,h16b2,h16b4,h16b8 judge.epochs=20,100,500 judge.member=0,1,2,3,4
METHOD=ens_recurrent bash scripts/runai/run_naca_judge.sh   # all 12 sizes on the cluster: 180 jobs, the shortest first
```

`report.py` then also writes `report/comparison/`: all judge methods in one figure, with one row per spread (ensemble, variance head) and one column per training length. In every figure, the solid gray line is the value of `EnsJudge`, the ensemble of the other 4 backbones.

**Weight-tied judges with a contraction hinge (`ens_recurrent_hinge`).** An `ens_recurrent` judge is only trained for 3–5 iterations: iterated further, its error rises and some members never settle. `ens_recurrent_hinge` adds one term to the loss of every training step, `weight * relu(sigma_max - threshold)^2` per geometry, where `sigma_max` is the largest singular value of the Jacobian of one iteration, `d z_{k+1} / d z_k`, at the last iterate of the step. Below 1, the iteration is a contraction and converges to the same state from every start. `sigma_max` is estimated with 2 rounds of power iteration; its Jacobian products are finite differences of the iteration, because the parameter gradient of an autograd Jacobian product through `nn.LayerNorm` is wrong (`olgp/judge/contraction.py`). The values are in `judge.hinge` of `configs/config_judge.yaml` (weight 0.3, threshold 0.8). Model, sizes, seeds, data, the range of `K` in training and `K = 5` in validation and deployment are those of `ens_recurrent`, so the hinge is the only difference between the two methods and their configurations have the same names. Training takes about 1.8 times as long. In `report/comparison/`, the hinge judges are the lines in a lighter shade of the color of their width.

```bash
python olgp/judge/train_member.py -m judge.method=ens_recurrent_hinge judge.size=h32b4 judge.epochs=100 judge.member=0,1,2,3,4
METHOD=ens_recurrent_hinge bash scripts/runai/run_naca_judge.sh   # all 12 sizes on the cluster
```

In a scratch run of `h32b4` for 100 epochs (one seed), the hinge member had 4.52 % test rL2 at `K = 5` and 4.51 % at `K = 100`, and every test geometry settled within 7 iterations; the five `ens_recurrent` members have 5.1–14.2 % at `K = 5`.

**Weight-tied judges solved to tolerance (`ens_recurrent_hinge_tol`).** A weight-tied judge runs `K = 5` iterations by default. `olgp/judge/tolerance.py` evaluates the trained `ens_recurrent_hinge` members again with a stopping rule, without retraining: from `z_0 = 0`, a geometry stops at the first `k` with `||z_k - z_{k-1}|| / ||z_k|| <= threshold`, and at `k = max_iterations` otherwise (`judge.tolerance` of `configs/config_judge.yaml`: threshold `1e-3`, at most 20 iterations). The checkpoint is the one chosen in training with `K = 5`. The members are stored like trained ones under the method name with the suffix `_tol`, so every later step reads them like any other method; `report.py` plots them against the same judges with `K = 5` in `report/tolerance/` (they are not in `report/comparison/`), and its ablation table lists their mean number of iterations.

```bash
python -m olgp.judge.tolerance                                   # every trained member of ens_recurrent_hinge
python -m olgp.judge.tolerance --configs h64b2__all500__ep500    # one configuration
```

**Single-network judges (`head_transolver`, `head_recurrent`, `head_recurrent_hinge`).** An ensemble judge needs 5 trained members to get `sigma_g`. A single-network judge uses one trained member for `g` and estimates `sigma_g` from that member alone; no member is retrained. The estimators are in `olgp/judge/spreads.py`, their settings in `judge.spreads` of `configs/config_judge.yaml`. The first one, `head`, is a small MLP on the member's final hidden state at a mesh point, trained with the Gaussian negative log-likelihood on the member's own errors on its training samples (about 5 s per member, 8,385 added parameters at width 64).

```bash
python -m olgp.judge.single                                                       # every trained member of every method
python -m olgp.judge.single --method ens_recurrent --configs h64b2__all500__ep500
```

A method is named `<spread>_<architecture>`: `ens_recurrent` is the spread of 5 weight-tied members, `head_recurrent` one weight-tied member with a variance head. The judge of member `k` is stored as `runs/head_recurrent/<config>/ensemble_<k>/judge.pt`, so by default judge 0 scores all 5 targets, and with `--pairing own` judge `s` scores target `s`. In `report/comparison/`, each spread has its own row, and the judges of the other rows are repeated as gray dots. A further estimator is one function in `spreads.py`, one entry in its `SPREADS` and one block in `judge.spreads`; a title for its row goes into `SPREAD_ROWS` of `report.py`.

`evaluate.py` reports the metrics of step 5, ranking metrics of the score against the backbone's error (Spearman correlation and AURC, per mesh point and per test sample), all of them also per geometry-novelty quartile, and the training and evaluation cost. Reference rows on the same targets: REEF-GP and LUNO-LA (predictions stored by `prepare.py`), `EnsJudge` (the other 4 backbones scored like a judge), `Disagree2` (disagreement with one other backbone) and `Const` (one standard deviation for all points, fitted on validation).

MC Dropout, PNO and input perturbation are further reference rows, but they do not score the backbone's prediction: each predicts the mean of its 50 forward passes, and its metrics, including the ranking metrics, refer to the error of that mean. MC Dropout and PNO also use their own backbones, whose size and training time are their cost. Compare the `rL2` column before comparing CRPS, NLL or AURC with the other rows. In the figures, a value of these three methods that is outside the axis is drawn at its edge and written next to the marker. After running one of them for the first time, run `prepare.py`, `evaluate.py` and `report.py` again; methods that were not run are skipped.

**Adding a judge method.** Write, for every configuration, the file `Out/Judge/<DATASET_NAME>/runs/<method>/<size>__<data>__ep<epochs>/ensemble_0/judge.pt` containing `{"val": {"mean", "std"}, "test": {"mean", "std"}}` (tensors `[samples, points]` in physical units; optionally `"meta": {"params", "train_time_s", "eval_ms_per_sample"}`). `evaluate.py`, `report.py` and `export_headline.py` then treat it like the ensemble judge.

## Results

Predicted uncertainty of REEF-GP and the baselines on test samples.

**Airfoil**

![Airfoil](./assets/nacaresult.png)

**ShapeNet Car** (Q4, the most out-of-distribution test geometries)

![Car](./assets/carq4result.png)

**Ahmed Body**

![AhmedBody](./assets/ahmedresult.png)

**Reproducibility.** Rerunning the pipeline reproduces the reported metrics within their standard deviation over seeds. The results are not bit-identical, because some GPU operations used in training are nondeterministic.

## Acknowledgement

We thank the authors of the following open-source repositories, which we used as the basis for some of the experiments:

- [Transolver](https://github.com/thuml/Transolver)
- [Laplace Redux](https://github.com/runame/laplace-redux)

## Citation

If you find this code useful, please cite our paper:

```bibtex
@misc{vendrellgallart2026geometryawareposthocuncertaintyquantification,
      title={Geometry-Aware Post-Hoc Uncertainty Quantification in Operator Learning},
      author={Oriol Vendrell-Gallart and Nima Negarandeh and Ramin Bostanabad},
      year={2026},
      eprint={2606.17513},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.17513},
}
```

## License

This project is released under the MIT License. See [LICENSE](./LICENSE) for details.
