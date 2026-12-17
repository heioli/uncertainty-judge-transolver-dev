# Judge commands

Commands to train, evaluate and plot the judges on NACA. The method and its settings are explained in the "Judge benchmark" section of [README.md](README.md).

## After new training runs

```bash
cd /scratch/cvlab/home/oheinima/projects/uncertainty_estimation/uncertainty_judge_transolver
conda activate reefgp
export PYTHONPATH=$PWD

python -m olgp.judge.tolerance                              # optional: the hinge members solved to tolerance (ens_recurrent_hinge_tol)
python -m olgp.judge.single                                 # single-network judges (variance head) for the new members
python -m olgp.judge.evaluate --jobs 4                      # metrics; only configurations not evaluated yet
python -m olgp.judge.report                                 # tables and metric plots, all configurations
python -m olgp.judge.plot_fields --method ens_transolver    # field plots, all plain judges
python -m olgp.judge.plot_fields --method ens_recurrent     # field plots, all weight-tied judges
```

Run them in this order, on a machine with a GPU. `report` and `plot_fields` only see what `evaluate` has collected. The commands below need the same first three lines.

## Names

A configuration is named `<size>__<data>__ep<epochs>`, for example `h64b2__all500__ep500`.

| Method | Sizes | Data | Epochs |
|---|---|---|---|
| `ens_transolver` (plain, the default everywhere) | `tiny`, `small`, `full` | `all500`, `rand125`, `central125`, `pool500`, `pool1500` | 20, 100, 500 |
| `ens_recurrent` (weight-tied) | `h{16,32,64}b{1,2,4,8}` | `all500` | 20, 100, 500 |
| `ens_recurrent_hinge` (weight-tied, trained with the contraction hinge) | `h{16,32,64}b{1,2,4,8}` | `all500` | 20, 100, 500 |
| `ens_recurrent_hinge_tol` (the `ens_recurrent_hinge` members, solved to tolerance; not trained) | those of the members | those of the members | those of the members |
| `head_transolver`, `head_recurrent`, `head_recurrent_hinge`, `head_recurrent_hinge_tol` (one member + variance head) | those of the members | those of the members | those of the members |

`ens_recurrent_hinge` differs from `ens_recurrent` only in its training loss, so the two methods have the same configuration names and can be compared one to one. Every command below that takes `ens_recurrent` also takes `ens_recurrent_hinge`.

## 1. Prepare (once)

Needs the trained backbones of seeds 0–4. The results of the other UQ methods (REEF-GP, LUNO-LA, MC Dropout, PNO, input perturbation; `scripts/runai/run_naca_uq.sh`) are included if they exist. After adding or rerunning one of them, repeat this step, delete its folder `Out/Judge/Naca/eval/rows/<method>/` if there is one, then run `evaluate` and `report`.

```bash
python olgp/judge/prepare.py hydra.output_subdir=null
python -m olgp.judge.selfcheck
```

## 2. Train

Finished runs are skipped and interrupted runs continue, so every command can be repeated.

On the cluster, one job per ensemble member (needs the `runai` CLI):

```bash
DRY_RUN=1 METHOD=ens_recurrent bash scripts/runai/run_naca_judge.sh     # print the jobs, submit nothing
METHOD=ens_recurrent bash scripts/runai/run_naca_judge.sh               # all weight-tied judges
bash scripts/runai/run_naca_judge.sh                                    # plain judges, tiny and small
METHOD=ens_recurrent SIZES="h64b2" EPOCHS="500" bash scripts/runai/run_naca_judge.sh    # one configuration
METHOD=ens_recurrent_hinge bash scripts/runai/run_naca_judge.sh                         # all weight-tied judges, with the hinge
METHOD=ens_recurrent_hinge SIZES="h32b4" EPOCHS="100" bash scripts/runai/run_naca_judge.sh   # one configuration, with the hinge
```

`SIZES`, `DATAS`, `EPOCHS`, `MEMBERS` and `ENSEMBLE` select a part of the grid.

On the local GPU, one run after the other:

```bash
python olgp/judge/train_member.py -m judge.method=ens_recurrent judge.size=h64b2 judge.data=all500 judge.epochs=500 judge.member=0,1,2,3,4
```

A configuration is evaluated only when all 5 members are finished.

## 2b. Single-network judges

One trained member gives the mean, a variance head gives its spread. Nothing is retrained; a head takes about 5 s. Finished judges are skipped.

```bash
python -m olgp.judge.single                                                        # every trained member of every method
python -m olgp.judge.single --method ens_recurrent --configs h64b2__all500__ep500  # one configuration
python -m olgp.judge.single --force                                                # fit again
```

The judges appear as methods `head_transolver` and `head_recurrent`, with the configuration names of their members. Judge `k` is member `k` of ensemble 0: by default judge 0 scores all 5 backbones, and `--pairing own` (see "Optional") lets judge `s` score backbone `s`. After refitting, delete `Out/Judge/Naca/eval/rows/head_*/<config>/` before evaluating.

## 2c. Tolerance solve (optional)

By default a weight-tied judge runs `K = 5` iterations. This step evaluates the trained `ens_recurrent_hinge` members again with a stopping rule: a geometry stops at the first iteration `k` with `||z_k - z_{k-1}|| / ||z_k|| <= 1e-3`, and after 20 iterations otherwise (`judge.tolerance` in `configs/config_judge.yaml`). Nothing is retrained; it takes a few seconds per member. Finished members are skipped.

```bash
python -m olgp.judge.tolerance                                                       # every trained member of ens_recurrent_hinge
python -m olgp.judge.tolerance --configs h64b2__all500__ep500                        # one configuration
python -m olgp.judge.tolerance --force judge.tolerance.threshold=1e-2                # solve again, with another threshold
python -m olgp.judge.tolerance --force judge.tolerance.max_iterations=10             # solve again, with another cap
```

The result is the method `ens_recurrent_hinge_tol`, with the configuration names of its members. Every command that takes `ens_recurrent_hinge` also takes it, `single` adds `head_recurrent_hinge_tol`, and `report` plots both against the same judges with `K = 5` in `report/tolerance/` (they are not in `report/comparison/`). The columns "Iterations" and "At K_max (%)" of `report/ablation_table.md` give the mean number of iterations of a test geometry and the share of test geometries that reach the cap.

After solving again with `--force`, refit the heads with `python -m olgp.judge.single --method ens_recurrent_hinge_tol --force` and delete `Out/Judge/Naca/eval/rows/*_recurrent_hinge_tol/` before evaluating. A threshold or cap given on the command line must also be given to `single` (it rebuilds the member), and to `report` for the figure caption.

## 3. Evaluate

```bash
python -m olgp.judge.evaluate --jobs 4
python -m olgp.judge.evaluate --jobs 4 --force      # recompute everything
```

After retraining an existing configuration, delete `Out/Judge/Naca/eval/rows/<method>/<config>/` and evaluate again. Otherwise the old metrics are kept.

## 4. Tables and metric plots

```bash
python -m olgp.judge.report
python -m olgp.judge.report --main tiny__all500__ep500 h64b2__all500__ep500   # choose the judges in the main table
```

By default, the main table lists every `all500` judge trained for 500 epochs.

## 5. Field plots

```bash
python -m olgp.judge.plot_fields --method ens_recurrent --configs h64b2__all500__ep500 h64b8__all500__ep500
```

Without `--configs`, every evaluated configuration of the method is plotted. Without `--method`, only `ens_transolver` is used.

## Outputs

All under `Out/Judge/Naca/`:

| Content | Location |
|---|---|
| Trained members | `runs/<method>/<config>/ensemble_0/member_<k>/` |
| Members solved to tolerance | `runs/<method>_tol/<config>/ensemble_0/member_<k>/` |
| Single-network judges | `runs/head_<architecture>/<config>/ensemble_<k>/judge.pt` |
| All metrics | `eval/results_long.csv` |
| Tables | `report/main_table.md`, `report/main_table.tex`, `report/ablation_table.md` |
| Metric plots per method | `report/<method>/{params,time}_<metric>.png` |
| All judges together, one row per spread (ensemble, variance head) | `report/comparison/` |
| Judges solved to tolerance against the same judges with fixed `K` | `report/tolerance/` |
| Field plots | `report/<method>/fields/<config>/sample_{25th,50th,75th}.png` |

## Optional

**Add a judge to the comparison with the other UQ methods:**

```bash
python -m olgp.judge.export_headline --method ens_recurrent --config h64b2__all500__ep500
python olgp/compare_results.py --problems naca
```

**Measure the variation from retraining the judge.** Train ensembles 1–4 as well, then let each backbone be scored by its own ensemble:

```bash
for e in 1 2 3 4; do ENSEMBLE=$e METHOD=ens_recurrent SIZES="h64b2" EPOCHS="500" bash scripts/runai/run_naca_judge.sh; done
python -m olgp.judge.evaluate --jobs 4 --pairing own
python -m olgp.judge.report --pairing own
```

`report --pairing own` overwrites the tables and plots of the default report. In it, configurations without ensembles 1–4 are scored on backbone 0 only (column "Targets" = 1).

**Contrast (GLS) experiment** (uncertainty from the iterations of a single weight-tied judge). The code, results and plots are in `try_outs/gls_comparison/`; see its [README](try_outs/gls_comparison/README.md).

```bash
cd try_outs/gls_comparison
python evaluate_gls.py                                  # GLS on all weight-tied configurations; finished ones are reused
python plot.py                                          # comparison plots, PDF and index.html
python evaluate_contrasts.py --size h64b2               # pilot: variants of the method, member s scores backbone s
python evaluate_contrasts.py --size h64b2 --all-pairs   # pilot: every member scores all 5 backbones
```
