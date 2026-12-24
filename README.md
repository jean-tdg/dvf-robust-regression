# Robust linear regressions and XGBoost on DVF 2025

The project predicts the price of a dwelling sold in France in 2025. It compares the ten linear regressions of chapter 7 of the machine learning guide with XGBoost, on the same variables.

The report is in [report/report.pdf](report/report.pdf), with its LaTeX source in [report/report.tex](report/report.tex).

## Results on November and December 2025 (142,465 sales)

| Model | Mean absolute error (log) | Median relative error | Sales predicted within 20 % |
| --- | --- | --- | --- |
| XGBoost, pseudo-Huber loss | 0.297 | 18.7 % | 52.8 % |
| XGBoost, absolute loss | 0.298 | 18.6 % | 52.9 % |
| XGBoost, squared loss | 0.304 | 19.5 % | 51.1 % |
| Huber | 0.319 | 20.7 % | 48.7 % |
| log-cosh | 0.319 | 20.7 % | 48.7 % |
| Cauchy | 0.319 | 20.7 % | 48.7 % |
| Welsch | 0.320 | 20.6 % | 48.8 % |
| L1 | 0.320 | 20.7 % | 48.7 % |
| Tukey | 0.320 | 20.6 % | 48.8 % |
| MM-estimator | 0.320 | 20.6 % | 48.8 % |
| Least squares | 0.321 | 21.0 % | 47.9 % |
| LTS | 0.327 | 20.8 % | 48.4 % |
| RANSAC | 0.329 | 21.8 % | 46.6 % |

The difference between the MM-estimator and least squares is -0.0006, with a 95 % interval from -0.0011 to 0.0000. On the real data, the choice of the loss changes the error very little. The difference between XGBoost (absolute loss) and the MM-estimator is -0.0226, with an interval from -0.0237 to -0.0216.

![Test error](results/test_errors.png)

## Resistance to contaminated data

We corrupt 1 to 40 % of 60,000 training sales, three times, and measure the error on the sales of September and October, which are left untouched.

| 20 % of corrupted rows | Price at €1 | Floor area x 100 | Both |
| --- | --- | --- | --- |
| MM-estimator | 0.327 | 0.346 | 0.347 |
| Tukey | 0.327 | 0.346 | 0.390 |
| Huber | 0.363 | 0.347 | 0.498 |
| Least squares | 2.384 | 0.348 | 0.546 |
| XGBoost, absolute loss | 0.520 | 0.309 | 0.310 |

The MM-estimator is the most resistant linear regression. When both errors hit the same rows, it holds up to 20 % and fails at 30 % (0.566). XGBoost resists wrong floor areas better, but it fails before the MM-estimator when the prices are wrong.

![Contaminated data](results/stress_test.png)

## Installation and use

You need [uv](https://docs.astral.sh/uv/). The compressed DVF file must be in `data/raw/`, and its path is set in `params.toml`.

```bash
uv sync
uv run dvf-robust all
```

Each step also runs alone: `prepare`, `cv-linear`, `cv-boosting`, `stress`, `test`, `diagnostics`, `report`. The whole study takes about twenty minutes on 4 cores.

To rebuild the report, run `latexmk -pdf report.tex` in the `report` folder.

## Checks

```bash
uv run nox                  # format, lint, types, layers and tests
uv run pre-commit install   # the same fast checks before each commit
```

## CentraleSupélec cluster (Ruche)

The study fits on a laptop, so Ruche is optional. Replace `login` with your user name.

```bash
rsync -P -r --exclude .venv projet-dvf login@ruche.mesocentre.universite-paris-saclay.fr:/workdir/login
ssh login@ruche.mesocentre.universite-paris-saclay.fr
cd $WORKDIR/projet-dvf
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv sync --no-dev
sbatch slurm/ruche.sbatch
squeue -u $USER
```

The script asks for 20 cores and 40 GB on `cpu_short`, which is limited to one hour. It has not been run on Ruche yet. Documentation: [partitions](https://mesocentre.pages.centralesupelec.fr/user_doc/ruche/07_slurm_partitions_description/), [connection](https://mesocentre.pages.centralesupelec.fr/user_doc/ruche/03_connection_and_file_transfer/).

## Layout

| Module | Role |
| --- | --- |
| `data.py` | reads the raw file, one row per sale |
| `features.py` | variables and location encoding |
| `losses.py`, `linear.py` | robust losses, IRLS, LTS, RANSAC, MM |
| `boosting.py` | XGBoost |
| `contamination.py`, `experiments.py` | experiments |
| `metrics.py`, `report.py` | measures, tables and figures |

The modelling choices and their limits are in [docs/adr](docs/adr/0001-modelling-choices.md).
