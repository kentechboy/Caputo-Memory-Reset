# Caputo-order estimation through memory reset

Python code and simulated data for *Estimating the Caputo Order in Nonlinear Systems through Memory Reset*, by Hansu Kim, Hwanseo Lee and Hyunju Kim. The code implements fractional-memory models, scalar observations, order estimation and numerical comparisons of observation conditions.

## Code

- `code/solver/`: fractional-memory realizations, sensor models, calibration and order estimators.
- `code/experiments/`: simulation protocols, model parameters, random seeds and numerical settings.
- `code/plotting/`: plots of trajectories, estimation intervals and operating conditions.
- `code/tests/`: tests of the equations, estimators and calibration calculations.
- `code/run.py`: numerical checks, the main simulations and figure export.
- `code/run_studies.py`: nonlinear-model, kernel, calibration, intervention and acquisition-cost studies.
- `code/export_tables.py`: CSV exports of numerical Tables 3–9.

After installing the requirements, run commands from this folder. Each command needs a new output directory:

```sh
python code/run.py --mode check --output ../memory_reset_checks
python code/run.py --mode figures --output ../memory_reset_figures
python code/export_tables.py --output ../memory_reset_tables
python code/run.py --mode main --output ../memory_reset_main
```

`check` runs the numerical tests, local interval calculations and excitation-algebra checks. `main` regenerates the coupled and evolved-history studies. Use `--mode all` to also regenerate the earlier sampling, finite-memory and statistical-comparison studies.

The additional studies can be run together or individually:

```sh
python code/run_studies.py --study model-reference --study kernel --study calibration --study complete-clearing --study intervention --study acquisition-cost --output ../memory_reset_additional
python code/run_studies.py --study coupled-remedies --study evolved-remedies --output ../memory_reset_remedies
```

A kernel calculation or nonlinear response-bank calculation can take several minutes. To compare a fresh study with the supplied numerical data:

```sh
python code/compare_study.py calibration ../memory_reset_additional/calibration/results
```

All simulation output goes to the selected output directory. Figures 1–5 retain the supplied vector layouts; component plots are also regenerated from data. Figure 6 is generated from the operating-point data.

## Data

All supplied observations are simulated. No laboratory or third-party experimental dataset is included.

| Folder | Contents |
| --- | --- |
| `data/reference/` | Sampling, finite-memory, coupled-model and evolved-history results |
| `data/revision/` | Nonlinear comparison, continuous kernel enclosures, operating points, interventions and acquisition cost |
| `data/revision_corrected/calibration/` | Finite-calibration results used in Table 9 |
| `data/figures/` | The five supplied vector figure assets |

CSV files contain numerical tables, NPZ files contain NumPy arrays, and JSON files contain model settings, calibration observations, trial outcomes and nested numerical summaries. These JSON files are part of the data used by the calculations.

The principal numerical table inputs are:

| Table | Input data |
| --- | --- |
| 3 | `reference/exp35_design.json`, `revision/rev36_remedy_design.json` |
| 4 | `revision/exp45_summary.json`, `revision/exp45_candidates.csv` |
| 5 | `revision/exp44_complete_clearing_summary.json` and its point/trial CSV files |
| 6 | `reference/exp32_comparison_summary.json` |
| 7 | `revision/rev38_model_informed_comparison.csv` |
| 8 | `revision/rev41_verified_band_placement.csv` and its enclosure JSON files |
| 9 | `revision_corrected/calibration/exp42_finite_*` |

Fresh outputs sometimes use an `exp` prefix where supplied files use `rev`; the comparison program maps those filenames. Earlier exploratory outputs are retained with the corresponding simulation code. In particular, the older partial-retention results from studies 39 and 43 are distinct from the complete-clearing calculations in study 44.

## Requirements

Use Python 3.12. The package versions used for the numerical checks are pinned in `requirements.txt`:

```sh
python3 -m venv ../memory_reset_venv
source ../memory_reset_venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `..\memory_reset_venv\Scripts\activate`. The requirements are NumPy, SciPy, Matplotlib, pandas, pymittagleffler, mpmath and pytest.

## License

The Python code, including tests, is provided under the MIT License in `LICENSE`. The simulated data, figure assets and README are provided under CC BY 4.0 in `LICENSE-DATA.md`. Dependencies retain their own licenses.
