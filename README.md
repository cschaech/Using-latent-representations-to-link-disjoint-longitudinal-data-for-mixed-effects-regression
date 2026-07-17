# Mixed-effects VAE toy treatment-switch workflow

This repository contains a documented toy example for a mixed-effects variational autoencoder workflow. The notebook uses toy data to train a shared latent representation across multiple ordinal instruments, and uses a mixed model to model longitudinal trends. Finally, it builds an empirical null distribution for model selection and tests fixed effects against it.

When adapting this workflow to real data, replace the simulation cell with preprocessing code that creates the same objects.

The main entry point is:

- `Artificial_switch_review_round.ipynb`

The model code used by the notebook is in:

- `get_models.py`

## Installation

Use Python 3.10 or newer. The repository includes `.python-version` with Python 3.11, and `environment.yml` specifies `python>=3.10`.

Create and activate a Python environment, then install the requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Alternatively, with conda:

```bash
conda env create -f environment.yml
conda activate mixed-vae-toy
```

## Running the notebook

Start Jupyter from this directory:

```bash
jupyter lab
```

Then open `Artificial_switch_review_round.ipynb` and run the cells from top to bottom.

The empirical null distribution cells can be computationally expensive because they repeatedly refit the VAE. For quick checks, reduce `n_null_samples`, `train_epochs`, or `iterations` in the notebook.

## Notes for real data

For each test in `tests`, provide:

- `test_dict[test_name]["df"]`: ordinal item response tensor.
- `test_dict[test_name]["df_encoded"]`: one-hot encoded item response tensor.
- `test_dict[test_name]["present"]`: boolean vector indicating whether that test is available at each observation.

Each row in `fixed_random_effects_df` should correspond to the same observation index used by the test tensors and presence vectors.

If an observation has no available test, either remove that observation or define a clear imputation strategy before training. The toy simulation forces at least one test to be present at every observation.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
