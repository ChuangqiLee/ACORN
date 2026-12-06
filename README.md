# ACORN: Label-free change fusion for longitudinal imaging with missing modalities

Code for the paper *ACORN: Label-free change fusion for longitudinal imaging with missing modalities*
(Chuangqi Li, Ziyu Liu, Jingyi Zhai, Yanpeng Wang, Zijun Sun).

Follow-up imaging often acquires different sources at different visits, as when contrast is withheld. The difference
of two measurements by an any-subset fusion network then mixes disease change with source change. Measuring each visit
with the sources it has (the *as-acquired* change) compares unlike with unlike; measuring both visits with the sources
they share (the *common-subset* change) discards information. **ACORN** fuses these two correlated estimates: it
credits the visit that lacks sources with a fraction of the shift that withholding them causes at a complete visit,
learned without labels from complete visit pairs. The optimal fraction and the cost of every source switch follow in
closed form from the outputs of the fusion system, so ACORN applies without retraining to any fusion system, including
our network **ACORN-K**, which reads every subset of sources from one encoding.

| Result (from the paper) | Value |
|---|---|
| BraTS 2024 GLI, 168 test pairs, six any-subset systems: change error reduction vs as-acquired | 32.9 % (95 % CI 22.7–43.9) |
| Same, vs common-subset | 11.7 % (95 % CI 7.6–15.2) |
| Switch cost predicted without labels, realised / predicted | 0.97 and 0.92 |
| LUMIERE, contrast-enhanced T1 withheld at follow-up: AUROC of ACORN-K enhancing-tumour change for progression | 0.579 as acquired → 0.675 with ACORN (+0.096, 95 % CI 0.060–0.135) |

## Repository layout

```
src/anvs/                         library: data loading, models, losses, training (train.py), evaluation (evaluate_kfam.py)
  models/tandem/tandem_k.py       ACORN-K (any-subset fusion network)
  models/baselines/               HeMIS, RFNet, mmFormer, U-Net and DynUNet baselines
configs/                          training configurations of the 27 models (base_public.yaml + configs/exp/)
scripts/public_multimodal/        BraTS 2024 GLI: unpack, inventory, patient-level splits, preprocessing cache
results/analysis/kfam/            job scripts for training and for validation / calibration evaluation; analysis_k.py
results/analysis/change_fusion/
  spine_eval/                     test-set evaluation jobs; spine_runs.yaml lists the 27 models
  frozen/build_parameters.py      ACORN weights and ACORN-R coefficients from validation + calibration pairs (no labels)
  frozen/confirm_rule_c.py        change-fusion analysis on the BraTS test pairs
  frozen/confirm_rule_c_lumiere.py  change-fusion analysis on LUMIERE
  lumiere/                        LUMIERE inventory, preprocessing and inference
paper/if_v6/gen/fill_results_v6.py  numbers and table bodies of the paper from the analysis outputs
paper/if_v6/figures/              figure scripts (src/) and the case figure (examples/)
paper/if_v5/theory/check_v5/      synthetic-data check of the closed-form results (input of Figure 3)
tests/                            unit tests (no data needed)
outputs/training_logs/            training log and final state of each of the 27 models
outputs/paper_tables/             the result tables as printed in the paper
tools/cluster/build_analysis_env.sh  conda recipe of the analysis environment
```

The 27 models: six any-subset systems (ACORN-K, HeMIS, RFNet, mmFormer, U-Net with two seeds each, DynUNet with
one), a U-Net trained on complete visits only, and 15 networks each trained for one subset of the four sequences.

## Installation

```bash
git clone <this repository> ACORN && cd ACORN
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The code was run with Python 3.11–3.12; versions are listed in `requirements.txt`. Training and evaluation need a GPU.

Paths are set through environment variables:

| Variable | Meaning |
|---|---|
| `ACORN_REPO` | this repository (job scripts need it because Slurm runs a copy of the script) |
| `ACORN_WORK` | work directory for data, caches, checkpoints and analysis outputs (default `/tmp/acorn_work`) |
| `ACORN_CONTAINER`, `ACORN_VENV`, `SINGULARITY` | container image, Python environment inside it and container runtime (default `singularity`), required by the Slurm job scripts (`results/analysis/kfam/jobs/ctr.sh`) |
| `V6_FONT_DIR` | folder with TeX Gyre Termes, used by the figure scripts when Times New Roman is not installed |

The `#SBATCH` headers request generic resources (`--partition=gpu`); adapt them to your cluster.

## Data

Both data sets are public; no image data are included here.

- **BraTS 2024 GLI** (post-treatment glioma, longitudinal): Synapse `syn53708249`.
- **LUMIERE** (longitudinal glioblastoma with expert progression ratings): figshare.

BraTS: extract the downloaded archive with `scripts/public_multimodal/extract_archives.py ARCHIVE --dest <dir>`
(checksum and member checks before anything is written); the extracted folder is the `--root` of the next steps.
LUMIERE: put the downloaded image archive `Imaging-v202211.zip`, its listing (`unzip -l` output, `ARCHIVE_LISTING.txt`)
and the rating table in `$ACORN_WORK/public_data/lumiere_download/`; `results/analysis/change_fusion/lumiere/unpack_images.py`
unpacks the images to `$ACORN_WORK/public_data/lumiere/`.

## Running the pipeline

1. **Prepare BraTS 2024 GLI** (in `scripts/public_multimodal/`): `inventory.py --dataset brats2024_gli --root <dir>`,
   `make_splits.py --dataset brats2024_gli --root <dir>` and `make_splits_v2.py` (patient-level training / validation /
   calibration / test split, fixed seed), `build_cache.py --dataset brats2024_gli`.
2. **Train the 27 models**: the configurations are in `configs/exp/` (they include the fixed in-training validation
   cases drawn by `results/analysis/kfam/jobs/make_val_subsets.py`). Run
   `sbatch results/analysis/kfam/jobs/train_k.sbatch <exp_id>` per model, or
   `PYTHONPATH=src python -m anvs.train --config configs/exp/<exp_id>.yaml`.
3. **Evaluate on validation and calibration**: `eval_val_p100.sbatch`, `eval_calib_p100.sbatch` in the same folder.
4. **Compute the ACORN weights and ACORN-R coefficients** from the 118 validation and calibration pairs, without
   reference segmentations: `python -I results/analysis/change_fusion/frozen/build_parameters.py`, then
   `write_freeze.py`, which records the SHA-256 of the parameters and of the analysis scripts; the analysis refuses to
   run if any of them changed afterwards.
5. **Evaluate on the test set**: `python3 results/analysis/change_fusion/spine_eval/launch_spine.py --submit`.
6. **Change-fusion analysis on BraTS**: `confirm_rule_c.py --role test --single-test-reading` (dry runs with
   `--role val` / `--role calib`).
7. **LUMIERE**: inventory, preprocessing and inference in `results/analysis/change_fusion/lumiere/`
   (`build_inventory.py`, `build_cache.py`, `infer_lumiere.py`, jobs in `jobs/`), `write_freeze_lumiere.py`, then
   `confirm_rule_c_lumiere.py --single-lumiere-reading`.
8. **Numbers and tables of the paper**:

   ```bash
   python -I -B paper/if_v6/gen/fill_results_v6.py \
       --brats   <output folder of step 6> \
       --lumiere <output folder of step 7> \
       --runs    <folder with the training logs, e.g. outputs/training_logs> \
       --out     <output folder>
   ```

   The table bodies it writes are those in `outputs/paper_tables/`.
9. **Figures**: the scripts in `paper/if_v6/figures/src/` (the command is in each script's header); Figure 3 reads
   the output of `paper/if_v5/theory/check_v5/model_g_check.py`. The case figure (`paper/if_v6/figures/examples/`)
   needs the preprocessed BraTS cache and the trained checkpoints; `examples_predict_v6.py` was run on a P100 GPU and
   checks for it.

## Tests

```bash
for t in tests/test_*.py; do python -I -B "$t"; done
```

The unit tests use synthetic data. The LUMIERE tests in `results/analysis/change_fusion/lumiere/tests/` need the
prepared data and checkpoints.

## Acknowledgements

BraTS 2024 and LUMIERE are provided by their respective organisers. HeMIS, RFNet and mmFormer follow the publications
and code of their authors, as noted in each file. `src/anvs/optim/mars.py` and `src/anvs/models/ivnext/` keep the
licence headers of their upstream sources.

## License

MIT (see `LICENSE`). Third-party files keep their own licence headers.
