# Movement-bout notebook index

This is the starting point for the movement-bout analyses. The numbered folders
represent workstreams/phases: defining and exploring bouts in 01, session-wise
neural analyses in 02, shared pooling work in 03, left/right population analyses
in 04, and early-speed population analyses in 05. Each analysis workstream leaves
room for its future follow-ups. Future changes to bout definitions belong in 01;
behavioral exploration specifically for
matching belongs in 03. They are not instructions to rerun every notebook in order.
All 26 notebooks below already exist. Planned work is
listed separately at the end.

## Returning to the project

1. Select the repository's `.venv/Scripts/python.exe` notebook kernel.
2. Start with **movement_bout_characterisation** to review the saved movements,
   coverage and behavioral distributions.
3. Use **early_speed_population_psth** for the pooled speed-response figures,
   **perimotor_psth** to inspect individual neurons, or the session-wise PCA/UMAP
   notebooks for representations and descriptive prediction scores.
4. Read the selected notebook's settings before running it. Some notebooks fit
   models or save results; use existing saved inputs where the notebook allows it.
   Saved figures in notebooks reflect their last execution, not necessarily the
   current input files or a newly selected setting.

Setup works with the kernel directory at the workspace, repository,
`movement_bouts/`, or any numbered notebook folder. Run setup first
in a fresh kernel. Shared helpers live in `movement_bouts/00-utils/`; the setup
cell adds that directory to the import path where needed. Restart an existing
notebook kernel after the move before rerunning setup.

## 00 — Shared utilities

[00-utils/](00-utils/) holds the shared Python helpers and their existing tests.
The notebook folders contain analysis notebooks; the utilities are imported by
their setup cells. See [Shared code and verification](#shared-code-and-verification)
for the module inventory and test command.

## 01 — Quantifying movement bouts

Behavioral definitions, detection and characterization. The pseudopopulation
selection and matching workflow is grouped in folder 03 below.

| Notebook | Question / contents | Inputs and prerequisites | Saved outputs |
| --- | --- | --- | --- |
| [analyse_movement_bouts.ipynb](01-quantifying-movement-bouts/analyse_movement_bouts.ipynb) | Detect movement/immobility bouts; inspect onsets, starting positions and directions. Adds early mean/peak speed and peak latency. | Original AC behavioral feature collections. Check detection settings before rerunning. | Reference bout and session tables plus detection parameters in `data/derived/movement_bouts/`; replaced source versions are archived. |
| [movement_bout_characterisation.ipynb](01-quantifying-movement-bouts/movement_bout_characterisation.ipynb) | Describe whole-bout speed, duration, path length, endpoints, coverage, extremes and hypothetical filters. | Saved bout/session tables and parameters. Defaults to one headstage per animal/session, preferring hs0. | Figures, tables and provenance under `data/derived/movement_bouts/characterisation/` when `SAVE_FIGURES=True`. |

The characterisation notebook's `mean_speed` describes the **whole bout**.
The speed-group PSTHs use a selectable **early** feature; the saved early cap
defaults to 1 s, ending earlier at qualifying immobility.

## 02 — Session-wise analyses

Neural models are fitted separately within each session and condition. This
folder also includes comparisons across session-level results and neuron-type
composition audits. Here, "all windows pooled" means pooling time windows
**within a session**, not assembling neurons from different sessions.

| Notebook | Question / contents | Inputs and prerequisites | Saved outputs |
| --- | --- | --- | --- |
| [analyse_neuronal_activity.ipynb](02-session-wise-analyses/analyse_neuronal_activity.ipynb) | Main premotor workflow: extract counts, fit/browse all-neuron PCA, project playback onto tracking axes, and relate PCs to position, direction and early/peak speed. | Saved bout/session tables. Original counts are needed for extraction; subsequent analyses reuse the saved extraction. | `data/derived/premotor_activity/extracted_-1.2_0/` and setting-specific PCA/evaluation bundles and figures under `runs/analysis_.../`. |
| [premotor_umap.ipynb](02-session-wise-analyses/premotor_umap.ipynb) | Compare raw/corrected UMAPs; browse position/direction; evaluate each session's coordinates. | Saved premotor extraction, current bout labels and matching source metadata. | UMAP models, coordinates, HTML/PNG figures and evaluations under `data/derived/premotor_activity/runs/umap_.../`. |
| [neuron_type_pca.ipynb](02-session-wise-analyses/neuron_type_pca.ipynb) | PCA and position/direction evaluations for one chosen neuron type, with a minimum-unit cutoff. | Saved premotor extraction plus `df_clus_encoding_phd.pkl`; exact neuron IDs must match. | Separate `runs/neuron_type_.../` models, membership, evaluations and figures. |
| [neuron_group_comparison.ipynb](02-session-wise-analyses/neuron_group_comparison.ipynb) | Compare neuron-type PCA scores with the full population and other types on matched sessions. | Saved extraction and classifications. Fits independently of the single-type notebook. | Separate `runs/neuron_group_comparison_.../` bundles, matched tables and figures. |
| [principal_component_psth.ipynb](02-session-wise-analyses/principal_component_psth.ipynb) | Onset-aligned PC1–3 time courses and unit loading bars, using each session's saved tracking PCA axes for both conditions. | Saved all-neuron raw and corrected tracking PCAs, bout tables and original recordings. Inspect `PCA_PATHS`. | Notebook figures and an in-memory cache; no automatic file saving. |
| [neuron_type_composition.ipynb](02-session-wise-analyses/neuron_type_composition.ipynb) | Count neuron types and classification coverage by session, headstage and animal. | Saved session metadata, extraction neuron IDs and classifications; no spike arrays or fitted embeddings required. | Tables, neuron inventory, provenance and figures under `data/derived/neuron_type_composition/`. |
| [umap_cell_composition.ipynb](02-session-wise-analyses/umap_cell_composition.ipynb) | Relate session-level UMAP starting-position scores to cell composition and sampling controls. | Explicit saved composition bundle and UMAP run, including evaluations. Inspect `COMPOSITION_PATH` and `UMAP_RUN_DIR`. | Association bundles, tables, provenance and figures under `data/derived/umap_composition/`. |

Existing PCA/UMAP prediction scores are **descriptive, in-sample fits**, not
held-out decoding performance. Sessions are not independent animals, and a
bout's five time windows are not five independent bouts.

### Navigating the main PCA notebook

`analyse_neuronal_activity.ipynb` currently covers several stages:

- **Sections 1–2:** settings and raw-count extraction. Rerun extraction only when
  needed for changed source observations or extraction settings.
- **Sections 3–7:** prepare windows, inspect activity, fit and save session PCAs.
- **Sections 8–14:** browse saved representations and tracking-axis projections.
  The viewers require section 1 and the corresponding saved run; the projection
  section also reads the saved extraction.
- **Sections 15–22:** position/direction fits and comparisons. Read each section's
  filters and prerequisites before running it.
- **Sections 23–25:** early mean/peak speed fits and score plots using the saved
  PCA selected in section 1; older destination/direction evaluations are not needed.

## 03 — Pooled-bout analyses

Population PSTHs and the pseudopopulation workflow live together here.
Start with **bout-matching-exploration** to choose a population, then use
**build_bout_matching_index** to construct and save assignments. Use
**extract_bout_neural_activity** for shared raw-count extraction with a configurable
pre/post-onset window. Regenerate matching against that exact extraction, then
use **build_neural_pseudopopulation** to assemble the raw count arrays.
**pseudopopulation_psth** displays those saved responses by condition, target
category and common speed groups.
The left/right latent-space analysis is now in workstream 04 below; workstream 05
is reserved for early-speed-specific analyses and their follow-ups.

For population PSTHs, each neuron's mean uses only its own session's bouts, then
recorded neurons are averaged equally. Matching indices instead preserve individual
bout identities. Neural pseudopopulation arrays are assembled in a combined table;
held-out decoders remain planned.

| Notebook | Question / contents | Inputs and prerequisites | Saved outputs |
| --- | --- | --- | --- |
| [perimotor_psth.ipynb](03-pooled-bouts-analyses/perimotor_psth.ipynb) | Single-neuron PSTH/raster browser, overall population PSTHs and population PSTHs by neuron type. Placed here because it also provides the pooled population views. | Saved bouts and original counts/IDs; classifications for the neuron-type section. | Notebook figures and in-memory neuron means; no derived data files. |
| [early_speed_population_psth.ipynb](03-pooled-bouts-analyses/early_speed_population_psth.ipynb) | Population PSTHs by early mean speed, peak speed or peak latency, including Motor/Sensory/Sensorimotor/None panels; 100 ms activity heatmaps and an interval selector. Experience comparison splits sessions 1-6 (Naive) and 7-12 (Experienced), with shared speed bins and axes; a final plot shows linked Naive/Experienced means in every 100 ms bin simultaneously, plus exact differences. | Saved bout/session tables with the selected early feature, original counts/IDs and `df_clus_encoding_phd.pkl` for type panels. Set `SESSION_INDICES=[idx]` for one session, or `None` for all. Experience panels reuse cached unit means, include all neuron types and exclude later sessions. | Notebook figures and in-memory per-unit/group/type/experience means, coverage, binned summaries and Experienced-minus-Naive changes; no derived data files. |
| [bout-matching-exploration.ipynb](03-pooled-bouts-analyses/bout-matching-exploration.ipynb) | Explore category counts and choose a common minimum-bout threshold; inspect neurons retained and animal/headstage coverage before matching. Configurable targets, matching variables and tracking/playback modes. | Saved bout/session tables, extraction parameters and saved neuron IDs. No spike arrays. | Executed previews and an in-memory selection with original candidate bout IDs, exact neuron membership and provenance. No data files or matches are written. |
| [build_bout_matching_index.ipynb](03-pooled-bouts-analyses/build_bout_matching_index.ipynb) | Build separate tracking/playback matching indices using categorical constraints, shared-SD Gaussian-product similarities and optimal assignments without reuse. Inspect references, scores and behavioral distributions. | Saved AC bout/session tables, neuron IDs and extraction metadata/exclusions. Runs independently of the coverage explorer; re-enter its chosen cutoff. Streams source fingerprints without loading spike arrays. | Named runs under `data/derived/pseudopopulation/runs/`: manifests, selection snapshot, seed-specific `matching.pkl` and diagnostic PNGs. No neural pseudopopulation arrays. |
| [extract_bout_neural_activity.ipynb](03-pooled-bouts-analyses/extract_bout_neural_activity.ipynb) | Small parameter/call notebook for reusable native count extraction; defaults to [-1.2, +1.2) s. Optional coverage/exclusion plot. | Saved bout/session tables and parameters plus original counts/IDs. Optional saved session subset; no matching target required. | Shared immutable `data/derived/bout_neural_activity/extracted_<start>_<stop>_<digest>/` folders: counts, neuron IDs, exclusions, summary, parameters and checksummed manifest. Returns metadata by default. |
| [build_neural_pseudopopulation.ipynb](03-pooled-bouts-analyses/build_neural_pseudopopulation.ipynb) | Assemble one raw-count table with explicit condition/target-category columns; inspect common neuron order and per-source behavioral values with is_reference. | Explicit matching.pkl, its exact neural extraction and saved bout/session tables. Regenerate matching when changing extraction. | Matching realization's `neural_populations/extracted_<start>_<stop>__<digest>/`: pseudopopulation.pkl, source_metadata.pkl, neuron_axis.pkl, parameters.json and checksummed manifest.json. |
| [pseudopopulation_psth.ipynb](03-pooled-bouts-analyses/pseudopopulation_psth.ipynb) | Four condition/category panels with the same speed cutoffs and colors. Each pseudobout uses median source-session speed; automatic group count respects the sparsest category/speed cell. Inspect counts, speed distributions and neuron-weighted mean PSTHs. | Explicit saved neural population folder. Metadata/group selection precedes loading count arrays; no original recordings or rematching. | Executed figures, exact means/SEMs, speed assignments and per-neuron traces in notebook memory; no new derived files. |

Population shading is SEM across recorded neuron PSTHs, not bouts or independent
animals. Speed groups can have different contributing neurons/sessions. The
single-neuron browser instead shows SEM across that neuron's bouts.

## 04 ? Left/right pseudopopulation

Analyses of the population matched by initial movement direction, with space for
follow-ups such as decoding and further response characterization. Shared pooling
mechanics stay in 03. See the [workstream notes](04-left-right-pseudopopulation/README.md).

| Notebook | Question / contents | Inputs and prerequisites | Saved outputs |
| --- | --- | --- | --- |
| [left_right_latent_spaces.ipynb](04-left-right-pseudopopulation/left_right_latent_spaces.ipynb) | Shared tracking/playback PCA/UMAP for condition and left/right views. Fixed-width windows, flexible fitting interval and projections outside it; raw/corrected modes, variance curves and rotatable 3D plots. ICA is optional and disabled initially. | Explicit saved neural population folder. Select BIN_WIDTH_S, FIT_WINDOW_S and optional baseline; no new extraction or matching. | Source/settings-bound model and coordinate runs under the population's `analyses/latent_spaces/`; parameters, checksums, PNG and offline HTML views. |

## 05 ? Early-speed pseudopopulation

Analyses and follow-ups using `early_mean_speed` as the matching target.
Shared matching, extraction and assembly stay in 03. See the
[workstream notes](05-early-speed-pseudopopulation/README.md).

| Notebook | Question / contents | Inputs and prerequisites | Saved outputs |
| --- | --- | --- | --- |
| [early_mean_speed_latent_spaces.ipynb](05-early-speed-pseudopopulation/early_mean_speed_latent_spaces.ipynb) | Shared tracking/playback PCA/UMAP, saved speed-category views and PC1 time courses; copied from the left/right workflow with the same temporal settings. | Saved early-mean-speed neural population assembled in 03. Uses its existing category labels without a new speed split. | Models and coordinates under this population's `analyses/latent_spaces/`, with PNG and offline HTML views. |
| [early_mean_speed_ridge.ipynb](05-early-speed-pseudopopulation/early_mean_speed_ridge.ipynb) | All-neuron ridge prediction of median early speed, separately by condition and raw/corrected mode; 50 stratified 80/20 splits with paired training-label shuffles, training-only scaling and inner CV. | Saved early-speed neural population; configurable bin width, analysis interval, baseline and alpha grid. No PCA prerequisite. | Source/settings-bound `analyses/ridge_decoding/ridge_.../` runs: scores, individual predictions, exact splits/permutations, neuron axis, checksums and paired/time-course figures. |
| [early_mean_speed_ridge_statistics.ipynb](05-early-speed-pseudopopulation/early_mean_speed_ridge_statistics.ipynb) | Whole-analysis R2 permutation tests with maximum-R2 correction across the four curves and time bins. | Select the exploratory ridge run for its population and model settings. Choose split and permutation counts. | Statistics and significance figures under `analyses/ridge_statistics/`. |
| [early_mean_speed_ridge_weights.ipynb](05-early-speed-pseudopopulation/early_mean_speed_ridge_weights.ipynb) | Paired held-out R2 curves for full ridge and the equal-weight sum, a ranked coefficient/PSTH viewer, and pooled held-out R2 retaining one coefficient sign or an equal number of the highest and lowest coefficients. | Select the saved ridge run. Run this notebook directly from the top using its saved split and fold assignments. | Saved figures for the default run. Recomputed scores, predictions, coefficients and PSTHs stay in notebook memory. |
| [early_mean_speed_ridge_simulation.ipynb](05-early-speed-pseudopopulation/early_mean_speed_ridge_simulation.ipynb) | Full-bout count simulations from positive, mirrored-negative and neutral PSTHs. Inspect baseline-corrected responses and compare full/top/bottom ridge readouts and bottom-rank recovery. | The saved ridge run supplies the population, target speeds, extraction, baseline and split assignments. Mixtures and template settings are configurable. | Template checks and baseline-corrected decoding curves in the notebook; recomputed scores and templates stay in memory. |
| [early_mean_speed_neuron_type_ridge.ipynb](05-early-speed-pseudopopulation/early_mean_speed_neuron_type_ridge.ipynb) | Equal-size Motor/Sensory/Sensorimotor/None decoding: 50 neurons per type, 50 joint neuron-subset/bout-split repetitions and 200 permutations. Correction is separate within each type's four curves/time bins. | Existing ridge run's population/settings plus `df_clus_encoding_phd.pkl`; no new matching or extraction. | Summary, real scores, permutation-average curves, exact neuron selections, classification inventory/provenance and comparison PNG under population `analyses/neuron_type_ridge_statistics/`. |
| [early_mean_speed_motor_sensorimotor_ridge.ipynb](05-early-speed-pseudopopulation/early_mean_speed_motor_sensorimotor_ridge.ipynb) | Motor and Sensorimotor decoding with 150 neurons per type, 50 repetitions and 200 permutations. Within-type R2 significance and descriptive MAE. | Same population, ridge settings and classification file as the four-type run. | R2 and MAE scores, permutation averages, plots and exact neuron selections under `analyses/neuron_type_ridge_statistics/motor_sensorimotor_n150_…/`. |
| [early_mean_speed_experience_ridge.ipynb](05-early-speed-pseudopopulation/early_mean_speed_experience_ridge.ipynb) | Naive sessions 1-6 versus experienced sessions 7-12, all neuron types. One fixed 339-neuron population each (six naive neurons randomly excluded once), 50 bout splits and 200 permutations. Separate R2 correction per experience group; descriptive MAE. | Existing ridge population/model settings and saved source-session metadata; no classification, extraction or rematching. | Real R2/MAE per split, both permutation-average tables, exact fixed selections, inventory, parameters and naive/experienced plots under `analyses/experience_ridge_statistics/`. |
| [early_mean_speed_experience_speed_check.ipynb](05-early-speed-pseudopopulation/early_mean_speed_experience_speed_check.ipynb) | Compare cohort speed medians and within-group IQRs by condition and speed category. Preview how median-error and IQR cutoffs jointly affect retained pseudobouts. | Explicit completed experience run; verifies metadata/axis hashes and uses its exact saved neuron selections. Metadata only, no spike arrays or decoder fits. | Executed plots/tables, comparison pickle, CSVs, source fingerprints and PNGs in the completed run's `speed_target_check/` subfolder. |

## Data locations and dependencies

All paths below start at the **workspace**, one level above the Git repository:

```text
etheremin/
├── data/
│   ├── *_feature_ss, *_data_ss, *_neuron_idx_ss  # Original recordings
│   ├── df_clus_encoding_phd.pkl                # Neuron classifications
│   └── derived/
│       ├── movement_bouts/                     # Reference bouts and sessions
│       ├── premotor_activity/
│       │   ├── extracted_-1.2_0/               # Saved native premotor counts
│       │   └── runs/                           # PCA/UMAP models and evaluations
│       ├── bout_neural_activity/               # Shared pre/post-onset raw extractions
│       ├── neuron_type_composition/
│       ├── umap_composition/
│       └── pseudopopulation/runs/               # Selection and behavioral matching indices
└── etheremin_project/
    ├── .venv/
    └── movement_bouts/
        ├── README.md                          # This index
        ├── ANALYSIS_DATA_FORMAT.md
        ├── 00-utils/                          # Shared Python helpers and tests
        ├── 01-quantifying-movement-bouts/
        ├── 02-session-wise-analyses/
        └── 03-pooled-bouts-analyses/
```

- **Reference tables → characterisation and PSTHs.** PSTHs read the original
  counts directly; the saved premotor extraction is not required.
- **Reference tables + original counts → premotor extraction → PCA/UMAP.**
- **Saved PCA + original counts → PC time courses.**
- **Saved neuron IDs + classifications → composition audit.**
- **Composition audit + saved UMAP evaluations → composition associations.**
- **Coverage settings + saved bout/extraction metadata → matching index.**
- **Explicit matching index + its exact shared extraction → combined neural pseudopopulation.**

Pseudopopulation matching outputs have one configuration folder named with target,
matching variables, minimum count, balanced K and a source/settings digest. It holds
`manifest.json` and `selection.pkl`; `realizations/seed_42/` holds `matching.pkl`,
its manifest and diagnostics. Choose the exact matching path explicitly downstream.
Tracking/playback are separate categories in that bundle and share a single saved
neuron axis. Each saved headstage entry is matched independently; regions are explicit
and the current source tables are AC-only. Different or corrupted runs are never overwritten.

Each realization's `neural_populations/` subfolder links the assembled data to that
matching index and extraction. All tracking/playback and target-category groups
are rows in one table. Source metadata preserves every contributing bout's actual
behavior and `is_reference`; no separate reference table is added. Shared raw counts
remain in `bout_neural_activity/`. Select full pseudobout keys, not local IDs alone.

Original bout/session IDs and neuron order are retained throughout. Saved models
validate their source tables; changing settings or moving a notebook is different
from changing its source observations. See [ANALYSIS_DATA_FORMAT.md](ANALYSIS_DATA_FORMAT.md)
for the data contract and [project guidance](../AGENTS.md) for detailed conventions.

## Planned work

- **03: matching sensitivity across realizations.** The separate index-building
  notebook now implements scoring, assignments, diagnostics and saving. Future
  comparisons can vary reference subsets or anchors; no similarity cutoff or reuse
  is applied in the current implementation.
- **03: pseudopopulation decoding — not implemented yet.** Assembly now preserves
  jointly recorded neurons within each saved entry. With no source-bout reuse, split
  by the full pseudobout key afterward and keep all its time windows together.
  This is the intended direction for future early-speed decoding and other analyses;
  decoder and target choices remain open.

## Shared code and verification

Shared Python files and tests live in [00-utils/](00-utils/):

- `utils.py`: bout detection/saving, premotor extraction, PCA and viewers.
- `neural_extraction.py`: reusable pre/post-onset raw extraction, provenance,
  verified reuse and metadata-only coverage plots; legacy extractors delegate here.
- `evaluation.py`: label fits, score comparisons and composition associations.
- `psth.py`, `pc_psth.py`: neuron and PC onset-aligned activity helpers.
- `umap_analysis.py`: UMAP fitting and plotting.
- `bout_matching.py`: categorical coverage, fixed population selection and cached threshold controls.
- `pseudopopulation_matching.py`: extraction-availability screen, deterministic assignments,
  index validation, quality diagnostics and immutable saved matching runs.
- `pseudopopulation.py`: combined raw neural assembly, exact source checks, per-source
  behavior/reference flags, fixed neuron order and verified metadata-only reload.
- `pseudopopulation_psth.py`: session-median speed labels, common speed cutoffs,
  count-aware group selection and neuron-weighted descriptive PSTHs.
- `pseudopopulation_latent.py`: fixed-width population observations, shared
  PCA/UMAP/optional ICA fits, time selection, projection, saved runs and plotting.
- `pseudopopulation_latent_views.py`: additional combined tracking/playback views
  colored by left/right, using saved coordinates without refitting.
- `pseudopopulation_ridge.py`: paired held-out all-neuron speed decoding,
  training-only scaling/alpha selection, saved splits, predictions and score plots.
- `pseudopopulation_ridge_statistics.py`: in-memory whole-analysis R2 permutations,
  corrected p-values and significance plots; the statistics notebook saves final outputs.
- `test_*.py`: existing checks, including tests that execute notebook cells.

Run from the repository root:

```powershell
.venv/Scripts/python.exe -m unittest discover -s movement_bouts/00-utils
```

The December 2026 reorganization moved notebooks and updated setup, links and
test paths. Existing analysis settings, saved cell outputs and data/result
locations were retained.
