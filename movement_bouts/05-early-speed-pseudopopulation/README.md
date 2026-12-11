# Early-speed pseudopopulation

Analyses and follow-ups using a population matched by `early_mean_speed` categories.

Run [early_mean_speed_latent_spaces.ipynb](early_mean_speed_latent_spaces.ipynb)
for shared tracking/playback PCA/UMAP, speed-category views and PC1 time courses.
It uses the saved speed-matched population: two common speed categories, 60 bouts
per category/condition, 43 session entries and 823 neurons. Category boundaries
come from the matching run; the analysis does not split speed again.

Run [early_mean_speed_ridge.ipynb](early_mean_speed_ridge.ipynb) to predict each
pseudobout's session-median speed directly from all neurons. It compares tracking
and playback in raw and baseline-subtracted modes, with 50 paired real/shuffled
80/20 splits per time bin. Scaling and five-fold alpha selection use training
data only. Held-out MAE/R², paired improvements, individual predictions and exact
split/shuffle assignments are saved under `analyses/ridge_decoding/` within the
selected population. Repeated splits describe variability, not independent N.

[early_mean_speed_ridge_statistics.ipynb](early_mean_speed_ridge_statistics.ipynb)
is the separate statistical follow-up: select a saved exploratory ridge run, set
split/permutation counts, compute R2 permutation tests, plot corrected significance,
and save final results. It reads the saved run's population and model settings.
Its CPU alpha search reuses fold-specific scaling and matrix decompositions across
all alpha candidates, preserving the original CV and final ridge fit. Rerun the
calculation cell to load the updated helper automatically.
Section 6 also compares the saved real/shuffled split scores directly using the
approximate Nadeau-Bengio corrected resampled paired t-test and Holm correction.
Run setup/settings, then jump to section 6; it requires no neuronal loading or refits.

[early_mean_speed_neuron_type_ridge.ipynb](early_mean_speed_neuron_type_ridge.ipynb)
compares equal-size Motor, Sensory, Sensorimotor and None populations on the same
pseudobouts. Each of 50 repetitions draws 50 distinct neurons per type and uses
a shared 80/20 bout split; selections stay fixed across conditions, modes, bins
and all 200 permutations. Maximum-R2 correction is separate within each type
(80 points with the current settings). Missing classifications are excluded,
never counted as None. Bands show 16-84% across joint neuron-subset/bout-split
repetitions. Save final results and exact selected neuron IDs under population
`analyses/neuron_type_ridge_statistics/`. No direct between-type tests are run.

[early_mean_speed_experience_ridge.ipynb](early_mean_speed_experience_ridge.ipynb)
compares naive sessions 1-6 with experienced sessions 7-12, using all neuron
types. Saved collection-session indices are zero-based: 0-5 versus 6-11; later
sessions are excluded. Retain all 339 experienced neurons and randomly exclude
six of the 345 naive neurons once (seed42). These two fixed populations are used
for all 50 train/test splits, bins, modes, conditions and 200 permutations.
R2 maximum correction is separate within each experience group (80 points).
Held-out MAE is saved for real splits and all permutation-average curves,
and plotted descriptively. Only naive/experienced curves are shown, with no
general-population reference or direct between-group test. Final results and
exact fixed selections save under `analyses/experience_ridge_statistics/`.

[early_mean_speed_experience_speed_check.ipynb](early_mean_speed_experience_speed_check.ipynb)
checks whether the shared speed targets represent the naive/experienced source
bouts similarly. Select a completed experience run; it uses the exact saved
neuron membership and verifies metadata hashes, without loading spike arrays
or fitting models. Compare equal-session cohort medians with the original
all-session median target, inspect condition/category-specific differences and
the largest mismatches, including later-session contributions to the target.
Executed results and small diagnostic files save beside the selected run in
`speed_target_check/`. No rows are filtered, labels changed or matches rebuilt.

Reuse the matching, shared extraction and neural-assembly notebooks in
[03-pooled-bouts-analyses](../03-pooled-bouts-analyses/) and shared code in
[00-utils](../00-utils/). Saved data remain under explicit target-specific runs
in the workspace data directory.

Check `POPULATION_DIR`, `BIN_WIDTH_S`, `FIT_WINDOW_S` and `BASELINE_WINDOW_S` before
running. Models and figures are saved beneath that population's
`analyses/latent_spaces/` directory.
For ridge, choose `ANALYSIS_WINDOW_S` instead of `FIT_WINDOW_S`; every selected
complete bin gets a separate model. The default is the 500 ms pre-onset bin.
