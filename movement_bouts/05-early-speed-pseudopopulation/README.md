# Early-speed pseudopopulation

Analyses and follow-ups using a population matched by `early_mean_speed` categories.

Run [early_mean_speed_latent_spaces.ipynb](early_mean_speed_latent_spaces.ipynb)
for shared tracking/playback PCA/UMAP, speed-category views and PC1 time courses.
It uses the saved speed-matched population: two common speed categories, 60 bouts
per category/condition, 43 session entries and 823 neurons. Category boundaries
come from the matching run; the analysis does not split speed again.

Reuse the matching, shared extraction and neural-assembly notebooks in
[03-pooled-bouts-analyses](../03-pooled-bouts-analyses/) and shared code in
[00-utils](../00-utils/). Saved data remain under explicit target-specific runs
in the workspace data directory.

Check `POPULATION_DIR`, `BIN_WIDTH_S`, `FIT_WINDOW_S` and `BASELINE_WINDOW_S` before
running. Models and figures are saved beneath that population's
`analyses/latent_spaces/` directory.
