# eTheremin project context

## Notebook organization (December 2026)

- Start at `movement_bouts/README.md` for the linked notebook inventory, prerequisites,
  outputs, run order and planned work. The repository `README.md` links there.
- Notebooks live in numbered workstreams: `01-quantifying-movement-bouts/`,
  `02-session-wise-analyses/`, `03-pooled-bouts-analyses/`,
  `04-left-right-pseudopopulation/` and `05-early-speed-pseudopopulation/`
  under `movement_bouts/`.
  Shared Python helpers and tests live in `movement_bouts/00-utils/`;
  the index and `ANALYSIS_DATA_FORMAT.md` remain in `movement_bouts/`.
- User organizes numbered folders as workstreams/phases, not solely by input data
  type. Folder 01 is the movement-bout exploration/definition workstream, including
  future changes to bout definitions. Folder 03 holds work toward matching and
  pseudopopulation construction, including behavior-only selection/exploration.
- Folder 04 contains the left/right-specific analysis and its future follow-ups;
  folder 05 contains early-mean-speed-specific analyses and follow-ups.
  Shared matching/extraction/assembly remain in 03 and Python helpers in 00-utils.
  The former 03/pseudopopulation_latent_spaces.ipynb is now
  04-left-right-pseudopopulation/left_right_latent_spaces.ipynb. This was a file move
  with title/link changes only; preserve its settings, outputs and saved data paths.
- Use `.venv/Scripts/python.exe` from the repo. Notebook setup supports kernel working
  directories at the workspace, repo, movement_bouts or numbered notebook folders.
  Notebook setup locates `movement_bouts/00-utils/` and adds it to `sys.path`
  before importing helpers. Keep module names (`utils`, `evaluation`, etc.)
  unchanged for saved-model compatibility. Restart old kernels after the move.
  Add setup before imports when creating a notebook; do not rely on `../../data`.
- The reorganization preserves notebook cell order, settings and saved outputs,
  and keeps all original/derived data in the workspace `data/` directory.
- Folder 03 groups bout-matching exploration, saved matching-index construction
  and neural assembly with pooled analyses. Early-speed ridge decoding lives in 05.
  Existing pooled PSTHs average each neuron's own-session bouts
  first and then weight recorded neurons equally; they do not construct pseudobouts.
- Run tests from the repo with `.venv/Scripts/python.exe -m unittest discover -s movement_bouts/00-utils`.
  Tests that execute notebook cells must use the new paths.

## Bout coverage and threshold explorer

- `movement_bouts/03-pooled-bouts-analyses/bout-matching-exploration.ipynb` reads current
  bout/session tables and saved extraction neuron IDs/parameters only. Verify source
  hashes with `validate_bout_sources`; no spike arrays, neural extraction or fitting.
- Settings: TARGET_COLUMN, either TARGET_CATEGORIES (raw value -> label) or TARGET_EDGES
  (left-closed/right-open), MATCH_COLUMNS, SESSION_INDICES, TRACKING_PLAYBACK_MODE
  (`split`/`combined`), REQUIRE_SAME_SESSIONS_TRACKING_PLAYBACK. Default target is
  initial_direction left/right; matching variables are early_mean_speed/initial_position.
  Finite matching values and valid target/condition are required. No similarity score yet.
- `00-utils/bout_matching.py` preserves original IDs/order, fills absent categories
  and absent conditions with zero counts, and uses one integer threshold >=1,
  inclusive in every required category. Shared split selection also requires both
  conditions. Combined mode sums bouts within idx but counts each neuron's membership once.
- User chose INITIAL_THRESHOLD=55 as the exploratory starting cutoff per required
  category, balancing bout availability and neuron retention. This is not a power guarantee.
- Category histograms have common bins/axes and no cutoff. The subsequent cached
  slider/dropdown shows neurons retained/sessions kept/sessions removed with one red
  vertical cutoff. Summaries are per dataset; do not sum split neuron totals.
  The animal/headstage recap retains fixed initial denominators, including zeros;
  no separate table aggregates session entries across an animal's headstages.
- `selected_population` updates in place and retains settings/source fingerprints,
  threshold, session decisions, original candidate bout IDs and exact neuron IDs.
  Counts are behavioral eligibility before neural bounds, similarity or train/test
  filtering. No matches or files are saved. Notebook has executed histograms and
  an interactive threshold view; the redundant static threshold section was removed.
- `00-utils/test_bout_matching.py` covers zeros, category boundaries, split/shared/
  combined semantics, original IDs, fixed group denominators, threshold curves and
  cached widget changes. The explorer counts saved session entries, not independent
  animals/recording days.
- User decision for the first matching implementation: treat each saved idx/headstage
  entry separately. Skip cross-headstage physical-event alignment/auditing for now;
  do not make that audit a prerequisite. Keep each entry's jointly recorded neurons
  on its own selected real bout. This supersedes the earlier reviewer recommendation.
- Verified current scope: all 80 saved bout/session entries are AC, so the cutoff-55
  population is AC-only. Original FETA hs1 and HERCULE hs1 collections are PMC and
  exist on disk, but are not included in the saved bout tables/extraction. Adding PMC
  needs an explicit scope extension; never silently mix regions or relabel them.

## Saved pseudopopulation matching indices

- `movement_bouts/03-pooled-bouts-analyses/build_bout_matching_index.ipynb`
  runs independently of the coverage explorer. Reproduce its chosen target, matching
  variables, regions/session scope and MIN_ELIGIBLE_BOUTS (default55). Matching
  requires split tracking/playback with shared sessions and neuron order. Conditions
  and target categories are mandatory constraints, never pooled during assignment.
- `00-utils/pseudopopulation_matching.py` screens saved extraction scope, half-open
  neural bounds and saved exclusions before thresholding. No spike arrays are loaded;
  the neural pickle is fingerprinted using streamed chunks. Assembly must validate arrays.
- Balanced K is the actual smallest retained session/category/condition count.
  Each category/condition chooses its smallest reference pool, ties by saved session
  order; candidates are sorted by original bout ID, excess reference bouts sampled
  with recorded default seed42. References occupy their own rows. Each saved idx
  is independent; no cross-headstage alignment/audit prerequisite.
- Shared sigma is sample SD (ddof1) over all retained eligible real bouts, once per
  saved bout ID across conditions/categories. Constant variables contribute factor1.
  Similarity is product(exp(-.5*((candidate-reference)/sigma)**2)); no rejection cutoff.
  Rectangular linear_sum_assignment(maximize=True) maximizes SUM of similarities,
  not median or summed log similarity. Every candidate is used at most once.
- `matching_index`: original session idx columns; MultiIndex rows
  (condition,target_category,pseudo_bout_id). Bundle also stores reference IDs/values,
  per-variable signed/standardized differences and scores, per-entry total scores,
  shared original neuron axis, candidate counts, selection, source hashes and versions.
  Validators check original labels/membership, K, no reuse, references and neuron order.
- Save under `data/derived/pseudopopulation/runs/{target}__match-{variables}__min...__k...__{digest}/`.
  Root manifest/selection.pkl identify configuration; realizations/seed_42 contains
  matching.pkl, its manifest and quality/mismatch/behavior PNGs. Reuse an identical
  realization; refuse different/corrupt existing files. Never silently choose latest.
- Notebook includes executed plots and a reload validation. No neural arrays or
  decoder outputs are created. Diagnostics separate perfect anchor self-matches.
  Build-first/split-after applies to saved bout IDs without reuse; keep all windows
  of a pseudobout together and train neural preprocessing on training data only.
- `test_pseudopopulation_matching.py` verifies brute-force optimality on tiny cases,
  category/condition membership, no reuse, original IDs/axis, determinism, constant
  variables, extraction bounds, save/reload and non-overwrite behavior.

## Reusable neural extraction

- `00-utils/neural_extraction.py` provides `extract_bout_neural_activity`, with
  keyword parameters data_dir, bout_dir, output_root, window_s=(-1.2,1.2),
  session_indices=None and load_counts=False. DT comes from saved bout parameters.
  Preserve native count dtype/resolution, original bout IDs and original unit order.
  Extract complete half-open windows only; report invalid onsets and recording bounds.
- `03-pooled-bouts-analyses/extract_bout_neural_activity.ipynb` is a small reusable
  parameter/call/optional-coverage-plot notebook. It extracts all bouts in the selected
  saved session scope, without target filtering, matching or neural preprocessing.
- Save shared extractions outside matching runs under
  `data/derived/bout_neural_activity/extracted_<start>_<stop>_<digest>/`.
  Each contains counts, neuron IDs, exclusions, session summary, parameters and a
  manifest. Identity includes source/implementation hashes, settings and versions;
  publish after source verification, reuse checksum-verified output, never overwrite
  corrupt/incomplete output. Defaults return paths and small metadata, not spike arrays.
- Extraction holds the compatible monolithic output table plus one raw collection
  in memory (about 3.5 GB of arrays for the current full 480-bin scope, plus overhead).
  Saving and hashing stream to files without a second full serialization buffer.
- Legacy `utils.py` premotor extractors delegate to the generic core while retaining
  their pre-onset-only signatures/policy. `prepare_pca_input` remains premotor-only.
  Existing saved matching indices retain their explicit old extraction fingerprints;
  regenerate matching using the intended extraction before neural assembly.
- Tests cover exact slices/bounds, dtype/IDs/order, legacy policy, metadata-only reuse,
  source changes, corrupt output and failure cleanup. Development uses synthetic
  recordings; do not run the full real-data extraction as an implementation check.

## Neural pseudopopulation assembly

- `00-utils/pseudopopulation.py` provides `build_pseudopopulation` and
  `load_pseudopopulation`. The notebook `03-pooled-bouts-analyses/build_neural_pseudopopulation.ipynb`
  uses explicit matching_path, extraction_dir and bout_dir. Default load_counts=False
  returns metadata/paths; counts are still assembled and saved.
- User chose one combined DataFrame for all condition/target-category groups:
  ordinary columns condition (0 tracking/1 playback), condition_name,
  target_category, pseudo_bout_id and spike_counts. The RangeIndex is a row position;
  semantic identity is the full (condition,target_category,pseudo_bout_id) key.
  Equal local IDs across groups do not imply paired trials.
- Concatenate each saved session's selected real bout along the exact saved neuron
  axis. Preserve jointly recorded neurons, native count dtype/resolution and original
  bout IDs. Each saved idx/headstage remains independent. No preprocessing or fitting.
- Matching must use the exact extraction being assembled: window/metadata and
  counts/IDs/exclusion fingerprints must agree. Regenerate matching when changing
  extraction; its score is unchanged, eligibility is rescreened. Validate original
  behavior/session identities, membership, no reuse, unit order, complete bounds,
  array shapes and finite nonnegative integer-valued counts. Never drop/rematch rows.
- Save beneath the matching realization's `neural_populations/extracted_<start>_<stop>__<digest>/`:
  pseudopopulation.pkl, source_metadata.pkl, neuron_axis.pkl, parameters.json and
  manifest.json. Verify source/output hashes, publish from staging, reuse verified
  identical output and refuse corrupt/different output. Shared extraction stays outside.
- source_metadata has one ordinary row per pseudobout x session: full pseudobout
  key, idx, bout_id, all actual bout metadata (including matching variables),
  window_start_bin/window_stop_bin, and is_reference. Exactly one reference per
  pseudobout. User explicitly rejected an additional reference table or separate
  reference-value columns in the neural output. Existing matching.pkl is unchanged
  in format and still contains its own original reference/quality diagnostics.
- Source intervals support later overlap checks. Keep every time window of a
  pseudobout together in decoding and fit neural preprocessing on training data only.
- Initial assembly uses the existing wide extraction `extracted_-1.2_1.2_d4dbff79bb17`.
  Matching was regenerated against it as run `...__1af917c94c42`, seed42: 55 per
  condition/category, 220 combined rows, 51 sessions, 1,036 neurons, 480 time bins.
  The one boundary exclusion in the wide extraction does not reduce this population.
- Synthetic tests verify exact concatenated neuron/time slices, categorical columns,
  actual per-source matching values, is_reference, target switching, metadata-only
  reuse, invalid IDs/labels/shapes/counts, changed sources, corruption and cleanup.

## Pseudopopulation PSTHs by early speed

- `03-pooled-bouts-analyses/pseudopopulation_psth.ipynb` loads the explicit saved
  combined population and plots tracking/playback x target-category panels.
  Helpers live in `00-utils/pseudopopulation_psth.py`; no extraction/rematching.
- User chose each pseudobout's median early_mean_speed across contributing sessions,
  with each session weighted once. Preserve full pseudobout keys; source metadata
  stays authoritative. Show source-speed IQR to expose within-pseudobout mismatch.
- User explicitly requires ONE common speed split for ALL panels. Estimate common
  quantile edges once over all pseudobouts; never fit edges separately by condition
  or target category. Colors and histogram bins are shared too. Tied speeds are
  never divided by rank. Bins are left-inclusive/right-exclusive, final upper inclusive.
- Default automatic mode chooses the largest split <= MAX_SPEED_GROUPS=3 with
  >= MIN_BOUTS_PER_SPEED_GROUP=10 in every condition/category/speed cell. This is
  a descriptive display rule, not a power guarantee. N_SPEED_GROUPS permits an
  explicit common count; SPEED_EDGES permits explicit common edges. Report sparse
  and empty cells. If no split meets the minimum, retain one group and flag it.
- Initial data choose two groups, cutoff 3.58915538 position units/s: tracking
  left/right 31/24 each, playback left 26/29 and right 22/33. Common three-group
  quantiles leave 9 tracking-left high-speed bouts, below the default minimum.
- Average bouts within each neuron/group, then weight all 1,036 neurons equally.
  SEM shading is across neuron mean PSTHs, not bouts or independent animals.
  Defaults mirror existing PSTHs: native .005 s bins, each bout/neuron's own raw
  baseline [-1,-.7), Gaussian sigma .01 s, display [-.5,1). None baseline gives
  raw rates; zero sigma disables smoothing. Smooth the full extraction before
  display cropping; symmetric smoothing can spread responses across onset.
- Notebook retains executed speed-distribution/PSTH figures and in-memory exact
  summaries, group membership and per-neuron traces. Counts load once per explicit
  saved path. No new derived data files or models. Tests cover session medians,
  shared boundaries, sparse categories/ties, neuron weighting, baseline, SEM and plots.

## Shared pseudopopulation latent spaces

- `05-early-speed-pseudopopulation/early_mean_speed_latent_spaces.ipynb` copies the
  left/right workflow for the saved early-mean-speed-target population: min60/k60,
  matching initial_position/initial_direction, seed42, 240 pseudobouts, 43 session
  entries and 823 neurons. It preserves the source's 500 ms bins, [-.5,0) fit and
  [-.7,-.5) baseline, uses existing target_category labels without a new speed split,
  and saves under its own population. Shared plotting APIs still call category
  coloring "direction"; notebook titles/exports explicitly say early speed.
- `04-left-right-pseudopopulation/left_right_latent_spaces.ipynb` adapts PCA/UMAP
  to the combined population. User accepted a shared tracking/playback fit initially;
  both direction categories enter fitting, labels only annotate the results.
  Condition differences may dominate leading PCs. Show condition-colored and
  direction-colored views of the same coordinates. Independent raw/corrected modes
  have different axes; condition panels within each mode share axes and limits.
- `00-utils/pseudopopulation_latent.py` separates fixed-width temporal preparation,
  fitting, projection, saved runs and plotting. Existing premotor helpers stay intact.
  Bin the full [-1.2,1.2) extraction into onset-anchored 100 ms count-derived rates:
  24 windows/pseudobout, 5,280 observations x 1,036 neurons. No Gaussian smoothing,
  neuron variance normalization or hidden PCA preprocessing of UMAP.
- Observations use the unique four-part index
  (condition,target_category,pseudo_bout_id,bin_start_s). Integer neuron_column
  features follow the saved neuron_axis exactly. Source-session median speed and
  other pseudobout metadata annotate labels; no behavioral label enters fitting.
- BIN_WIDTH_S=.1 is independent of FIT_WINDOW_S (default[-.5,0), five windows;
  [-1,.2) gives twelve). Require complete bins, grid-aligned bounds inside extraction.
  Extraction edges need not align to BIN_WIDTH_S: retain complete onset-anchored
  bins inside extraction and report binned_window_s and unused_edge_s. A 500 ms
  width on [-1.2,1.2) yields four bins over [-1,1); fitting [-.5,0) uses one per
  pseudobout. Partial analysis edges remain available to raw baseline calculation.
  Reject widths with no complete bin. FIT_CONDITIONS defaults(0,1); (0,) learns
  tracking axes and projects playback.
  Raw and optional baseline-subtracted modes use each bout/neuron's own unsmoothed
  baseline counts. BASELINE_WINDOW_S defaults[-1,-.7); it must be pre-onset and inside
  extraction, independent of fit range. Report baseline/fit overlap if the user
  includes baseline bins in a broad analysis rather than silently changing baseline.
- Fit only selected rows and project all others with the same model/mean. Fitted
  UMAP rows retain fit_transform coordinates; only other rows call transform.
  UMAP uses 3D, Euclidean, 30 neighbors, min_dist .1, seed42, init=random, n_jobs1,
  compatibility_layout=True. PCA uses full SVD without whitening, all components
  by default. Optional RUN_ICA=False initially; FastICA uses a limited component
  count, whitening and a seed; nonconvergence is an error.
- Default VIEW_WINDOW_S equals FIT_WINDOW_S; other complete windows can be shown
  as projections. Hover exposes full keys, bin intervals and is_fit_observation.
  User removed the per-bin mean points/trajectories: notebook plots individual
  observations only, passing show_trajectories=False to both plotting helpers.
  Static 2D and rotatable 3D views use selectable components;
  direction Left=blue/Right=red, condition Tracking=red/Playback=black.
- User also requested left/right views with tracking and playback overlaid. The
  notebook adds static 2D and rotatable 3D "Tracking + Playback together" views
  for every method/mode, alongside separate condition panels. Plot-only helpers
  live in `00-utils/pseudopopulation_latent_views.py`; they reuse saved coordinates,
  retain condition/full-key hover metadata and add no per-bin means or refitting.
- At the user's later request, notebook section 6 separately averages saved PC1
  scores over pseudobouts per 100 ms bin: left/right curves overlaid in tracking,
  playback and combined panels, for raw/corrected modes. This does not restore
  means on latent scatterplots. `PC1_TIME_WINDOW_S=None` shows all saved bins,
  including projections outside the shaded fitting interval. No additional score
  baseline, smoothing or PCA fitting. SEM is across pseudobouts; combined panels
  preserve both conditions' distinct full keys. Exact summaries stay in memory;
  a PNG is saved under views/. Preserve the user's current notebook settings
  (baseline was changed to [-.7,-.5) after initial fitting).
- Save models/labeled coordinates, parameters and a checksummed manifest beneath
  the population's `analyses/latent_spaces/latent_<width>ms__fit<start>_<stop>__<digest>/`.
  Identity binds source hashes, actual prepared values/labels/neuron order, settings,
  implementation and versions. Verified existing runs are reused. An unseeded run
  gets a separate realization ID. PNG/offline HTML views are under views/ with a
  digest of display settings; plotting does not refit.
- Synthetic tests verify native count/baseline arithmetic, complete observation
  identities, positive fit endpoints, fixed bin width, shared fit means, no fit
  contribution from outside-window observations, tracking-only projection, UMAP
  fit-versus-transform rows, optional ICA, cache integrity and shared plot axes.

## Early-speed pseudopopulation ridge decoding

- `05-early-speed-pseudopopulation/early_mean_speed_ridge.ipynb` predicts the
  equal-session median early speed directly from all saved neurons, without PCA.
  Four groups are Tracking/Playback x raw/baseline_subtracted (not slow/fast).
  Initial settings: 500 ms bins, analysis[-.5,0), baseline[-.7,-.5), 50 repeats,
  80/20 train/test, seed42, nine positive log-spaced alphas from 1e-3 to 1e5.
- `00-utils/pseudopopulation_ridge.py` splits full pseudobout keys within condition,
  stratified by saved speed categories. Current per-condition split is 96 train /
  24 test. Reuse exact outer splits and inner five-fold category-stratified CV
  assignments across all modes/bins. StandardScaler is inside the Ridge pipeline,
  fitted on each inner training fold and refitted only on outer training rows.
  Alpha minimizes inner validation MAE; outer test labels never tune parameters.
- Each split has one training-speed permutation across categories within condition,
  shared across raw/corrected modes and bins. Refit and retune the null separately;
  test targets stay original. Training metrics use fitted (permuted for null)
  targets, with original targets also retained in prediction rows. Save exact
  source pseudobout keys for permutations and inner validation-fold membership.
- Report test MAE/R2 and paired shuffle improvement for four groups; keep training
  and constant-training-mean diagnostics. Time curves show mean and 16–84% repeat
  ranges, not confidence intervals. Overlapping repeats are not independent N;
  inference is conditional on this saved pseudopopulation realization.
- Verified source/settings/prepared-values/implementation/version-bound results
  live under population `analyses/ridge_decoding/ridge_<width>ms__window<start>_<end>__<digest>/`.
  Save ridge_results.pkl (scores/predictions/splits/neuron_axis/settings), scores.csv,
  parameters.json and a checksummed manifest; PNGs under views/. Existing verified
  runs are reused, conflicting/corrupt outputs are not overwritten.
- `test_pseudopopulation_ridge.py` checks complete identities, no train/test reuse,
  common split/permutation membership, train-only scaling, actual metric arithmetic,
  known-signal recovery, determinism, input validation, saved integrity and plots.

## Ridge statistical follow-up

- Keep `early_mean_speed_ridge.ipynb` as the exploratory record. Statistical tests
  live in separate `05-early-speed-pseudopopulation/early_mean_speed_ridge_statistics.ipynb`.
  User explicitly rejected export jobs, command-line wrappers, checkpoints and resume
  support. Do not reintroduce them. Use a direct function call and save final outputs.
- The new notebook selects RIDGE_RUN_DIR and reuses its population, bin/baseline,
  model and CV settings. N_SPLITS (None = saved count) and N_PERMUTATIONS are distinct.
  `00-utils/pseudopopulation_ridge_statistics.py` computes in memory; notebook saves
  final statistics.pkl, summary.csv, parameters.json and PNG in a dated folder under
  population analyses/ridge_statistics/. Leave exploratory settings/outputs intact.
- Each null ID permutes speed and its splitter category within condition across both
  categories. Apply the same assignment across modes, bins and train/test. Re-run
  fixed seeded outer/inner stratification rules; StandardScaler and alpha selection
  use training only. Each observed/null statistic is mean held-out R2 across splits.
- One-sided +1 p-values and maximum-R2 correction span all selected bins/curves.
  Inference is conditional on the fixed population and within-condition exchangeability;
  splits are not independent experimental N. Overall four-group inference is separate.
- Permutation statistics use a faster CPU alpha search: fit StandardScaler once per
  inner training fold and share one Gram-matrix eigendecomposition across all alphas.
  Use the smaller primal/dual system, clip roundoff-negative eigenvalues, and preserve
  unweighted mean validation MAE selection. Refit the selected alpha with the original
  sklearn scaler/Ridge on outer training rows. Numerically ambiguous alpha comparisons
  fall back to original GridSearchCV. No CV, scaling, target or permutation rules change.
  Calculation cell reloads the updated helper automatically. Preserve notebook parameters.
  `test_ridge_alpha_search.py` verifies real/permuted labels, primal/dual dimensions,
  rank-deficient/constant neurons, unsorted/single alphas, ties and train-only scaling.
- Test synthetic behavior plus a small real-data computation, not the full expensive
  permutation budget. User intends to run the full notebook on a faster home PC.

## Early-speed ridge weights and equal-weight control

- `05-early-speed-pseudopopulation/early_mean_speed_ridge_weights.ipynb` runs
  independently from the statistics notebook. It uses an explicit saved ridge
  run's population, splits, inner folds and penalties to recover the full
  model's coefficients and check the saved held-out scores.
- The control projects train-standardized neuron activity onto the unit-length
  all-ones vector and tunes a separate penalty on the same inner folds. Plot
  mean held-out R2 and paired differences with 16–84% ranges across splits.
- The sign comparison zeros one sign of the recovered coefficients at a time,
  keeping the full intercept and training scaler. Pool held-out squared
  errors within each pseudobout before computing R2 on the covered bouts,
  with equal bout weighting and the same speed variance for every model.
- The rank comparison uses the same scoring for two disjoint groups of the
  highest and lowest signed coefficients (default 200 units each), ranked
  per fit with ties in saved neuron order.
- The viewer shows all signed coefficients in standardized units or a selected
  rank range in detail. It shows equal-neuron mean PSTHs for the highlighted
  range and pins a single neuron's PSTHs on click. Use all pseudobouts in the
  selected condition, shared speed edges (default 0, 3, 6, infinity), the
  `coolwarm` palette and the selected decoder bin shaded. Keep the comparison
  and PSTHs in memory and retain the default comparison figure in the notebook.

## Early-speed ridge mixture simulation

- `05-early-speed-pseudopopulation/early_mean_speed_ridge_simulation.ipynb` compares
  an explicitly selected saved population with synthetic speed-response mixtures.
  Keep the saved neuron axis, pseudobout speeds, and the full extraction.
  Smooth recorded counts across time and speed percentile, orient each template
  by its baseline-corrected tuning in the sign reference window, reverse speed
  ranks for negative templates, and use the pooled template for neutral responders.
- Draw whole-window integer Poisson counts on a finer grid than the decoder.
  Share shuffled gain trajectories among units from the same saved session
  and calibrate independent whole-bout unit gains to remaining count variance.
  Check expected and sampled baseline-corrected PSTHs and recorded/simulated
  count summaries before decoding. The decoder uses its original binning and baseline. Reuse responder
  sign assignments across conditions and gain permutations across mixtures.
- Compare full ridge and top/bottom rank ablations. Greedily choose saved splits
  that cover all pseudobouts and retune synthetic fits using the original inner
  folds and alpha grid by default. Pool held-out squared errors by bout and
  report how many bottom-ranked units truly have a negative sign.

## Equal-size neuron-type ridge follow-up

- User agreed: 50 neurons per type (Motor/Sensory/Sensorimotor/None), 50 joint
  neuron-subset/bout-split repetitions, 200 whole-analysis permutations. Draw
  uniformly without replacement within a repetition; neurons may recur later.
  Use the same selection across conditions/modes/bins and every permutation.
  Keep original pseudobouts/session-median targets and share existing CV and
  label-permutation seeds across types. No extra nested subsampling loop.
- Correction is explicitly SEPARATE within each neuron type's condition/mode/bin
  family (80 current points), never across all 320. Each type vs its null only;
  direct tests between types are deferred. Missing labels are not None.
- `05-early-speed-pseudopopulation/early_mean_speed_neuron_type_ridge.ipynb`
  reuses existing ridge settings and population plus df_clus_encoding_phd.pkl.
  `00-utils/pseudopopulation_neuron_type_ridge.py` draws and records exact IDs,
  calls the fast statistics core with per-repeat neuron columns, and plots types
  together with 16-84% joint subset/split ranges and within-type significance lanes.
  Save final statistics, summary, selection CSV, parameters and PNG in dated
  population analyses/neuron_type_ridge_statistics/. No export/resume machinery.
- Full AC inventory: 1,401 neurons, classified 345 Motor/126 Sensory/376
  Sensorimotor/410 None plus 144 unclassified. Current min60/k60 population has
  175 Motor/70 Sensory/187 Sensorimotor/251 None plus 140 unclassified (823 total).
  Of all missing labels, 139 come from extra sessions beyond first 12 per
  collection; five are HERCULE hs0 session indices 1-5, one each. The current
  population retains all 139 extra-session neurons and one HERCULE exception.
- Matching/extraction use all saved AC sessions (80 entries), not a first-12 cap.
  Felicie's original loading notebook slices [:12]; the movement-bout loader does
  not. Neuron selection does not balance animal/session composition or establish
  independent biological replication. Synthetic tests and a tiny real-data run
  validate this addition; do not execute the full permutation budget for checks.

## Naive/experienced ridge follow-up

- User explicitly chose ALL neuron types together: Naive sessions 1-6 versus
  Experienced sessions 7-12 within each animal/headstage collection. Use saved
  zero-based session indices 0-5 and 6-11, not SESSION suffixes within neuron IDs.
  Current retained population has 345 naive neurons/17 entries, 339 experienced
  neurons/18 entries, and 139 later-session neurons/8 entries outside this scope.
- Keep ALL 339 experienced neurons; select 339 of 345 naive neurons ONCE with a
  saved seed (default42), excluding six. User rejected repeating 50-neuron draws
  for this analysis. Membership stays fixed across splits/bins/modes/conditions
  and every permutation. Original pseudobouts and original full-session median
  speed targets stay unchanged; no rematching, extraction or animal balancing.
- New `05-early-speed-pseudopopulation/early_mean_speed_experience_ridge.ipynb`
  uses 50 bout splits and 200 permutations with separate within-experience R2
  correction (80 current points). User explicitly canceled general-result
  comparisons: plot only Naive and Experienced, no general-population overlay.
  No direct between-experience tests. Report animal/session composition because
  the retained HERCULE neurons occur only in the naive group.
- Record held-out MAE per real split and mean MAE for every permutation, alongside
  R2, from the same predictions; MAE is descriptive, not tested. Optional core
  record_mae=True enables this; existing R2-only notebook defaults stay unchanged.
  `00-utils/pseudopopulation_experience_ridge.py` selects fixed groups, calls the
  existing fast core and plots both metrics. Save exact selections, inventory,
  both null tables, real scores, summary, parameters and plots under dated
  population analyses/experience_ridge_statistics/. No resume/export machinery.

## Experience speed-target check

- User asked to begin with the narrow metadata check before deciding whether to
  rebuild cohort-specific matching. Do not implement the broader control list,
  rematching or new decoder runs without further discussion.
- `05-early-speed-pseudopopulation/early_mean_speed_experience_speed_check.ipynb`
  selects completed experience run `20261211_023658_333172`, verifies source/axis
  fingerprints and uses its exact saved neuron selections. Compare the original
  global equal-session median (43 source entries, including 8 later sessions)
  with naive-only (17 entries) and experienced-only (18) medians. No neuron
  weighting, spike arrays, decoder fitting, automatic outlier filtering or label
  changes. There are 240 pseudobouts and 480 cohort/pseudobout rows, split by
  condition and original speed category. Absolute differences are label mismatch,
  not neuronal prediction MAE.
- Notebook plots cohort medians vs shared target, naive vs experienced paired
  medians, absolute-error ECDFs and individual source speeds for the four largest
  unique mismatches. ECDF symlog threshold0.01 changes display only. Save small
  tables/pickle/provenance/PNGs in completed run `speed_target_check/`; refresh
  only these diagnostics, never the decoder statistics or original metadata.
- Initial numerical check: slow-category median absolute cohort/target errors
  are about .005-.013 position units/s. Tracking-fast experienced median error
  is .257 vs naive .023. Playback-fast includes large outliers: pseudobout0 has
  shared target5.421919 and experienced median23.270624; pseudobout41 has shared
  target23.115677 and naive median9.616616. Inspect full keys/individual source
  speeds before interpreting consequences for decoding or choosing a rebuild.

## Focused UMAP comparison

- `movement_bouts/02-session-wise-analyses/premotor_umap.ipynb` compares one session's all-neuron raw and
  baseline-subtracted rates in four independent 3D UMAP panels: tracking/playback
  columns, activity-mode rows. Two independent figures reuse identical embeddings:
  initial-position colors (fixed global scale) and initial-direction colors
  (left blue, right red, unknown gray). Both use larger circles; missing position
  is gray in the position view. No z-scoring, smoothing, behavioral supervision or PCA step.
- Reuse `prepare_pca_input` with analysis [-0.5, 0), 5 bins, baseline [-1, -0.7).
  Verify extraction source hashes and preserve identical bout/window IDs across
  modes. Defaults: session 0, 30 neighbors, min_dist 0.1, Euclidean, seed 42;
  try 15/60 neighbors and other seeds by changing settings and rerunning.
- `umap_analysis.py` separates fitting from plotting. Small conditions are
  explicitly skipped when n_observations <= n_neighbors, never silently retuned.
  Embeddings have unrelated axes. Results remain descriptive; windows within
  a bout are dependent. UMAP uses random initialization, one thread, and explicit
  compatibility_layout=True to retain the installed 0.6 legacy layout behavior.
- Rotatable Plotly position/direction figures use larger outlined circles; static Matplotlib 3D PNGs
  provide a preview. Interactive HTML, pickles and PNGs save under
  `premotor_activity/runs/umap_raw_vs_baseline/` with a `umap3d_` prefix and
  session, neighbors, seed and settings digest. Bundles retain model/results,
  exact neuron order, counts, extraction provenance and settings. Tests in
  `test_umap_analysis.py` check fit inputs, indices, small subsets and plotting.


- The notebook's overall section fits all 80 saved sessions by default
  (`OVERALL_SESSION_INDICES=None`), separately for raw/baseline-subtracted modes.
  Session pickles checkpoint under `runs/umap_overall_k.../sessions/`; matching
  deterministic settings reuse these embeddings. With random_state=None, create
  a unique timestamped run directory and preserve that realization's models.
- Session-score plots and paired-difference session axes label animal blocks
  above headstage blocks using summary metadata. Dotted lines separate animals,
  lighter dashed lines separate headstages within an animal; alternating subtle
  shading identifies animal blocks. The PCA and UMAP notebooks refresh evaluation
  before plotting so existing kernels pick up these changes. Movement-bout
  session heatmaps also show animal/headstage row separators.
  Verified saved index blocks: FETA 0-11, HERCULE 12-23, MMELOIK 24-53,
  NAPOLEON 54-79. Infer boundaries from data, never hard-code these examples.
- Overall metrics reuse evaluation.py with UMAP1-3: pooled initial/final-position
  linear regression (adjusted R2 default) and initial-direction logistic regression
  (balanced accuracy, scaler/L2/balanced weights). Final-position displacement
  cutoff defaults None; starting position and direction never use this filter.
  Save models, indexed predictions, summaries, paired tables and PNGs in evaluation/.
  Raw/corrected metrics remain separate, descriptive/in-sample, with no significance
  tests. Embedding skips are retained in embedding_fit_summary. UMAP evaluation
  metadata uses representation_settings and separate_condition_umaps basis;
  plot_regression_summary(..., representation="UMAP") labels plots correctly.

These notes record discoveries and user decisions from exploratory work in November 2026.
Inspect the actual files and notebook settings when continuing an analysis. Examples below
describe inspected data and should not be assumed to apply to every animal or session.

## Working with the user

- Prefer direct access such as `features[session][column]` over extra intermediate feature tables.
- Focus on baseline-corrected activity in analyses and figures. When showing
  raw activity, pair it with the baseline-corrected result. Use baseline
  correction as the initial view in single-mode selectors.
- Use red for tracking and black for playback, including mean lines and shaded bands.
- When color identifies experience group, use teal (`#159F95`) for Naive and
  orange (`#FF7F2A`) for Experienced. Reuse `EXPERIENCE_COLORS` from
  `00-utils/pseudopopulation_experience_ridge.py` for lines, markers and shading.
- In common neuron-group comparison graphs, color identifies type instead:
  Sensorimotor light green, Motor blue, Sensory yellow, None gray. Conditions use
  separate panels. Pairwise heatmap labels use these type colors; cell colors
  continue to encode signed score differences.
- Static Matplotlib plots work well. `%matplotlib widget` was slow and had widget-rendering
  problems in VS Code. The working event browser uses ipywidgets controls to redraw static
  figures when sliders are released (`continuous_update=False`).

## Layout and environment

- This directory is the Git root, nested inside the larger `etheremin/` workspace.
- Data files live in `../data/` relative to this repo, or `../../data/` from `notebooks/`.
- Use the shared `.venv/`, `pyproject.toml`, and `uv.lock` at this repo root for analyses.
  Dependencies are managed with uv. The Windows interpreter is `.venv/Scripts/python.exe`.
- `felicie/load_data.ipynb` and `felicie/utils_load_data.py` are Felicie's original material.
- `notebooks/explore_data.ipynb` contains the user's exploration and event-response analyses.
- `movement_bouts/01-quantifying-movement-bouts/analyse_movement_bouts.ipynb` contains the movement-bout analysis.
- `movement_bouts/03-pooled-bouts-analyses/perimotor_psth.ipynb` browses single-neuron onset-aligned PSTHs
  and tracking/playback rasters, using `psth.py`. It reads original recordings
  with saved movement onsets; extracts [-1.2, +1) s and displays [-0.5, +0.5) s.
  Subtract each bout/neuron's raw mean rate in [-1, -0.7) s, then smooth each
  corrected trace with an adjustable Gaussian sigma (0 disables; read the
  notebook's current `SMOOTHING_SIGMA_S`), using
  native 5 ms bins. Symmetric smoothing can spread changes across onset.
  Static plots show corrected mean firing rate +/- SEM across complete bouts, red for
  tracking and black for playback. Session/neuron and initial-direction controls
  redraw on change (sliders on release). One source collection is cached; only
  selected-neuron windows are copied. Bounds failures are excluded and counted.
  Conditions are assigned at onset; transition-crossing windows are not filtered.
  This notebook writes no derived data and does not use the pre-onset extraction.
  Its population section computes each neuron's condition PSTH across bouts,
  then averages neurons equally across all saved sessions by default. Population
  shading is SEM across recorded unit PSTHs, not bouts or independent animals.
  `POPULATION_SESSION_INDICES` and `POPULATION_DIRECTION` control its scope,
  independently of browser controls. Per-neuron traces and session counts remain
  in memory; source collections are loaded in turn. Units are session-specific.
  The neuron-type section reuses these traces and matches exact neuron IDs to
  `../data/df_clus_encoding_phd.pkl`: columns `neuron_idx`, `cluster_encoding`,
  `angle_rad`, `radius`. Mapping: Motor=0, Sensory=1, Sensorimotor=2, None=3.
  Four panels show equally weighted unit means +/- SEM with shared axes.
  Missing classifications are excluded and reported, never assigned to None.
  The inspected all-session population matches 1,257/1,401 units (345 Motor,
  126 Sensory, 376 Sensorimotor, 410 None; 144 unclassified). Classification IDs
  are unique; rerun coverage checks for changed session/data selections.
- Notebook working directories can vary. Check the kernel's directory when resolving paths.

## Neuron-type PCA notebook

- `movement_bouts/02-session-wise-analyses/neuron_type_pca.ipynb` reuses the wider premotor extraction and
  the existing PCA/viewer/evaluation helpers. Its settings cell selects Motor,
  Sensory, Sensorimotor or None, `MIN_NEURONS` (default 5), and `ACTIVITY_MODE`
  (`raw` or `baseline_subtracted`; inspect the current settings). Analysis [-0.5, 0)
  uses five 100 ms windows; baseline is [-1, -0.7). No PSTH smoothing is applied.
- Match classification `neuron_idx` exactly to saved neuron IDs, retain recording
  neuron order, and filter neuron columns before fitting. Missing classifications
  never enter the None category. Preserve original session and bout indices.
- Sessions are filtered by selected-type count, not total unit count. The notebook
  exposes full `session_selection`, `selected_neuron_ids`, and condition-level
  `pca_fit_summary`; the default Sensorimotor cutoff retains 41 sessions/82 PCAs.
- Three independent interactive viewers color by initial position, final position,
  and initial direction (left blue/right red). Each uses separate condition PCAs.
  Position regressions and direction logistic regression pool all analysis windows
  per session/condition and show summary plus matched-condition score plots.
  These reuse descriptive in-sample methods, not significance tests or holdout.
  Starting position and direction have no displacement filter. Final-position
  regression defaults to no displacement filter; set
  `DESTINATION_MIN_DISPLACEMENT=5` for the earlier abs(end-start)>5 comparison.
- Results are saved under `data/derived/premotor_activity/runs/` with a
  `neuron_type_{type}_min{cutoff}_analysis_...` prefix, distinct from all-neuron
  runs. PCA bundles save exact selected IDs, eligibility, classification SHA-256,
  extraction provenance and preprocessing settings. Recoloring uses saved results.
  Change the settings and rerun below them to refit; tests in
  `movement_bouts/00-utils/test_neuron_type_pca.py` check matching, cutoffs, neuron selection
  before PCA, and both activity modes using the notebook's actual code cells.

## Neuron-group comparison notebook

- `movement_bouts/02-session-wise-analyses/neuron_group_comparison.ipynb` is the standalone matched
  comparison of Motor, Sensory, Sensorimotor, None and All neurons, moved out of
  the single-type PCA notebook. It has its own input loading and preprocessing
  settings; it does not require an existing single-type PCA cache or kernel state.
  It prepares each session once, refits each eligible population, and uses the
  same PC predictors, target filters and classifier settings for every group.
  Full-session references include unclassified neurons. Single-type results
  remain separate, with a link to this comparison notebook.
- `comparison_eligibility`, `comparison_pca_groups`, `comparison_evaluations` and
  `comparison_scores` retain membership, models, indexed predictions and skipped
  cases. Successful type/reference fits must have identical prediction indices.
  At cutoff 5 there are 30 Motor, 4 Sensory, 41 Sensorimotor and 40 None sessions;
  no session qualifies for all four types. Compare each pair's shared sessions
  within condition, not global group means or an intersection of all groups.
- `evaluation.pair_neuron_group_scores`, `plot_neuron_group_comparison` and
  `plot_neuron_group_pairwise` provide type-vs-full scores/differences and pairwise
  mean-difference heatmaps with explicit pair counts. Only successful finite
  scores enter a pair. Observation/bout counts must agree. The comparison remains
  descriptive and does not control neuron count or introduce significance tests.
- Comparison models and evaluation bundles are saved separately in
  `runs/neuron_group_comparison_min{cutoff}_analysis_.../`; evaluation filenames
  identify selected PCs, destination filter and logistic C. Unit tests in
  `test_neuron_group_comparison.py` check matching, exclusions, sample agreement,
  pairwise difference signs and missing/empty subsets.
- `evaluation.NEURON_TYPE_COLORS` sets the requested type palette. Both common
  plot helpers accept `group_colors`; the comparison notebook exposes GROUP_COLORS
  and saves it in evaluation settings. Recolor/replot saved scores without fitting.

## Data files and alignment

Example triad in the workspace data directory

```text
FETA_hs_0_AC_playback_0.005_data_ss
FETA_hs_0_AC_playback_0.005_feature_ss
FETA_hs_0_AC_playback_0.005_neuron_idx_ss
```

- All three are binary Python pickle files without filename extensions, loaded with
  `pickle.load()` from a file opened in `rb` mode.
- The animal is named in the prefix, for example FETA, HERCULE, MMELOIK, or NAPOLEON.
  Headstage is 0 or 1. Available headstages depend on the animal.
- Filenames include the anatomical region after the headstage, using
  `{animal}_hs_{headstage}_{region}_playback_0.005_{suffix}`.
  The user confirmed that FETA headstage 1 and HERCULE headstage 1 are PMC.
  The remaining six animal/headstage collections use AC, matching Felicie's A1 list.
  All 24 local files were renamed in November 2026. Use the region-qualified names
  for all three files in a collection. The exploration notebook checks the selected
  region, file availability, session counts, and per-session alignment when loading.
- The user clarified that `playback` in these filenames does not identify the condition
  of every bin. Use the `Condition` feature to split tracking and playback.
- `0.005` specifies 5 ms bins (`dt = 0.005` seconds, 200 bins per second).
- Each triad contains a list of recording sessions for an animal/headstage combination.
  The directly inspected FETA headstage 0 triad has 12 entries in each list.
  The filenames identify a collection of sessions. The source of the 12-session selection
  and ordering across other collections has not been independently established.

| Loaded variable | Outer object | Entry at session index `s` |
| --- | --- | --- |
| `neural_data` | Python list | NumPy array, shape `(n_units, n_time_bins)`, inspected dtype `float64` |
| `features` | Python list | pandas DataFrame, shape `(n_time_bins, n_features)` |
| `neuron_ids` | Python list | Python list of `n_units` string identifiers |

- `neural_data[s][u, t]` aligns with `neuron_ids[s][u]` and `features[s].iloc[t]`.
- Unit counts and recording lengths vary across sessions. Check shapes instead of assuming
  a rectangular array across sessions.
- Inspected neural values are nonnegative integer-valued spike counts stored as floats.
  Divide by `dt` to convert counts per bin into spikes/s. The user identifies the units
  as WaveClus spike-sorted units.
- Feature rows have a RangeIndex of bin positions. Time from session start is `bin_index * dt`.
  Duration is `n_time_bins * dt`, and the final bin starts at `(n_time_bins - 1) * dt`.
- FETA headstage 0, session index 0 has 14 units and 482,730 bins, giving 2,413.65 seconds.
  Its feature table has shape `(482730, 17)` and there are 14 neuron IDs.
- Example identifier `FETA_20251204_SESSION_00_headstage_0_neuron0` encodes recording,
  headstage, and unit. These are session-specific IDs. Cross-session biological neuron
  identity and correspondence with original WaveClus cluster numbers need separate verification.
- File sizes range into hundreds of MB or GB. Inspect one animal/headstage collection at a time.

## Features and position reconstruction

The inspected tables contain these 17 columns

```text
Played_frequency, Condition, Block, Frequency_changes, Mock_frequency, Mock_change,
Change_direction, Mock_direction, Speed_x, Speed_x_signed, Sound_speed, Position,
Freq_position, Speed_bin, Acc_x_signed, Acc_x, Acc_sound
```

- `Played_frequency` gives the played sound frequency in Hz.
- `Condition` uses 0 for tracking and 1 for playback. Felicie's notebook labels -1 as
  warmup or silence. Analyses currently exclude other conditions from the two-condition comparison.
- `Frequency_changes` is a boolean event flag for changes in played frequency.
- `Mock_frequency` corresponds to the sound that would follow the animal's position during
  playback. `Mock_change` flags changes in that signal. Felicie's notebook describes
  `Mock_frequency` as 0 during tracking. Inspect values when needed.
- `Change_direction` and `Mock_direction` are derived from differences in the corresponding
  frequency signals, with values -1, 0, or 1 in the loading code.
- `Position` is reconstructed from frequency in Felicie's loading code. The code chooses
  played frequency for conditions 0 and -1, and mock frequency for playback. It interpolates
  sorted `unique_tones` onto equally spaced positions from 0 to 28 (commented as cm), then
  applies Gaussian smoothing with sigma 10 bins.
- `Freq_position` reconstructs position from played frequency in all conditions, with the
  same interpolation and smoothing. During playback, comparing it with `Position` compares
  the played-sound trajectory with the trajectory inferred from the mock signal.
- No separate `Mock_position` column was found in the inspected data. In playback,
  `Position` already uses mock frequency in the available loading implementation.
- Speed, acceleration, position, and direction fields are derived quantities. Their provenance
  comes from the available loading code. Verify physical units and scaling before quantitative
  interpretation, especially hard-coded speed factors in that code.
- These position fields already include preprocessing smoothing.


## Derived movement-bout data

- Save derived tables in the workspace's `data/derived/movement_bouts/` directory,
  which is `../data/derived/movement_bouts/` from the repository root and
  `../../../data/derived/movement_bouts/` from the numbered notebook folders.
  Notebook setup resolves the workspace data directory without depending on this relative path.
- `movement_bouts/01-quantifying-movement-bouts/analyse_movement_bouts.ipynb` loads all AC feature collections,
  calls `detect_movement_bouts()` from the shared `movement_bouts/00-utils/utils.py`, and exports the tables
  in its save cell immediately after detection. Rerun detection and saving together
  when changing extraction parameters.
- `movement_bouts/02-session-wise-analyses/analyse_neuronal_activity.ipynb` reloads these derived tables for
  subsequent neural analysis. Notebook setup locates the repository and shared helpers
  from the workspace, repository, or nested notebook directory; use the repo `.venv` kernel.
- The user prefers pickle for lab-wide readability. Save DataFrames with
  `DataFrame.to_pickle()` and reload with `pd.read_pickle()`. Parameters use JSON.

| File | Contents |
| --- | --- |
| `movement_bouts.pkl` | One row per movement onset, including unfinished bouts |
| `immobility_bouts.pkl` | All detected immobility segments, including short segments, with a `qualifies` flag |
| `session_info.pkl` | Mapping from global session-entry index to animal, headstage, source session, feature file, and recording durations |
| `parameters.json` | `DT`, `SPEED_X_FACTOR`, `VELOCITY_THRESHOLD`, `MIN_IMMOBILITY_S`, Git commit, uncommitted-change flag, and UTC export time |

### Session identity and saved fields

- Both bout tables have an `idx` column linking to `session_info.loc[idx]` and the
  original flattened `features[idx]` list. Preserve the saved `session_info` index.
  Its `session` column is the zero-based session index within that animal/headstage
  collection, used to select the corresponding entry from its original pickle files.
- `session_info["feature_file"]` identifies the source collection. Replacing the
  `_feature_ss` suffix with `_data_ss` or `_neuron_idx_ss` identifies its aligned
  neural-data or neuron-ID file. Use the saved `session` to select the entry within it.
- Movement fields are `animal`, `headstage`, `session`, `condition`, `onset_bin`,
  `onset_time_s`, `end_bin`, `end_time_s`, `initial_position`, `initial_direction`,
  `final_position`, `total_movement`, `mean_speed`, and `idx`.
- The selected initial decoding targets are starting position, early mean speed
  and early peak speed. Keep all other bout fields; no new filtering is applied.
  `EARLY_SPEED_WINDOW_S` in `analyse_movement_bouts.ipynb` is selectable, default
  1.0 s for both mean and peak. Use [onset, min(onset + cap, next qualifying
  immobility start)), with the existing MIN_IMMOBILITY_S definition of immobility.
  Added fields: `early_mean_speed`, `peak_speed`, `peak_speed_latency_s` (earliest
  maximum on ties), `early_speed_duration_s`, `early_speed_complete`.
  Units are position units/s and seconds. Known earlier bout ends are complete
  windows; recording-truncated windows retain their duration but missing early
  speeds/latency. Unfinished bouts can have valid early speeds if the cap is observed.
- `save_movement_bout_tables` preserves file bytes for unchanged tables and archives
  replaced bout pickles/parameters in `source_versions/{old_sha256}.pkl` and
  `{old_sha256}.parameters.json`. `validate_bout_sources` accepts an old bout hash
  only if its archived bytes match and all original columns, values, dtypes and
  row/index order still match the current table. Session metadata needs its exact
  hash. This permits metadata-only additions without refitting existing models;
  changed original observations still fail validation. PCA/UMAP input notebooks
  and the shared-tracking PC time-course notebook use this guard.
- Immobility fields are `start_bin`, `stop_bin`, `duration_s`, `qualifies`, `idx`,
  `animal`, `headstage`, and `session`.

## Derived premotor neuronal data

- `movement_bouts/00-utils/utils.py` provides `extract_premotor_bouts()` for one session
  and `extract_all_premotor_bouts()` to load collections once and process their
  sessions individually. Pass `session_info.loc[[idx]]` to the latter for one session.
- `movement_bouts/02-session-wise-analyses/analyse_neuronal_activity.ipynb` saves wider raw counts in
  `../data/derived/premotor_activity/extracted_-1.2_0/` relative to the repository
  root. The extraction interval is configurable; always read its saved metadata.
- `neuronal_bouts.pkl` has one `spike_counts` column. Its index is the original
  `movement_bouts` row index, never reset. Each cell holds an independent array
  shaped `(neurons, original time bins)` of spike counts. The new extraction is
  `[-1.2, 0)` seconds, giving 240 bins at 5 ms resolution, excluding movement onset.
  Superseded 100-bin extraction files at the premotor_activity root were removed
  after verifying every array matched the final 100 bins of the wider extraction,
  with identical bout indices, neuron IDs, exclusions, and source fingerprints.
  Load extraction tables and metadata from `extracted_-1.2_0/`.
- `movement_bouts` remains the reference for all behavioral metadata. Join neural
  rows by index; select a session before stacking arrays, since neuron counts vary.
- `neuron_ids_by_session.pkl` has a `neuron_ids` column indexed by session `idx`.
  `excluded_bouts.pkl` records skipped bout indices and exclusion reasons. Incomplete
  windows are skipped without failing the session; immobility is not checked again.
- `parameters.json` beside the extracted counts records DT, window_s, n_time_bins,
  source-table SHA-256 fingerprints,
  source bout-detection parameters, session indices, and export time. Regenerate
  neural outputs if original bout values or indices change. Pure column additions
  can reuse counts after `validate_bout_sources` verifies the archived original.
- Averaging is separate from extraction: `N_BINS` divides ANALYSIS_WINDOW_S,
  initially [-0.5, 0), rather than the whole saved array. Five windows give 100 ms,
  two give 250 ms, one gives 500 ms. Sum counts in each window
  and divide by its duration for spikes/s; retain the original-resolution counts.
- `prepare_pca_input()` in `movement_bouts/00-utils/utils.py` selects one session, averages
  its analysis-window counts, and returns two aligned in-memory DataFrames: `pca_input` (observations
  by neurons, in spikes/s) and `pca_labels` (original bout metadata plus `bin_number`
  and `bin_end_s`). Both use `(bout_id, bin_start_s)` as their index. Rows follow
  each bout's windows in chronological order. No extra intermediate files are saved.
- Pass the saved extraction_window_s and DT explicitly to prepare_pca_input, plus
  analysis_window_s, n_bins, activity_mode and (when used) baseline_window_s.
  Raw is the notebook default. In baseline_subtracted mode subtract each bout and
  neuron's baseline mean rate (initially [-1, -0.5)) from all its analysis windows.
  Units stay spikes/s; negatives are meaningful. The two-table return and original
  observation IDs are unchanged. Windows must align to DT, fit the saved array,
  and baseline must end at/before analysis start. Do not recheck immobility.
- `fit_pca_by_condition()` fits separate PCAs for tracking (0) and playback (1).
  Each centers its own firing rates, without variance standardization or whitening,
  and retains all components. Each condition entry holds `model` and `results`
  (coordinates joined to bout/window labels). Conditions with fewer than two
  observations are omitted. `plot_pca_session()` only draws these saved results.
- Notebook section 7 computes all sessions and saves models and labeled results
  together under the selected run_dir/pca/pca_{N_BINS}bins.pkl. Constants define
  run_dir = premotor_dir/runs/analysis_{start}_{end}_{N_BINS}bins_{activity_mode},
  adding baseline bounds for baseline_subtracted. All viewers, projections and
  evaluations follow central pca_path/evaluation_dir variables. Prior root-level
  results are retained. Load with `pd.read_pickle()`. This dictionary contains
  `sessions[idx][condition]`, `settings`, `session_info`, `skipped_sessions`, and
  global `position_limits`. The current 5-bin file has 160 models for 80 sessions.
- PCA settings record activity_mode, analysis_window_s, baseline_window_s (None
  for raw), extraction_directory and embedded extraction_parameters. Projection
  inputs must be prepared from the reference PCA's saved settings, not the current
  notebook preprocessing constants. Section 3 includes a raw/corrected example
  heatmap and baseline rates; corrected heatmaps use a diverging scale centered
  at zero. Extraction and analysis interval changes must not be conflated.
- To browse saved PCAs, run sections 1, 8, and 9. Section 8 displays a position
  viewer; section 9 displays a direction viewer. Each has its own session slider
  and one Plotly FigureWidget, created by `make_interactive_pca_browser()` with
  `color_by="position"` or `color_by="direction"`. Each viewer has two 3D panels
  (tracking/playback) with cameras linked only within that viewer. Session and
  camera controls are independent between viewers. All points are circles;
  direction colors are blue left, red right, gray unknown. Position limits are
  fixed across sessions. Sliders update existing traces without preparation or
  fitting. Dependencies plotly/anywidget are managed by uv. Section 6 remains
  a static Matplotlib preview.

- User explicitly selected blue for left and red for right in both PCA direction
  panels; this overrides the earlier reservation of red for tracking in these panels.

- Section 9 is the direction-colored viewer with starting-position
  filtering: all, left (<14), or right (>=14). The midpoint defaults to 14 on the
  reconstructed 0?28 scale and is adjustable. `filter_position=True` enables the
  selector. Filtering hides saved observations without refitting; full-session axis
  ranges and linked cameras are preserved, including for empty selections.

- Section 10 adds `make_bout_pca_browser()`: an independent session slider and
  bout slider (updates on release). One bout is highlighted in its own condition panel, with labeled
  time bins, a light-to-dark time scale and chronological connecting line. Other
  bouts retain faint starting-position colors (fixed Viridis scale); full-session axis ranges and linked cameras are preserved.
  Shared camera synchronization lives in `_link_pca_cameras()`. No refitting occurs.

- Section 11 projects playback onto each session's saved tracking PCA using
  `project_onto_tracking_pca()`. Both conditions use tracking mean/loadings via
  `transform()`; no refitting or playback recentering. Results are saved separately
  in the selected run's `pca/pca_tracking_projection_{N_BINS}bins.pkl` with `projection_basis="tracking"`.
  The new position-colored viewer has matching axis limits and linked cameras;
  percentages refer to tracking variance. Existing separate-PCAs caches are unchanged.

- Plotly FigureWidget 7.1 can draw successfully but emit repeated ValueErrors in
  `_remove_overlapping_props` when browser trace-default acknowledgements contain
  typed NumPy arrays. Pass ordinary lists for coordinates, marker colors, text and
  customdata at the interactive plotting boundary. Section 10 exposed this issue;
  regression checks must replay `_js2py_traceDeltas`, not just camera callbacks.

- A populated FigureWidget nested in a VBox can still serialize zero traces:
  VBox does not invoke the child's `_repr_mimebundle_()` display hook. Call that
  hook once after populating the initial session and before returning the container.
  It synchronizes Plotly's _widget_data/_widget_layout with the actual data/layout.
  This applies to the PCA, bout-trajectory, and endpoint-browser factories. Tests
  in test_pca_browser.py rebuild figures from get_state(), exercise slider updates,
  and replay frontend trace/camera events. Constructing the widget without checking
  its serialized state does not verify that an embedded figure will display.

- Section 12 adds a destination-colored viewer using `color_by="destination"`.
  Colors use saved `final_position` (observed movement endpoint), constant across
  each bout's windows. Unfinished bouts with missing endpoints are shown in gray.
  The fixed positional scale matches the starting-position view; no refitting.

- Section 13 (`make_start_end_position_browser`) compares start and final position
  per session, one point per completed bout, split tracking/playback. It displays
  identity lines, Pearson r, median absolute net displacement and empirical CDFs
  of |end-start|. Missing endpoints are excluded and counted. Use position units
  without assuming cm; net displacement can be small after a return movement.

- Section 14 displays destination-colored PCA with `filter_displacement=True`: an
  adjustable minimum |final-initial| cutoff, initially 2 position units. Retain >=
  cutoff, exclude missing endpoints, and filter all windows of each bout together.
  This hides points without refitting; full-session axis ranges stay fixed.

## Shared representation/evaluation interface

- `movement_bouts/ANALYSIS_DATA_FORMAT.md` documents the common observation format
  for neuronal responses, PCA, future UMAP analyses and metrics. Read it before
  adding representations or evaluation functions.
- Evaluation helpers belong in `movement_bouts/00-utils/evaluation.py`, separate from
  extraction, model fitting and plotting in `utils.py`. The new module currently
  provides `validate_data_labels()`, `fit_label_regression()`, and
  `plot_label_regression()`. Silhouette and randomization remain to be added.
- Use aligned numeric `data` and metadata `labels` DataFrames with identical unique
  `(bout_id, bin_start_s)` indices and row order. Select needed coordinate and
  target columns directly from saved results; no splitting/conversion helper is
  required. Preserve observation IDs when filtering. Missing targets are handled
  per metric, not removed globally.

- Prefer direct column selection over extra adapter layers. The user asked to remove
  the unnecessary coordinate/label splitting helper: the notebook already separates
  PCA inputs and labels. Add abstractions for concrete repeated work, not speculative
  future reuse.

- Section 15 demonstrates descriptive ordinary linear regression for any numeric
  continuous label using explicitly selected features/coordinates. Default: session
  0, selected PCs, initial_position, last window; tracking/playback fitted separately.
  `fit_label_regression()` returns model, target, in-sample R2/MAE, n_excluded,
  and indexed observed/fitted/residual values. Exclude only missing/nonfinite target
  rows; reject insufficient/constant/nonnumeric targets. No held-out evaluation,
  scaling, PCA refitting or randomization. Plotting is separate. Unit checks live
  in `movement_bouts/00-utils/test_evaluation.py` and run with unittest discovery.

- Section 16 repeats section 15 regression with `final_position`, reusing the
  session, PC selection and window settings. Starting-position results remain
  separate. No displacement filter is applied; missing endpoints are excluded
  by the generic helper. Both analyses are descriptive/in-sample.

- Section 17 repeats destination regression for `abs(final_position -
  initial_position) > 5`, including both directions and preserving PC/window
  settings. Missing endpoints are excluded. The earlier signed >8 filter was
  corrected to match the goal of excluding bouts ending close to their start.

- Section 18 runs `evaluation.run_label_regressions()` once per session and
  condition, pooling all premotor windows. The user explicitly rejected the
  additional per-window batch analysis; do not reintroduce it without discussion.
  Default: final_position from PC1-PC3, abs(end-start)>5. Summary and fit keys are
  (idx, condition); prediction tables retain all (bout_id, bin_start_s) rows.
  Report n_observations and n_bouts separately. Residual degrees of freedom and
  adjusted R2 use design-row count and do not correct within-bout dependence.
  Invalid subsets have status/reason; saturated fits have undefined adjusted R2.
- Batch bundles are saved under the selected run's `evaluation/` directory with
  `_pooled.pkl` suffix and `settings["window_mode"]="pooled"`. Models, predictions
  and settings are saved together. `plot_regression_summary()` displays one dot
  per PCA against session idx, with separate tracking/playback panels and mean
  lines. It rejects the superseded per-window summary format. No fitting occurs
  in plotting. Sections 15-17 remain the earlier single-window examples.

- Section 19 (`plot_paired_regressions`) matches tracking/playback scores by
  session idx and plots paired values plus tracking-minus-playback differences.
  It returns the figure, axes and paired table, including complete finite pairs
  with status ok only. Default `PAIR_SCORE="r2_adjusted"`; use "r2" for ordinary R2.
  It reads saved scores without fitting or adding significance tests.

- Section 20 repeats the pooled batch and paired plots for initial_position,
  reusing section 18 source PCs and feature columns, with NO displacement filter.
  All bouts with finite initial_position are included, regardless of destination
  or movement size. Saves a separate all_bouts initial-position bundle; destination
  fits retain their existing filter. The user explicitly removed this filter from
  the starting-position analysis.

- Section 21 compares existing starting-position regression scores with side
  preference and position spread, without refitting. Helpers in evaluation.py:
  `summarize_starting_position_bias`, `plot_position_bias_scores`, and
  `plot_paired_bias_differences`. Use the actual fitted observations and count
  each bout once. Midpoint 14: left <14, right >=14; signed bias is
  (n_right-n_left)/n_bouts, absolute bias ranges from 0 balanced to 1 one-sided.
  Store sample standard deviation and conventional skewness as distinct measures.
  The four-panel plot compares adjusted R2 (or ordinary R2) with absolute bias and
  spread by condition; the paired plot compares tracking-minus-playback differences
  in score and absolute bias, matched by idx. These are descriptive checks, not
  significance tests or corrections for behavioral sampling. The summary is saved
  beside its starting-position regression bundle with `_position_bias.pkl` suffix.

- Section 22 fits one descriptive left/right logistic regression per session and
  condition, using PC1-PC3 by default, all windows pooled, no displacement filter.
  `fit_direction_logistic` and `run_direction_logistics` live in evaluation.py.
  Target initial_direction -1/+1 is movement direction, not starting side; exclude
  0/missing/unknown labels and skip subsets without both directions. Use a saved
  StandardScaler + L2 logistic Pipeline (C=1, intercept, balanced class weights).
  Standardize selected coordinates only within the classifier; do not refit PCA.
  Save models, indexed direction/probability predictions, summaries and settings
  under evaluation/logistic_initial_direction_..._pooled.pkl. Summary counts
  distinguish observations and bouts, including both directions separately.
  Existing plot_regression_summary/plot_paired_regressions support
  score="balanced_accuracy", with 0.5 absolute-score and zero difference references.
  These remain in-sample descriptive scores; no holdout, randomization or
  significance tests were requested. Sections 18-21 keep their prior behavior.


## PCA regressions for early mean and peak speed

- `analyse_neuronal_activity.ipynb` sections 23-25 reuse the saved all-neuron PCA
  selected by section 1. No dependency on the older destination/direction fits.
  Settings expose SPEED_REGRESSION_COLUMNS (PC1-PC3) and SPEED_REGRESSION_SCORE
  (adjusted R2 default). Both targets pool all windows per session/condition,
  apply no displacement filter, and retain descriptive/in-sample evaluation.
- `evaluation.run_label_regressions(..., bout_labels=movement_bouts)` reads the
  current target by original bout ID, verifies idx/condition membership, and
  overrides stale cached target values without modifying the PCA/cache inputs.
  Missing target rows are excluded per metric; unknown IDs/membership mismatch
  fail. Default calls still use the labels in saved representation results.
- Read the cap/definition from saved bout parameters. Validate old PCA source
  hashes through validate_bout_sources, then record current bout/parameter hashes
  and the exact PCA file hash in each evaluation bundle's target_definition.
  Save two bundles, four PNGs and paired-score pickles in evaluation/, with
  filenames identifying target, PCs, cap, bins and a source/settings digest.
  No PCA files or previous target evaluations are overwritten. Starting position
  is not controlled in these new fits. Tests in test_speed_regression.py check
  current-label matching, stale values, exclusions, membership and no mutation.

## Neuron-type composition by animal/headstage

- `movement_bouts/02-session-wise-analyses/neuron_type_composition.ipynb` is a standalone count audit for
  the saved PCA/UMAP session scope. Load only session_info, saved neuron-axis IDs,
  extraction parameters and df_clus_encoding_phd.pkl; verify session-table hash.
  No spike arrays, embeddings or evaluations are fitted or changed.
- Exact-ID classification mapping: Motor=0, Sensory=1, Sensorimotor=2, None=3;
  unmatched IDs are Unclassified (white hatched bars), never None (gray).
  Keep standard neuron-type palette, all recorded neurons, original idx values,
  neuron-axis order, and explicit classification coverage. SESSION_INDICES can
  subset sessions, with all saved sessions as default.
- Counts describe recorded session-unit entries, not neurons tracked across days.
  Do not double count conditions, activity modes or premotor windows. Display
  per-session counts/percentages, animal/headstage totals and pooled percentages,
  equally weighted mean session percentages, and animal totals. Denominators
  include unclassified units. Pooled fractions and mean session fractions differ.
- Separate coverage table lists entirely unclassified sessions; inspected idxs
  36,37,50,51,52,53,66,79 have no matched IDs. Recompute for new classifications.
  Current totals: 1,401 session-unit entries, 1,257 matched, 144 unclassified.
- Save tables/inventory/provenance in data/derived/neuron_type_composition/{digest}/
  as pickle, JSON settings and two PNGs. Models and performance files are untouched.
  Composition may contextualize performance, but does not establish causation.


## UMAP starting-position scores versus cell composition

- `movement_bouts/02-session-wise-analyses/umap_cell_composition.ipynb` independently loads explicit
  composition.pkl and UMAP-overall run paths; never choose the latest silently.
  Reuse saved UMAP initial-position pooled evaluations, validate target, coordinates,
  all-neuron scope, session/source identity and exact fitted neuron membership.
  No original embedding or starting-position regression is refitted.
- Main fractions are among classified neurons, not all recorded neurons.
  Exclude zero-classified sessions, report coverage separately, and show a
  sensitivity analysis using only fully classified sessions. The inspected run
  has 80 scored sessions, 72 with some classification, 67 fully classified.
- Four independent strata: raw/corrected x tracking/playback. Each association
  uses one row per session. Scatter markers identify animal/headstage, type colors
  retain the existing palette. Diagnostics show total units and coverage.
- `evaluation.fit_session_composition_associations` fits one type fraction at a
  time against score, controls: total units, coverage, log1p(bout count), position
  spread, absolute starting-side bias and animal/headstage categorical indicators.
  Behavioral controls use actual scored bouts counted once. Coefficients are per
  +10 percentage points; retain simple Pearson/Spearman, partial r, controls/full
  across-session R2, added across-session R2, indexed residuals and saved models.
  The association model's R2 differs from the source UMAP starting-position R2.
- A paired analysis relates composition to tracking-minus-playback R2, separately
  by activity mode, using differences of behavioral controls and shared composition.
  Fits are descriptive/in-sample with no p-values/CIs or causal claims, and no
  neuron-count matching, randomization or new UMAP seed fitting. Type fractions
  sum to one, so do not fit all four with an intercept; independent type fits
  describe a type versus the aggregate of the remaining types.
- Save bundles, tables, source fingerprints and four PNGs under
  data/derived/umap_composition/{digest}/. Tests in test_session_composition.py
  cover confounding reversal, preserved IDs/exclusions and nonidentifiable designs.


## Onset-aligned PC score time courses

- `movement_bouts/02-session-wise-analyses/principal_component_psth.ipynb` plots PC1-3 for one session,
  with raw/corrected rows, tracking red and playback black, mean +/- SEM across
  complete bouts. The user explicitly chose shared TRACKING PCA axes for both
  conditions. Use fixed saved tracking loadings AND training mean; never refit
  or recenter playback. Each mode uses its own saved tracking PCA, so row-wise
  component identities/signs can differ; do not average PCs across sessions.
- Default saved PCA inputs: all neurons, five 100 ms windows over [-0.5, 0),
  raw and baseline_subtracted_-1_-0.7 run paths. Verify source hashes and exact
  recorded neuron IDs/order; reject whitening/standardization and missing PCs.
- Read original recordings for post-onset data, caching one source collection.
  Extract [-1.2, 1), display [-0.5, .5), native 5 ms bins, Gaussian sigma .01 s
  (0 disables). In corrected mode subtract each bout/neuron's raw [-1, -.7)
  baseline, then smooth, then apply saved PCA transform. This is weighted neural
  activity in PC units; no additional score-baseline re-zeroing is performed.
  Corrected PC baseline need not be zero because of the saved PCA training mean.
- `pc_psth.py` keeps indexed complete-bout labels, exclusions, per-bout scores,
  mean/SEM, time centers and provenance. Complete-window selection is identical
  between modes/neurons. Conditions are assigned at onset; transition-crossing
  windows are not separately excluded. Post-onset data lie outside the PCA fit
  interval. Symmetric smoothing can spread responses across onset.
- `summarize_pc_psths` reduces one session's projected bouts to all/left/right
  means/SEMs, bout counts/IDs and model references. Unknown directions enter only
  the all-direction view. No per-bout score arrays are retained in the cache.
- Notebook precompute cell projects all eligible sessions once, groups recording
  loads by source collection, derives all directions from each projection, then
  releases the recordings. `pc_psth_cache` is memory-only; completed sessions can
  be reused on a rerun with matching settings. Settings changes invalidate the
  cache; display limits can change within the extraction without recomputation.
  CACHE_SESSION_INDICES optionally restricts scope (default all eligible sessions).
  Slider/direction callbacks use get_cached_pc_psth only: no I/O or projection.
- Notebook includes an embedded static first-session plot and a widget browser
  selecting session with a SelectionSlider (continuous_update=False, actual saved
  idx values) and initial direction. Animal/headstage/recording identity appears
  below the slider; controls redraw static figures. Selected
  traces remain in memory; figures display only in the notebook. User requested
  no automatic file saving (neither PNGs nor result bundles).
  No original PCA models or extraction outputs are overwritten.
- Each PC PSTH has a small BAR PLOT below it: x=individual units in the
  original recording/PCA order (neuron ID suffix labels), y=signed loading from
  model.components_[pc]. User clarified this is not a weight-distribution
  histogram. Use a zero line and common symmetric y limits across all PCs/modes.
  Changing this display does not invalidate or recompute the in-memory PSTH cache.
- Tests in test_pc_psth.py verify equality with sklearn transforms for both
  modes, correct stored centering, IDs/bounds, SEM, missing conditions and models.

## Population PSTHs by early mean speed

- `GROUP_FEATURE` selects early_mean_speed (default), peak_speed, or
  peak_speed_latency_s. Both speeds use SPEED_EDGES in position units/s;
  latency uses PEAK_LATENCY_EDGES_S (100 ms groups up to 1 s, then >=1 s).
  Latency measures onset to the first maximum in the saved early interval.
  All plots remain movement-onset aligned; labels follow the selection and
  binned_summary records group_feature. Rerun below constants after changing it.

- `movement_bouts/03-pooled-bouts-analyses/early_speed_population_psth.ipynb` is a simple standalone
  movement-onset population PSTH using all saved sessions by default, with separate
  tracking/playback panels. Groups: [0,.5), [.5,1), [1,1.5), [1.5,2), [2,3),
  [3,4), [4,6), [6,10), [10,infinity)
  position units/s from the saved early_mean_speed label. Invalid speeds are counted.
- Settings select sessions, edges, extraction [-1.2,1.2), display [-.5,1), baseline
  [-1,-.7), native 5 ms bins and Gaussian sigma .01 s (zero disables smoothing).
  Reuse session_neuron_psths, averaging bouts within each neuron/group/condition
  before equal weighting of recorded session units. Shading is SEM across unit
  PSTHs, not independent animals. Group membership differs; report counts of
  complete bouts, contributing units/sessions and bounds exclusions explicitly.
- Load original neural collections one at a time; retain only unit PSTHs. The user
  selected the same blue-to-red coolwarm speed scale in both condition panels;
  SPEED_CMAP exposes it in settings. Color identifies speed, overriding the usual
  condition colors for this plot. No original or derived
  data files are written. Notebook includes its executed figure. Tests in
  test_speed_population_psth.py exercise exact edges, IDs, equal-neuron weighting,
  empty groups and bounds handling using the actual notebook code.
- The same collection pass also computes unsmoothed QUANT_BIN_WIDTH_S=.1 s
  PSTHs directly from counts, using the same per-bout baseline and unit weighting.
  binned_neuron_psths retains unit means; binned_summary exposes exact means/SEMs,
  interval bounds and coverage. Full-window tracking/playback heatmaps share one
  zero-centered ACTIVITY_CMAP scale. No pre-onset zoom or sound masking: user
  deferred those alternatives. Y labels report bout/unit counts per speed row.
- A static selected-interval plot and SelectionSlider show group mean +/- SEM,
  shared condition y scale, categorical speed intervals and matching speed colors.
  The selector redraws cached summaries only (continuous_update=False), with no
  recording reads or fitting. Its y scale updates for the selected interval.
  Tests also check raw-count quantification, shared heatmap normalization and
  the in-memory slider callback.
- The final neuron-type section reuses cached speed-group unit traces for a
  four-row (Motor/Sensory/Sensorimotor/None), two-column (tracking/playback)
  PSTH figure. Keep common speed colors and shared axes, equal neuron weighting
  and SEM across units. Match full IDs to df_clus_encoding_phd.pkl; missing IDs
  remain unclassified, excluded only from type panels, never assigned to None.
  recorded_units/recorded_unit_types retain all selected session units once;
  neuron_type_inventory and neuron_type_coverage report overall/per-cell coverage.
  type_population_psths, type_population_counts and type_psth_summary retain exact
  memberships, means/SEMs and coverage. Count bouts once per session containing
  the type, not once per neuron; bounds exclusions use the same session scope.
  Type populations are not count- or session-matched. No additional recordings
  or derived files are loaded/saved when replotting these cached type traces.

- The final experience section in `03-pooled-bouts-analyses/early_speed_population_psth.ipynb`
  reuses cached real-bout unit PSTHs: Naive source sessions 0-5 versus Experienced
  6-11 within each animal/headstage collection. Use `session_info.session`, never
  neuron-ID suffixes. `SESSION_INDICES` still limits scope; later sessions are
  excluded and listed. This display uses all available neurons/all types without
  the ridge analysis's count matching. Experience rows x condition columns share
  speed edges/colors and axes, baseline and smoothing; color continues to encode
  the selected movement feature. Each neuron's own real-bout features determine
  groups, with equal-neuron means/SEM. Retain `experience_population_psths`,
  `experience_population_counts`, `experience_psth_summary`, composition and
  excluded-session tables. No additional recording/classification reads, fits or
  derived files; this section can run immediately after the initial averaging cell.
- The following experience comparison shows ALL complete `QUANT_BIN_WIDTH_S`
  intervals (default 100 ms) in the display window simultaneously; user explicitly
  rejected a time selector. Within every bin, Naive is left/open and Experienced
  right/filled, with one shared feature color and a short connecting segment for
  each speed group. No segments connect different time bins. Horizontal offsets
  are display-only: both endpoints summarize the same time interval. Tracking and
  Playback use stacked panels with shared axes. Reuse unsmoothed cached
  `binned_neuron_psths`, the original baseline and equal-unit weighting. Error bars
  follow `SHOW_SEM`. `experience_binned_summary` retains cohort means/SEMs/coverage;
  `experience_change_summary` retains both endpoints and Experienced-minus-Naive
  `change_hz`, with missing values for absent cohorts. These are cohort comparisons,
  not matched neurons or inferential tests. The figure and exact difference table
  are embedded in the notebook; no additional I/O or derived files.

## Overall movement-bout characterisation

- `movement_bouts/01-quantifying-movement-bouts/movement_bout_characterisation.ipynb` independently reads saved
  bout/session tables and detection parameters, without original recordings or neural data.
  Default: one entry per animal/session, preferring hs0 and retaining hs1-only sessions,
  matching the movement-bout heatmaps. Paired headstage recording IDs were verified to
  agree, but extracted behaviour differs slightly; select one stream rather than deduplicating rows.
- Preserve original bout/session IDs. Show tracking red/playback black: full-range
  speed/duration/path distributions and ECDFs, distance-duration/endpoint plots,
  paired session medians by animal, independent hypothetical cutoff curves/tables,
  and largest-bout IDs/onset times. Duration=end-onset; directness=abs(end-start)/path.
  Use position units; saved mean_speed describes the whole bout, not initial/peak speed.
- No movement filters or detection changes are applied. Missing endpoints are counted
  per metric. SESSION_INDICES and ONE_HEADSTAGE_PER_RECORDING control scope.
  SAVE_FIGURES writes four PNGs, characterisation_tables.pkl and provenance.json to
  data/derived/movement_bouts/characterisation/{scope}_{selection_digest}/.
  The notebook includes executed figures. Original bout/extraction tables remain unchanged.
