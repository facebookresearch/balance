# 0.25.0 (Unreleased - TBD)

## Compatibility

- **Added support for Python 3.15.** CI tests it on Linux, macOS, and Windows.
  The optional `did` extra uses diff-diff 4.x on Python 3.15.

## Breaking Changes

- **An explicit classifier needs an outcome coded 0/1 or boolean.**
  Outcomes such as 1/2 or 0/1/2 now raise an error. Before, the model
  returned the most likely class as if it were the average, which biased
  estimates. Recode a two-level outcome as 0/1, or use a regressor.

## New Features

- **The CLI can choose which strings count as missing.** By default, the CLI
  reads its input with pandas' missing-value strings, so Namibia's country
  code `NA`, or a survey answer `None`, becomes missing. `--na_values` replaces
  that list, and `--na_values_columns` limits it to chosen columns; other
  columns keep pandas' list, and empty fields are always missing. For example,
  `--na_values NULL,null --na_values_columns country` keeps `NA` as a batch
  key, while `NULL` and empty batch keys still raise an error. Without these
  options, parsing is unchanged.

## Bug Fixes

- **Numerical change for reordered transformation results.** A custom weighting
  transformation that reordered its pandas Series could shift covariate values
  between sample and target rows and change fitted weights. Series results now
  align by index before the sample and target are split. Refit any saved model
  that used a callback that reordered its Series results.

- **CBPS scoring reuses the covariates selected at fit time.** A custom
  transformation that adds a covariate can now run during scoring even if an
  excluded raw covariate has the same name. Refit older models affected by
  this error to save the original covariate selection.

- **Custom adjustment history records the applied weights.** The stored history
  uses the responder label order and numeric precision of the active weights.
  A failed in-place trim also preserves a shared responder and target.

- **Weighted outcome fits and bootstrap intervals validate row alignment.**
  They require covariates, outcomes and labeled weights to have matching row
  indexes in the same order. When reusing a fitted model, bootstrap refits match
  the original responder weights when the model stores them. Responder weights
  must remain finite and strictly positive in the estimator's precision.

- **Model matrices preserve sanitized categories and nullable Booleans.**
  Dropping rows with missing data preserves category levels under their final
  column names. Extra scoring columns cannot displace a fitted covariate with
  the same sanitized name or alter which rows are kept. Boolean formulas use
  Boolean values and retain a separate missingness indicator when fitted with one.

- **Weighted diagnostics handle missing and zero-weight observations.**
  Rounded confidence intervals return `(NaN, NaN)` for columns with no observed
  positive weight and handle confidence levels near zero and one. Median
  breakdown uses observed weights and compares totals accurately even at extreme
  scales. KLD validates weight shape, uses positive-weight observations to
  classify numeric columns, and normalizes large finite weights for density
  estimation.

- **Distribution plots preserve covariate names.** Seaborn plots keep covariates
  named `_w` or `dataset`, and Plotly plots keep a covariate named `weight`.
  Unweighted Seaborn plots ignore supplied weights. Plotly computes densities
  at extreme finite scales and omits datasets with insufficient positive-weight
  variation.

- **Trimming and raking preserve representable weights at extreme scales.**
  `trim_weights` can normalize finite weights even when their sum exceeds the
  floating-point range. Raking avoids overflow and underflow when scaling
  margins, updating cells, and scoring a new sample, while keeping structural
  zeros at zero.

- **IPW fits no longer warn with scikit-learn 1.10.** scikit-learn 1.10
  deprecated `LogisticRegression(C=...)` in favor of `alpha = 1 / C`, warns on
  every fit that sets `C`, and removes `C` in 1.14. The default IPW model now
  sets `alpha` when scikit-learn has it, so each fit no longer raises a
  `FutureWarning` per candidate penalty, and IPW keeps working once `C` is
  removed. Weights are unchanged with earlier scikit-learn versions and agree to
  about 12 significant digits with 1.10.

- **IPW diagnostics report the model's penalty with scikit-learn 1.8 and
  later.** The `ipw_penalty` row showed `deprecated` with scikit-learn 1.8 and
  1.9 and was missing with 1.10, which removed `LogisticRegression(penalty=...)`.
  It now shows the penalty the model uses (`l2` by default, or `l1` or
  `elasticnet`), worked out from `l1_ratio` and from `C` or `alpha`. An
  unpenalized model, or a cross-validated model that chooses `l1_ratio` while
  fitting, gets no row.

- **Model matrices keep a literal `_NA` category separate from missing
  values.** A covariate that holds both the text `_NA` and missing values no
  longer fails with "Can't add NA indicator"; the two get separate columns
  when fitting and when replaying a stored formula. Formula replay no longer
  reports a duplicate column when a generated missingness indicator has a
  sanitized name, and dropping rows with missing values warns only when a row
  is actually dropped.

- **Data helpers keep row labels, column names and values.**
  `row_pairwise_diffs` keeps a column named `source` and rows with duplicate
  labels. `rm_mutual_nas` keeps a Series' values and metadata and matches a
  Series with an unlabeled array by position. `find_items_index_in_list`
  returns the first match when tuples and NumPy arrays compare equal. Grouped
  computations no longer show pandas' grouping-column warning, whether pandas
  raises it as a `DeprecationWarning` (2.2) or a `FutureWarning` (2.3), and
  combining frames that hold interval categories no longer shows a pandas
  hashing warning.

- **Weighted summaries keep each row's weight with that row.** When a
  formula or the default encoding of categorical columns drops rows with
  missing values, `descriptive_stats` drops their weights too, instead of
  pairing the remaining rows with the wrong weights.

- **Distribution distances are more accurate.** Earth Mover's Distance
  ignores categories that only appear with zero weight, compares numeric
  columns by their values even when one sample only contains 0 and 1 (for
  example, `emd([0, 1], [0, 5])` is now 2.0 instead of 0.5), and keeps the
  spacing between large integers such as nanosecond timestamps. Discrete KLD
  keeps the small probabilities of rare categories: a category missing from
  the target gets probability 1e-12 before the target is rescaled to sum to 1.
  KLD also rejects negative, missing or infinite weights.

- **Weighted standard deviations, ASMD and R² stay finite at extreme
  scales.** Standard deviations and ASMD no longer return `inf` or `NaN` when
  an intermediate variance or difference of means is too large or too small
  for a floating-point number. Weighted R² keeps adjacent large integers
  distinct, handles pandas missing values, and stays accurate when
  intermediate sums of squares overflow or underflow. For a constant outcome
  it returns 1 for perfect predictions and 0 otherwise.

- **Q–Q plots use the current axes when given only a target,** and a
  plot with no datasets raises a descriptive error.

- **Raking normalizes each margin over the categories present in the
  sample.** Target-only categories used to leave margins with different
  totals and could stop the fit before it matched the supported margins.
  Raking also uses the covariates returned by transformations, including one
  named `weight`.

- **Rake and poststratification replay keep finite weights at extreme
  scales.** Replay reconstructs the fitted weights even when an intermediate
  cell ratio overflows or underflows. Poststratification also tracks rows
  that transformations make missing. Both methods keep a literal `__NaN__`
  value in its own cell, separate from missing values. Models saved by
  earlier releases still transfer to new data with missing values; new data
  that contains the literal text `__NaN__` needs a new fit, because those
  models stored it together with missing values.

- **IPW and CBPS keep zero design weights at zero during percentile
  trimming,** both when fitting and when predicting. With `max_de`, IPW raises
  a clear error when no candidate model meets the design-effect limit, and it
  keeps the original input columns for replaying transformations. CBPS checks
  candidate feasibility against the limit and the solver's tolerance, and
  rejects `max_de` values below 1.

- **Frames keep variable names, predictions and shared targets intact.**
  Comparisons across linked samples keep variables named `source` or `index`,
  including the row that shows the change after adjustment. Sample frames
  accept nullable decimal weights (`Float32`, `Float64`), and summary
  statistics accept nullable integer weights. A row filter that removes no
  responders keeps the fitted outcome model. When predicting for both
  responders and target, both sets of predictions are computed before either
  is saved, and saving predictions scored on another frame requires the same
  unit IDs in the same order. Applying a fitted weighting model keeps the
  frame's original unadjusted weights and leaves the frame unchanged if
  scoring fails. When the responders and the target are the same frame,
  changing responder weights, saving responder predictions, and fitting or
  transferring an outcome model leave the target unchanged. Trimming a frame
  without a target gives the same result whether it returns a copy or changes
  the frame in place.

- **Covariate checks keep a literal `_NA` separate from missing values.**
  KLD, EMD, CVMD, KS and `summary()` no longer fail with "Can't add NA
  indicator" when a covariate holds both the text `_NA` and missing values.

- **Outcome models accept non-string outcome names.** A name such as `7`
  is stored as `"7"`; a learner map may use either form, and names must stay
  unique after this conversion. Fitting, prediction, AIPW and bootstrap
  intervals work with these names, including AIPW when the model covers only
  some of a frame's outcomes. Very small but unequal fit weights are no longer
  treated as equal.

- **Numerical change:** **Cross-fitted AIPW handles more data.** Folds are
  formed among the rows the formula keeps, so estimates change when a formula
  drops responder rows. Categories seen only in responders with some missing
  outcomes are allowed, and averaging fold predictions no longer overflows.
  With native-categorical learners (the default on scikit-learn 1.4 or
  later), cross-fitting and bootstrap intervals no longer fail when a fold or
  resample has no missing values in a covariate that is missing elsewhere.
  Outcome models also keep a literal `_NA` category separate from missing
  values; native models still treat unfamiliar categories as missing.

- **The CLI rejects a shared file for weights and diagnostics.** It
  checks before weighting starts and again before writing diagnostics, so the
  weights are never overwritten, even when two names point to the same file
  (a link, a relative path, or a name that differs only by case on macOS or
  Windows). Streams such as `/dev/stdout` and `/dev/null` can still receive
  both outputs.

- **Diff-diff fits work with diff-diff 3.3 through 4.x.** DiD, static
  TWFE and 2x2x2 TripleDifference pass the 0/1 post column under the name the
  installed release accepts (`time` in older releases, `post` in newer ones).
  The history filter keeps columns named in estimator-specific fit arguments,
  such as a TripleDifference `partition` column, and formula covariates.

- **Sample standardization and numeric transformations preserve exact integers.**
  Standardization widens a float dtype or retains the original integer dtype.
  When pandas would round a value before a callback runs, the combined column
  keeps its original scalars in an object dtype. Quantization preserves those
  values when there are too few rows to bin. Otherwise it bins them as before,
  computing bin edges in float64, and logs a warning when that rounds an
  integer larger than 2**53.

- **Rake and poststratification fill missing numeric and temporal covariates
  without pandas dtype warnings.** Fitting and replay with
  `na_action="add_indicator"` fit the marker and observed values into a
  compatible dtype while preserving the input frame's metadata.

- **Numerical change:** **Rake and poststratification preserve zero design
  weights in cells with zero fitted sample mass.** Fit and replay keep those
  weights at zero even when trimming the lower tail. Strict transfer rejects
  positive weights for cells without fitted sample mass. Normalization also
  accepts small positive weight totals.

- **Poststratification matches observed numeric cells even when missingness
  differs across input frames.** Numeric and textual cell values retain their
  own matching rules. Large integer keys stay exact across integer and float
  inputs, and `na_action="drop"` restores missing weights to the correct
  positions when index labels repeat.

- **Numerical change:** **Weighted quantiles use probabilities that are
  invariant to weight scaling.** Columns without observed positive-weight
  values or with infinite observed weights return NaN. Other columns keep
  their results, and invalid quantile probabilities raise `ValueError`.

- **Outcome fits keep weights paired with outcomes when row labels repeat.**
  Standalone fits also reject covariate and outcome inputs with unequal row
  counts before building the model.

- **`BalanceDFCovars.from_frame()` keeps `weight` and `weights` covariates.**
  It supplies unit weights when callers omit the explicit weight series and
  gives an index level a distinct name if its label conflicts with a column.

- **The diff-diff adapters preserve the active weight and explicitly selected
  columns when their names match balance history columns.** Unknown estimator
  errors list available estimators without accessing deprecated aliases.

- **CSV export accepts legacy positional options and `line_terminator`.**
  The options work with current pandas, including when writing to file-like
  destinations. CLI missing-value overrides preserve the installed pandas
  defaults for unselected columns.

- **Model matrices, rare-level lumping, and CLI batching work on pandas 1.5.**
  Single-column batches preserve their original key values.

- **Model matrices accept a categorical column that already has an unused
  `_NA` level.** `model_matrix()`, `covars().model_matrix()`, and IPW without
  transformations previously failed with "new categories must not include old
  categories". Missing entries now use the existing `_NA` level and are marked
  in the indicator column.

- **`keep_only_some_rows_columns()` applies a row expression once to each
  sample.** An expression that depends on the index or on other rows (such as
  `index >= 1` or `x > x.mean()`) could be applied twice and remove extra
  rows. Filtered frames now keep their original row labels instead of
  renumbering rows from 0, so cached IPW predictions stay paired with the
  correct respondents.

- **Transferred IPW models score new rows that reuse training index labels.**
  After `set_fitted_model()`, `predict_proba()` and `design_matrix()` could
  return the training rows' values when the new rows had the same labels (for
  example, both indexed from 0). They now return values for the new rows.
  `set_fitted_model(inplace=True)` also keeps the target's design weights when
  the responder and target are the same SampleFrame.

- **Failed weight changes leave the sample unchanged.** When `set_weights()`
  rejects new weights, the existing weights stay exactly as they were (large
  integer weights used to be converted to floats and change). A failed
  `trim()` no longer leaves a `weight_pre_adjust` column behind.

- **Numerical change:** **Weighted means, variances, and Kish design effects
  no longer overflow.** Large integer values or weights used to wrap around
  silently and give wrong results, such as a negative mean or a design effect
  below 1; very large or very small floating-point inputs gave `inf` or `NaN`.
  Variances also stay accurate when one weight is far larger than the rest.
  The variance of a single observation is now always missing, never `inf`.
  Frequency tables and categorical plots normalize weights whose total is too
  large to add up directly. Variances of `float32` columns, including pandas'
  nullable `Float32`, no longer overflow under NumPy 1.x or 2.x. Results for
  ordinary inputs are unchanged.

- **Numerical change:** **IPW weights sum to the target total at extreme
  weight scales.** This holds when weights are tiny or huge, when sample and
  target weights differ greatly in size, and when a propensity score is
  extreme. Cross-validation works with fewer than 10 rows and keeps a model
  that is exactly one standard error from the best one. When too few rows
  have positive weight for cross-validation, IPW warns and uses the strongest
  penalty.

- **Raking accepts explicit zero-weight categories in target margins.**
  Sample rows in a category with a zero target total get weight 0 instead of
  raising an error. The rows that keep these categories count toward
  `target_margins_max_length`. Unequal margin totals are rejected even when
  they are very small, and margins with many fractional categories no longer
  fail with an overflow error.

- **Numerical change:** **Raking and poststratification trim only rows that
  carry weight.** Rows with zero design weight, rows in cells with zero target
  mass, and (with `strict_matching=False`) rows in cells missing from the
  target stay at zero during fitting and replay. Trimming limits (mean ratio
  and percentiles) are computed from the remaining rows, so results change
  when such rows exist, including with upper-only trimming.

- **Numerical change:** **Outcome bootstrap refits keep each outcome's model
  type.** A continuous outcome whose bootstrap draw contains only 0s and 1s is
  still fit with regression; such draws used to be skipped, which biased the
  interval. Refits keep explicit calibration and ensemble learners, and
  `learner_from_model()` now unwraps only `CalibratedClassifierCV` (for a
  random forest it used to return a single tree). Nullable binary labels and
  missing nullable AIPW outcomes also work with pandas older than 2.2.

- **Outcome diagnostics pair weights with outcomes by row position.**
  Weights with duplicate index labels no longer shift against the outcomes,
  and weights with different labels no longer raise an error. Normalization
  works when finite weights are too large to add up directly.
  `weights_impact_on_outcome_ss()` now raises an error when either set of
  weights has no positive weight, instead of returning missing results. The
  constant-weight AIPW warning now describes the unweighted residual
  correction.

- **Numerical change:** **Paired outcome tests give the same answer in any
  outcome units.** Rescaling an outcome (for example, from dollars to cents)
  no longer changes the paired t statistic or p-value; very small outcomes
  used to give `NaN`, and very large ones infinite intervals. Two sets of
  weights that differ only by a constant factor still report no difference.
  A missing (`NaN`) confidence level raises an error.

- **Distribution diagnostics handle covariates named `prop` or `dataset`.**
  `relative_frequency_table()` names the category column `category` when the
  covariate is called `prop` (it used to fail), and categorical plots of a
  covariate called `dataset` show its categories instead of one bar. ASCII
  plots no longer fail when a dataset's weights are all zero. `ks()` raises an
  error for missing, infinite, or overflowing weights on observed values
  instead of returning `NaN`. `asmd()`, `kld()`, `emd()`, `cvmd()`, and `ks()`
  return `NaN` when there are no covariates to compare, instead of failing.

- **`auto_spread()` checks duplicate keys with missing values.** A column
  whose missing values repeat for one ID is no longer chosen as the key, so
  pivoting no longer fails with "Index contains duplicate entries".

- **The CLI writes CSV headers when no rows are returned.** The weights file
  keeps the input (or `--keep_columns`) header instead of being empty, and
  empty batched diagnostics keep their batch-key columns. When the CLI is
  called from Python with a categorical batch column, categories without rows
  are skipped.

- **The CLI checks `--keep_row_column` and `--covariate_columns_for_diagnostics`
  before weighting.** A missing `--keep_row_column` reports "not in input
  columns" instead of a `KeyError`. Diagnostic columns outside
  `--covariate_columns` are ignored with a warning; if none remain, the CLI
  raises an error instead of failing after weighting.

- **Numerical change:** **Failed CLI weighting writes missing weights.** With
  `--succeed_on_weighting_failure`, rows whose weighting failed get blank
  weights, as the flag's help says; they used to be written as 1. In batched
  runs, successful batches keep their adjusted weights.

- **Simulated data, IPW, and CBPS preserve the caller's NumPy random state.**
  Simulated data still use the original seeds, and IPW uses a local random
  generator for fold assignment and unset sklearn estimator seeds.

- **Numerical change: `--return_df_with_original_dtypes` no longer corrupts
  adjusted weights.** With integer input weights, the CLI cast the adjusted
  weights back to integers: a weight of 0.5 became 0, and 200 in an `int8`
  column wrapped around to -56 (nullable `Int64` weights stopped the run with
  a `TypeError`). The weight column now keeps its original dtype only when
  that dtype holds every adjusted weight exactly; otherwise it keeps the
  computed weights and logs a warning. Rerun CLI jobs that used this flag with
  integer weights.

- **The CLI splits sample and target rows by position.** Boolean sample markers
  no longer pass through pandas' label realignment, preventing
  `IndexError: indices are out-of-bounds` when cached marker labels are stale.
  Ordinary inputs, including missing sample markers, keep their prior behavior.

- **Distribution plots recognize categorical column types.** ASCII, seaborn
  and Plotly plots draw strings, pandas categories and Booleans as categories,
  even with `numeric_n_values_threshold=0`. Only columns holding real numbers
  in every plotted frame get numeric plots; dates, durations and complex
  numbers are now drawn as categories (some backends previously drew dates as
  numbers, and others failed). Seaborn proportion plots show 0 for a category
  missing from one frame. Plotly bar charts use a categorical x-axis in sorted
  order (pandas categoricals keep their order), even when the first frame
  lacks a category. `relative_frequency_table` leaves out unused categorical
  levels on every pandas version (pandas < 3 listed them with proportion 0).

- **The CLI runs `--method poststratify` again.** The CLI passed the IPW model
  options (`max_de`, `lambda_min`, `penalty_factor`, ...) to every method, and
  since 0.20.0 `poststratify` raises `TypeError` on keyword arguments it does
  not take, so every CLI poststratify run failed. The CLI now leaves those
  options out for poststratify.

- **Poststratify preserves covariates named `design_weight`.** An internal
  design-weight column overwrote that covariate before computing joint cells,
  producing incorrect weights or a false strict-matching error. Internal
  weights now use an unused column name so fitting and stored-model replay
  retain the intended cell distribution.

## Code Quality & Refactoring

- **`BalanceCLI.read_input_file()` reads the CLI input file.**
  `load_and_check_input()` now calls it, so input parsing lives in one
  method. Parsing is unchanged.

## CI & Packaging

- **Interrupting the documentation build stops a running tutorial notebook
  and its kernel.** Before, the build waited for the notebook to finish, so a
  stuck notebook left the pages half-updated and the build locked. Now it
  stops the notebook and its kernel, kills them if they are still running
  after 3 seconds, and then restores the pages and removes the lock. The
  kernel's connection file no longer stays behind in the temporary directory.

- **The documentation build runs notebook kernels over local IPC when
  ZeroMQ supports it and the socket path fits;** otherwise it uses TCP. Each
  build uses a private socket directory and removes it during cleanup,
  including after an interrupt. The API quickstart and BRFSS tutorials load
  plotly so their interactive charts appear in the HTML export, and static
  chart images in exported tutorials carry text descriptions. The API
  reference build fails on Sphinx warnings and publishes only the rendered
  HTML, and the website installs its dependencies from the checked-in
  lockfile. Tutorial notebooks use explicit ID and weight columns, the
  quickstart, new API, ASCII plots and BRFSS tutorials no longer hide
  warnings, and tutorial CI treats `UserWarning` and `FutureWarning` as
  errors.

- **Package builds use SPDX license metadata** and include both license files.
- **Documentation builds restore the original source pages** on success or failure.
  Concurrent builds in the same checkout are rejected before modifying pages,
  and the error explains how to recover after a build was killed. Missing
  Markdown sources are reported before the build begins. If restoration
  fails, the original pages remain available in the backup.

## Tests

- **R reference tests use the default CSV parser precision.** The numerical
  assertions are retained. The AIPW formula-drop test checks the warning from
  its intentionally invalid square roots.

- **CLI tests pass with pandas 3.** Two missing-value tests now treat any
  missing entry as missing, instead of expecting pandas 2's `None` (pandas 3
  stores missing text as `NaN`). The stale sample-marker test now supplies the
  stale marker directly, instead of writing into pandas 2's private column
  cache, which pandas 3 removed. The checked values are unchanged.

# 0.24.0 (2026-11-17)

## TL;DR

- **Breaking Changes:** Check the migrations for saved models, trimming limits and the retired CBPS reference loader; missing values no longer count as zero, and refits keep predictions until explicitly refreshed.
- **New Features:** Optional cross-fitting uses held-out predictions for population outcome estimates (AIPW), while saved IPW/CBPS models keep the preparation details needed for reuse.
- **Bug Fixes:** Weighting, missing-data statistics, model reuse and diagnostics now handle more edge cases correctly, with clearer errors when inputs cannot be used safely.
- **Documentation:** Formula errors and weight-trimming instructions explain what went wrong and which settings to use.
- **Code Quality & Refactoring:** Reusing weighting models avoids duplicate predictions, and temporary bootstrap fits use less memory without changing results.
- **Tests:** More comparisons against recorded R results check numerical behavior; test data and source notices stay together, and Bento flags preserve the requested test selection.

## Breaking Changes

- **The CBPS reference dataset is no longer included in installed balance.**
  `balance.datasets.load_cbps_data` and `load_data("sim_data_cbps")` have been removed. `load_data()` and `load_data("sim_data_01")` still work as before.
  **Migration:** use the repository-only `load_cbps_reference()` for CBPS reference examples; see Tests for the data and loader location.

- **Numerical change:** **Missing values no longer count as zeros in weighted statistics.**
  Means, sample variances, variances of weighted means, standard deviations and confidence intervals now leave out a missing value and its weight, separately for each column. Missing weights are also left out; actual zero values still count. Previously, a missing value counted as zero but its weight stayed in the mean's denominator.
  **Migration:** use `fillna(0)` first only if you intend to replace missing values with zero. This change does not affect inputs without missing values or weights.

- **Saved models now remember how categories became model inputs.**
  When categories are converted into model columns, reusing a model needs its original conversion record (`preprocessing_state`). Unknown categories, newly missing category values, formulas whose transformations cannot be reproduced, and outdated category-column labels now raise errors instead of silently changing model columns or setting them to zero.
  **Migration:** refit older saves missing this record, or using old category-column labels containing NumPy type names. Include intended categories when fitting; for newly missing values, use a learner that supports accepting missing categories directly (native missing-category handling) if you cannot include them at fit time.

- **Reusing IPW/CBPS on new data needs repeatable transformations.**
  `transformations="default"`, `quantize` and `fct_lump` depend on the data. They cannot be applied to different covariate data unless their original parameters are retained; reusing the model on the same data still works.
  **Migration:** fit with `transformations=None` or repeatable (deterministic) transformations that keep their original parameters. Fit a new model on the scoring sample/target if you want new bins.

- **Rake recognizes `1` and `1.0` as the same category.**
  Integer-valued floats, including pandas categorical levels, now get labels without `.0` in fitting and `predict_weights()`. This avoids false sample/target mismatches with `transformations=None`.
  **Migration:** refit older saved rake models with labels such as `"1.0"` before reusing them, even on their original rows.

- **`trim_weights` catches overlapping limits and impossible totals.**
  A single `weight_trimming_percentile` trims both tails. Values of at least `0.5`, two nonzero tails summing to at least `1`, or calculated lower/upper bounds that cross now raise `ValueError` rather than clipping arbitrarily; `0.95` previously collapsed CBPS weights to two values.
  **Migration:** use `0.05` for 5% at each tail, or `(0.0, 0.05)` for only the top 5%. A one-sided 100% limit is still allowed when the other tail is disabled. Zero weights stay zero when preserving an already-zero total; preserving a positive original total raises an error if trimming removes all weight.

- **Refitting or transferring an outcome model keeps existing predictions.**
  Sample and target prediction columns, including manually added ones, are kept rather than refreshed automatically. Warnings name columns that may be out of date; these warnings are not errors. Predicting on the target still copies a shared target before writing.
  **Migration:** rerun `frame.predict_outcomes(on="target")`, or `on="sample"`, when you need predictions from the new model.

- **Bootstrap intervals need the model's original training data.**
  Stored outcome models now keep one extra copy of their raw training inputs; deep-copying a frame copies those inputs too.
  **Migration:** refit older models without these inputs to get bootstrap confidence intervals, or use `ci_method="analytic"` for uncertainty that treats the predictions as fixed.

## New Features

- **`BalanceFrame.aipw(n_folds=..., random_seed=...)` can cross-fit the outcome model.**
  This optional mode fits on groups of training rows and predicts rows left out of each fit; `cross_fitted_aipw_point_estimate` provides the standalone function. The default full-sample estimate is unchanged.
  - Each fold keeps the selected variables, original fitting weights (not weights changed since fitting), and common covariate layout; it refits any scalers and learners. Stored frame, model and prediction state is untouched.
  - The residual correction still uses existing adjusted sample weights. Cross-fitting the weighting model and AIPW confidence intervals are not included.
  - Legacy or transferred frame models without matching records of the original fit must be refit. Weighted fits with incomplete training rows need the original fit weights passed explicitly to the standalone function.

- **IPW and CBPS save how training data were prepared for the model.**
  Their model dictionaries keep `preprocessing_state`, which is reused when predicting weights for held-out rows. IPW saves it with `store_fit_metadata=True` or `store_fit_matrices=True`; CBPS saves it with `store_fit_metadata=True`. It is `None` if the code that builds model inputs reports no preparation record.

## Bug Fixes

- **Numerical change:** **IPW now saves the model fitted to all training rows.**
  With built-in logistic regression, `max_de=None` and `num_lambdas > 1`, `store_fit_metadata=True` previously saved the last cross-validation fold's model, trained on 90% of rows. Weights, `model["fit"]`, coefficients and stored probabilities now use all rows at the chosen regularization level (`lambda`). This fixes differing weights from `fit()` and `adjust()` under the `BalanceFrame.fit(method="ipw")` default; other paths are unchanged.

- **Numerical change:** **Poststratify keeps useful numeric bins when values are missing.**
  With `na_action="add_indicator"` and `transformations="default"`, numbers used to become `object` values and be lumped by `fct_lump`, often into one cell with no adjustment, instead of binned by `quantize`.
  Fitting and `predict_weights()` now transform before filling missing values, as rake does. Missing numeric values and rare missing non-numeric levels keep their own `"__NaN__"` cell instead of being lumped with rare levels. `na_action="drop"` is unchanged.

- **Numerical change:** **Poststratify no longer invents cells for unused categories.**
  Pandas' `groupby(observed=False)` created combinations absent from the data: sample-only cells silently got zero weights with `strict_matching=True`, and target-only cells got infinite `cell_weight_ratio` values. Only observed combinations are now used, as with `object` columns; strict matching raises when a sample cell is missing from the target. `object` inputs are unchanged.

- **Numerical change:** **Rake keeps each weight on the right row.**
  When training has dropped rows for missing values, filtered training weights are restored to scoring-row positions before prediction repeats that row drop, without filtering weights twice. Fitting and reuse both use retained row positions, so repeated index labels neither weight dropped rows nor duplicate retained weights. Non-finite caller-filtered training weights are rejected before restoration.
  Returned weights keep the full sample index and its name. This also fixes named-index `KeyError` failures, a covariate named `index` replacing the weights' index, and unwanted renaming to `"index"`.

- **Rake warns when it stops short of the requested match.**
  `converged=1` now means the final deviation is at most `convergence_rate`. A `rate_tolerance` stop above that limit returns `converged=0` and warns with the remaining deviation, including when available sample combinations cannot reproduce the target. The stopping rule and fitted weights have not changed.

- **Formula errors are clearer without changing valid expressions.**
  Only standalone dots expand into variables; decimal numbers, attribute access and quoted labels are left alone. Malformed formula tokens raise actionable `ValueError` messages, as does a standalone dot when no variables are available.

- **Dropping rows for a formula keeps data, weights and outcomes together.**
  Warnings identify affected factors/columns, original sample/target row positions and labels, and short examples of inputs and calculated values. All formulas use the same retained rows; fitting and prediction use the corresponding weights and outcomes. Other row-drop helpers also align covariates and weights by position when index labels repeat.

- **Category calculations keep the same model columns when saved and reused.**
  Formulas first use the original boolean/numeric values, then store category results in a form that survives pickling. NumPy category labels and category-comparison columns stay stable. Dropping missing rows keeps unused levels labelled the same way as observed levels; see Breaking Changes for older saves and unsupported reuse.

- **Filling missing values respects column types and leaves your input alone.**
  Nullable numeric columns use an `object` fallback only when a string missing-value marker needs it; numeric fills keep native types. Category columns keep all levels and add markers only where needed during weighting fits and prediction. A new missing-value-indicator frame does not replace missing values in the caller's original data.

- **Outcome predictions keep category meanings across batches and transfers.**
  The saved conversion record (`preprocessing_state`) survives pickling. Bootstrap fits keep the original category set and value-type rules, even for rare levels absent from a resample, without silently discarding failed predictions. Unsupported formula reuse and unknown levels in category-indicator columns raise actionable errors.

- **Different outcome learners now agree on a usable input format.**
  The choice no longer depends on outcome-column order. Auto mode uses one-hot encoding (numeric indicator columns for categories) if any learner needs it; forcing native category inputs raises an actionable error if a learner cannot accept them.

- **Numerical change:** **Outcome-model bootstrap intervals use the data that were actually fitted.**
  Resampled fits keep the original selected variables, complete training rows and actual fit weights, even after adjustment or transfer. The point estimate uses the saved model without refitting it; see Breaking Changes for older models and the extra training-data copy.

- **`Sample` keeps weight choices and column roles consistent.**
  Selecting, renaming, reading or updating active weights stays aligned with the sample's underlying responder data. Row/column filtering keeps accessors in sync; conversions preserve the frame's state, declared column roles (such as weights and outcomes), weight history and fitted outcome models. Pickled objects are rebuilt from internal frames; the guard against direct `Sample` construction remains.

- **In-place fitting keeps your before-fitting baseline.**
  `fit(inplace=True)` now preserves a separate unadjusted baseline as it updates the frame in place.

- **Changing an outcome target does not discard the existing weighting work.**
  `fit_outcome_model(target=...)` keeps sample weights, weighting models, adjustment history and the unadjusted baseline. If target data differ, it warns that retained weights may still describe the previous population, while subsequent outcome predictions use the new target.

- **Outcome summaries still work when AIPW is unavailable.**
  The outcome-model summary remains visible and explains which AIPW requirement is not met.

- **Numerical change:** **Covariate views use the weights you supply.**
  Weight names no longer decide whether explicit weights are used. Default unnamed `RangeIndex` weights stay positional even if data labels are reordered. Complete, unique label matches align before length checks and ignore unused weight labels; incomplete unique matches raise rather than silently assigning weights by position.

- **Numerical change:** **Zero or missing weights no longer move weighted quantiles.**
  Those rows are excluded from interpolation by position, so they cannot alter quantile comparisons (QQ plots). With zero or missing total weight, quantiles return `NaN` with a warning, not an error, including a scalar request. Inputs containing only contributing rows are unaffected by this exclusion.

- **Numerical change:** **Distribution and mean-gap diagnostics handle zero weights and constants correctly.**
  Continuous Kullback–Leibler divergence (KLD) leaves out zero-weight rows before fitting its density estimate (KDE) and choosing integration limits. Absolute standardized mean difference (ASMD) stays infinite for unequal constants with zero reference standard deviation; equal constants now have zero deviation.

- **Numerical change:** **Cramér–von Mises distance (CVMD) compares both distributions on the same basis.**
  Numeric and categorical comparisons use an equal mixture of sample and target probabilities, normalizing each set of weights separately, even when they have no values in common. Non-finite, negative and zero-total weights are rejected before probability normalization.

- **Numerical change:** **Weight diagnostics count the intended observations.**
  Weighted-median breakdown includes the observation that first reaches 50% of weight. Kish effective sample size leaves out missing-weight rows; design effect (Deff) and effective sample proportion (ESSP) still use valid weights and require at least one positive weight. Frequency tables keep default unit weights aligned with filtered row indices.

- **Command-line diagnostics keep their batch identifiers.**
  Every output row retains batch keys; conflicting diagnostic names get a `batch_` prefix. Wrong numbers of batch keys and missing keys raise errors rather than cutting off identifiers or silently losing observations before grouping.

- **The diff-diff adapter accepts the upstream survey settings.**
  Replicate-weight column lists, stratum-assignment lists and combined-weight boolean settings are now accepted.

- **CSV output respects pandas' file options.**
  Appending to a file, creating one only if it does not exist, text encoding and filename-based compression all keep their pandas behavior.

- **Distribution plots honor your weight and histogram choices.**
  Single numeric seaborn plots now receive the resolved histogram default rather than the original `None`. Plotly respects `weighted=False` and uniform `weight=None` without adding empty weight columns.

## Documentation

- **README acknowledgements identify the current maintainer and retain contributor credit.**
  List Tal Galili as the active maintainer and include Wesley Lee among the people who developed balance.

- **`dot_expansion()` explains how to fix different formula errors.**
  Its Raises section distinguishes invalid variable arguments, malformed tokens and expanding a standalone dot without variables.

- **IPW/CBPS trimming guidance now states the required setting.**
  Percentile trimming requires `weight_trimming_mean_ratio=None`, rather than the default `20`. Conflicting options fail before fitting and explain that fix; IPW ignores both trimming options when `max_de` is set.

## Code Quality & Refactoring

- **Reusing a transferred weighting model avoids a second prediction pass.** Cached sample probabilities are reused after formula-induced row drops; weights and output positions are unchanged.

- **Temporary bootstrap fits use less memory.** They skip unused raw-training-input copies, including fallback point-estimate fits, without changing estimates, intervals or the original model's fit record.

## Tests

- **PyPI release jobs keep a runner that supports Python 3.9.**
  Pin release tests and publishing to Ubuntu 24.04, matching regular CI, so the move of `ubuntu-latest` to Ubuntu 26.04 does not block deployment before tests start. All Python 3.9–3.14 checks and the requirement that tests pass before publishing are retained.

- **R-inspired test data stay together, with each source identified.**
  `tests/r_inspired/` contains the test inputs and reference material, including required files from nested folders. It is a mixed-license folder: sources are declared and attributed component by component, not covered by one blanket package-license claim. This organization and packaging do not change production numerical behavior.

- **The CBPS reference checks use the same data outside the installed package.**
  The unchanged CSV/R capture and local `load_cbps_reference()` loader live in `tests/r_inspired/fixtures/cbps/`; repository-only reference tests use that loader and the tutorial reads this bank directly. Original CBPS correlation guards and fixture checks are retained.

- **Bento test flags no longer widen your test selection.**
  Flags alone run this package's test directory. When you name Python tests explicitly, leading flags do not expand that selection.

- **Survey outcome tests compare with complete R predictions.**
  Their own fixture bank keeps the original survey API inputs, full outcome-prediction expectations and calibrated generalized-regression (GREG) expectations.

- **MatchIt diagnostic tests use the original LaLonde data and weights.**
  Their own bank keeps matching weights and independent balance-diagnostic expectations; these comparisons do not imply equivalent causal estimates.

- **Paired weight-impact tests keep the complete R expectations.**
  A self-contained bank uses the original LaLonde/MatchIt inputs and full paired R comparison results.

- **glmnet tests keep separate inputs and expectations for each comparison.**
  Self-contained banks retain original inputs with complete fixed-lambda/selected-fit IPW expectations, recorded cross-validation (CV) folds and independent deviance expectations, and independent weighted-scaler expectations.

- **matrixStats/survey tests cover weighted statistics on recorded inputs.**
  Self-contained fixtures cover weighted means, repeated selections, reliability variance and quantiles.

- **recipes and forcats/hardhat tests check the resulting model inputs against R.**
  Separate interaction and category fixtures keep complete R training/scoring matrices and executed factor-matrix comparisons.

- **Survey Kalton/badcal tests compare raking and poststratification with R.**
  Self-contained fixtures keep original inputs and R numerical comparisons. These banks do not claim that every R uncertainty calculation or numerical convention matches balance.

# 0.23.0 (2026-08-04)

## Highlights

This release adds **outcome modelling** to balance. Until now balance answered
"how do I reweight my sample to look like the target population?"; it now also
answers "what is the population mean of my outcome?", with three estimators you
can compare side by side:

| estimator | call | consistent if |
| --- | --- | --- |
| `μ̂_IPW` | `outcomes().mean()` | the weighting model is correct |
| `μ̂_OM` (g-computation) | `outcomes_hat().mean()` | the outcome model is correct |
| `μ̂_DR` (AIPW) | `aipw()` | *either* one is correct (doubly robust) |

The API mirrors the existing weighting axis (`fit` → `predict` → `set_fitted_*`),
and the fitted model is stored on the responder, so it survives `adjust()` and
`set_target()`:

```python
bf = sample.adjust(method="ipw").set_target(target)
bf.fit_outcome_model()                # fit ĝ on the responders (model="auto")
bf.predict_outcomes(on="target")      # score the target -> "<outcome>_hat" columns
bf.outcomes_hat().mean()              # μ̂_OM
bf.aipw()                             # μ̂_DR
bf.summary()                          # all three, side by side
```

See the [outcome-model tutorial](https://import-balance.org/docs/tutorials/outcome_model/)
for the end-to-end walkthrough (including bootstrap CIs and train/holdout
transfer), and
[`architecture_0_23_0.md`](https://github.com/facebookresearch/balance/blob/main/docs/architecture/architecture_0_23_0.md)
for the design rationale.

## Breaking Changes

- **`predicted_outcome_columns` is renamed to `outcomes_hat_columns`** — the
  parameter on `Sample.from_frame` / `SampleFrame.from_frame` /
  `SampleFrame._create` and the `SampleFrame.predicted_outcome_columns` property
  (internal `_column_roles` key `"predicted"` → `"outcomes_hat"`). Removed
  outright with no alias.
  **Migration:** rename the argument if you passed it explicitly. Nothing else is
  needed, and no deprecation cycle was run, because the role was reserved
  scaffolding added in 0.19.0 that was never populated or consumed.

## New Features

- **`outcomes_hat` (Ŷ) is now a first-class column role** with the same accessor
  and view machinery as covariates, weights, and outcomes:
  `add_outcomes_hat_column()`, `df_outcomes_hat`, `outcomes_hat_columns`, a new
  `BalanceDFOutcomesHat` view, and an `outcomes_hat()` factory on `SampleFrame`,
  `BalanceFrame`, and `Sample`. Ŷ columns are excluded from covariates and the
  role is preserved across all frame conversions. Predicted columns follow a
  `<outcome>_hat` convention — other names log a warning (they do not raise), and
  `from_frame` warns when an undeclared `_hat` column would be inferred as a
  covariate.

- **`balance.outcome_models` — pure fit/predict primitives.** New package
  parallel to `weighting_methods/`, mirroring the IPW fit-store-replay
  conventions. `fit_outcome_model()` fits a regressor (continuous outcome) or
  classifier (binary outcome) per outcome column and returns a stored model dict;
  `predict_outcome()` replays the frozen preprocessing on new covariates.
  `model="auto"` picks a `HistGradientBoosting{Regressor,Classifier}` and is
  pluggable (a single estimator, a `{"_discrete", "_continuous"}` type map, or a
  per-column map). Notable constraints: `na_action="drop"` is rejected;
  `sample_weight` must be one-dimensional, finite, and strictly positive;
  categorical handling uses native categoricals on scikit-learn >= 1.4 and falls
  back to one-hot + `StandardScaler` otherwise.

- **`weighted_r2`** — new
  `balance.stats_and_plots.weighted_stats.weighted_r2(y_true, y_pred, w=None)`
  returns the weighted `1 - SS_res / SS_tot`. Unweighted, it matches
  `sklearn.metrics.r2_score`; NaN/inf rows are dropped (mutual-NA handling, like
  the other weighted-stats helpers). It powers the `perf` field of the outcome
  models.

- **Frame-level `fit_outcome_model` / `predict_outcomes` / `fit_predict_outcomes`**
  on `SampleFrame`, `BalanceFrame`, and `Sample` — all keyword-only, with the
  model exposed on a new read-only `outcome_model` property. Behaviour worth
  knowing before you upgrade:
  - The fit is **unweighted by default** (`weighted=False`); pass `weighted=True`
    to use the active weights (`TypeError` if the estimator's `fit` does not
    accept `sample_weight`).
  - `fit_outcome_model()` does **not** persist predictions (like sklearn's `fit`);
    `predict_outcomes()` does. Re-fitting drops stale `<outcome>_hat` columns.
  - On a `BalanceFrame` these delegate to the responder, so the model **survives
    `adjust()`** — closing a gap where it was previously lost — and is preserved
    across `set_target()`. `predict_outcomes(on="target")` **deep-copies the
    target before writing**, so a caller's target is never mutated in place.
  - `keep_only_some_rows_columns` that drops responder rows **invalidates** the
    stored model; a column-only filter keeps it.
  - **`set_fitted_outcome_model(fitted)`** applies an already-fitted model to a
    holdout frame with the same covariate schema (the counterpart to
    `set_fitted_model`). Nothing is re-fit — estimators are shared by identity. It
    raises on schema mismatch or on models fit with non-deterministic
    transformations (`quantize` / `fct_lump`) or `na_action="drop"`.

- **`μ̂_OM` with a bootstrap CI, and `μ̂_DR` via `aipw()`.**
  - `outcomes_hat().mean()` on a target-backed `BalanceFrame` is the g-computation
    estimate. It **raises** (pointing at `predict_outcomes(on="target")`) when a
    model is fit but the target is unpopulated, rather than silently returning the
    responder's in-sample mean.
  - `mean_with_ci()` defaults to **`ci_method="bootstrap"`**, which captures the
    outcome-model uncertainty the analytic interval ignores; it is deterministic
    given `random_seed` and **requires a `BalanceFrame` with a target and a fitted
    model**. On a lone `SampleFrame` or a target-less `Sample` it raises unless you
    pass `ci_method="analytic"`.
  - `BalanceFrame.aipw()` returns the doubly-robust estimate per outcome —
    consistent if *either* model is correct. It requires a fitted outcome model, a
    target, and `adjust()`-calibrated responder weights whose total matches the
    target-weight total within relative tolerance `1e-6`, so call `adjust(...)`
    before `aipw()` and do not rescale its output. It warns when the responder
    weights are constant (`μ̂_DR` reduces to `μ̂_OM`). **Point estimate only** — no
    CI yet; see the TODOs in `balance/outcome_models/aipw.py`.

- **`summary()` reports the estimator trio** when a fitted outcome model and a
  target are both present: an "Outcome estimates" section with `μ̂_IPW` and its
  analytic CI, plus `μ̂_OM` and `μ̂_DR` as point estimates. **With no outcome model
  fit, `summary()` output is unchanged.** Separately,
  `outcomes_hat().summary()` **scopes any doubly-robust claim to the fit weights**
  — a linear learner with an intercept fit with non-uniform weights reports
  `"doubly robust w.r.t. weights <col>"`; everything else reports plain
  `"g-computation (not doubly robust)"`.

- **Diagnostics:** compact model-glance rows for rake and poststratification
  adjustments, covering rake convergence metadata and persisted poststratification
  matching-cell metadata when available.

## Documentation

- New [outcome-model tutorial](https://import-balance.org/docs/tutorials/outcome_model/)
  (`tutorials/balance_outcome_model.ipynb`) — `μ̂_OM` vs `μ̂_IPW`, bootstrap CIs, and
  train/holdout transfer.
- New design doc:
  [architecture_0_23_0.md](https://github.com/facebookresearch/balance/blob/main/docs/architecture/architecture_0_23_0.md).
- Docstring, statistical-method, and notebook examples for the new rake and
  poststratification `model_glance` output.

## Tests

- New outcome-model and AIPW suites (`test_outcome_model.py`, `test_aipw.py`,
  `test_outcome_model_oracle.py`) covering the primitives, the frame-level API,
  the bootstrap CI, and the `μ̂_DR` preconditions.
- R-oracle cross-checks (`test_outcome_model_vs_r.py`, `test_aipw_vs_r.py`)
  validate `μ̂_OM` and `μ̂_DR` against base-R `lm`, mirroring the CBPS-vs-R
  precedent. Fixtures in `balance/datasets/sim_data_{outcome_model,aipw}*.csv`,
  generators in `tests/r_oracles/`.
- Summary-helper regression coverage for rake and poststratification diagnostics.

## Contributors

@talgalili, @neuralsorcerer

# 0.22.0 (2026-07-15)

## Breaking Changes

- **IPW fit metadata renames its training-weight keys.** `ipw(...)["model"]` now
  stores training design weights under the canonical `training_sample_weights` /
  `training_target_weights` keys used by `predict_weights()`; the old
  `fit_sample_weights` / `fit_target_weights` keys are no longer emitted.
  **Migration:** downstream code that reads the model dict directly should switch
  to the `training_*` names.
- **Rake model metadata no longer emits the IPW-style `perf` placeholder** with a
  synthetic NaN deviance-explained value.
  **Migration:** use rake-specific metadata such as `iterations` and `converged`.

## New Features

- `BalanceDFOutcomes.relative_response_rates()` now accepts an explicit `relative_to={"self", "target"}` denominator selector while preserving the existing `target=` API.
- The CLI now exposes IPW `penalty_factor` through `--penalty_factor`, accepting either comma-separated numbers or a JSON list and forwarding the parsed list into `Sample.adjust()`.
- The CLI now validates `--transformations` at parse time, accepting only the supported `default` and `None` command-line modes.
- `rake()` now accepts keyword-only `target_margins` dictionaries so callers with known marginal distributions can fit raking weights without first constructing a row-level target frame.

## Code Quality & Refactoring

- IPW stored fit matrices are copied before being persisted so sample and target
  caches cannot share slice views with the fit-time design matrix. (The
  accompanying `training_*` metadata key rename is listed under Breaking Changes.)
- ASMD input validation now rejects duplicate DataFrame column labels before
  computing statistics, making direct `asmd(...)` calls match the unique-column
  invariant enforced by SampleFrame construction.
- `find_items_index_in_list(...)` now precomputes first-position lookups instead
  of rebuilding membership sets and rescanning the source list for every item.
- Rake `predict_weights()` replay code is split into focused validation, transformation, NA-handling, cell-mapping, target-total, and index-restoration helpers while preserving existing replay and transfer behavior.
- Rake, poststratify, and IPW now share a single NA-policy helper for fit-time `na_action` handling, keeping drop/add-indicator semantics consistent across weighting methods.
- Rake now uses the shared weighting-method input validator already used by
  IPW and poststratify, so DataFrame/weight type, length, and index checks are
  reported consistently across all three methods.
- Transfer-scoring guards for rake and poststratify now reject `functools.partial(...)` wrappers around known data-dependent transformation helpers (`quantize` / `fct_lump`), closing a replay-safety gap where partial-wrapped helpers could bypass direct callable checks.
- Rake now uses the shared adjustment warning helper when fit metadata is stored with `transformations="default"`, keeping transfer-scoring guidance centralized with the corresponding replay-safety guard.

## Bug Fixes

- Model-matrix construction now stringifies pandas categorical levels before calling patsy, so interval-backed categoricals get stable dummy-column names and categorical covariates work in ASMD aggregation/regression coverage.
- The CLI now rejects blank path/column values, malformed comma-separated column lists, unsupported adjustment methods (while allowing the core `null` adjustment), and invalid delimiter arguments during argument parsing instead of failing later in execution.

## Tests

- Add regression test for CBPS rank-deficient SVD handling when covariate
  columns are collinear (near-zero singular values filtered during SVD
  preprocessing).
- **Expanded poststratification adjustment coverage**
  - Added `Sample.adjust(method="poststratify")` coverage for the normalized
    direct poststratification example to keep the high-level API aligned with
    the weighting method.
- Add regression coverage that rake metadata without an IPW-style `perf`
  placeholder still works through high-level summary and diagnostics APIs.

# 0.21.0 (2026-06-02)

## Breaking Changes

- **Poststratify models pickled before 0.21.0 cannot be used for transfer
  scoring.** They lack the `transformations_origin` metadata that
  `predict_weights(data=...)` needs to replay cell ratios safely. In-place
  `predict_weights()` continues to work.
  **Migration:** re-fit the model on the current version before transfer scoring.
  See the poststratify entry under New Features for details.

## New Features

- **`balance.stats_and_plots.love_plot.love_plot`, `BalanceDFCovars.love_plot()`,
  and `BalanceDFCovars.plot(dist_type="love_plot")`** — visual
  covariate-imbalance diagnostic in the spirit of R's `cobalt::love.plot`.
  Supports interactive Plotly figures (the new default), static
  seaborn/matplotlib axes (`library="seaborn"`), and LLM-friendly ASCII
  (`library="balance"`). With both series it draws the canonical
  before-vs-after scatter; with only `before`, a single-series scatter with
  optional threshold reference line. The ASCII backend renders both series on
  a shared axis with `o`/`*` markers, wider default `bar_width=50`, and
  direction legends. New options include `line=` (toggle connectors) and
  `order_by={"diff", "before", "after", "alphabetical", "none"}`; the default
  `order_by="diff"` surfaces regressions at the top.
  `BalanceDFCovars.love_plot(metric=...)` dispatches across `metric` ∈
  {`"asmd"` (default), `"kld"`, `"emd"`, `"cvmd"`, `"ks"`}, with the
  threshold default resolving to the cobalt 0.1 cutoff for ASMD only.
  `.plot(dist_type="love_plot", library=...)` (or the `"love"` alias) routes
  covariate views to the same diagnostic.
- **Rake now supports fit-time metadata persistence and `predict_weights()`
  reconstruction.**
  - `rake(..., store_fit_metadata=True)` stores contingency-table artifacts
    and fit-time metadata required to rebuild weights later.
  - `BalanceFrame.fit(method="rake")` enables `store_fit_metadata=True` by
    default so fitted rake models can be reused with
    `BalanceFrame.predict_weights()` without refitting.
  - **In-place replay** (`predict_weights()` with no `data=`) works with any
    transformations, including the rake default `transformations="default"`.
  - **Transfer scoring** (`predict_weights(data=...)`) requires deterministic
    transformations: raises `ValueError` for models fitted with
    `transformations="default"` and for explicit dicts that directly
    reference data-dependent helpers (`quantize`, `fct_lump`). Pass
    deterministic transformations at fit time or re-fit on the scoring data.
- **Poststratify now supports transfer scoring with `predict_weights(data=...)`.**
  `BalanceFrame.fit(method="poststratify", store_fit_metadata=True)` stores
  the transformation origin needed to safely replay fitted cell ratios on a
  new sample/target pair: `predict_weights(data=holdout_bf)` applies stored
  ratios to the holdout sample's design weights and rescales to the holdout
  target's total weight. Same restriction as rake transfer scoring: rejects
  `transformations="default"` and direct `quantize` / `fct_lump` references.
  Pre-0.21.0 pickles lack `transformations_origin` and must be re-fit for
  transfer scoring; in-place `predict_weights()` continues to work.
- **`balance.interop.diff_diff`** — thin adapter to
  [diff-diff](https://github.com/igerber/diff-diff) (`>=3.3.0,<4`) for
  survey-weighted Difference-in-Differences. Provides `to_survey_design()`,
  `to_panel_for_did()`, `fit_did()`, and `as_balance_diagnostic()`. Install
  via `pip install "balance[did]"`. The submodule is lazy-imported, so
  `import balance` still works cleanly when diff-diff isn't installed — the
  import guard rewrites the `ImportError` to point users at the `balance[did]`
  extra. Shared adapter helpers (`active_weight_column`,
  `drop_history_columns`, `validate_row_count`, `attach_balance_provenance`)
  live in `balance/interop/_common.py` and column-name conventions in
  `balance/interop/conventions.py` so a future `balance.interop.svy` adapter
  can reuse them.
- **`balance.stats_and_plots.weights_stats.kish_deff_stats`** — bundled
  Kish-design-effect diagnostic returning a `KishStats(deff, ess, essp)`
  namedtuple. Computes `design_effect` once and derives ESS and ESSP from it,
  avoiding three separate Deff computations when all three are needed.
  `kish_ess(w)` and `kish_essp(w)` are also exposed as ergonomic singletons
  over the existing `design_effect`. `BalanceFrame._design_effect_diagnostics`
  now routes through `kish_deff_stats` so the canonical Kish identities live
  in one place.
- **`BalanceFrame.adjustment_history` records compound adjustment steps.**
  Sequential `adjust()` / `set_fitted_model()` workflows now keep a
  chronological, best-effort read-only copy of each adjustment step while
  preserving `model` as the latest fitted model for backwards compatibility.
  Baseline resets such as `set_as_pre_adjust()` clear the history together
  with the current model.
- **CLI `--formula` now accepts JSON lists for model-matrix formula lists.**
  In addition to a single formula string, CLI users can pass values such as
  `--formula='["age", "gender"]'`, which are parsed and forwarded as
  `list[str]` to IPW/CBPS model-matrix construction. Malformed, empty, or
  non-string JSON lists now fail during argument parsing.

## Bug Fixes

- **Numerical change: `rake()` now correctly incorporates per-row design weights
  in final weights.** Previously, every unit in the same raking cell received the same
  weight `m_fit[c] / m_sample[c]`, ignoring its own design weight. The correct
  formula `w_final_i = w_design_i × m_fit[c] / m_sample[c]` is now applied,
  matching `poststratify` semantics and ensuring weighted marginals recover
  the target distribution when design weights are non-uniform. No-op when
  design weights are uniform (the common case).
- **`rake()` now gracefully handles single-variable adjustments.** When
  `rake(...)` resolves to exactly one adjustment variable, it logs a warning
  and delegates to `poststratify(...)` instead of raising an assertion. This
  preserves passthrough behaviour for transformations, NA handling, trimming
  controls, and fit-metadata persistence while making
  `BalanceFrame.fit(method="rake")` more robust for one-variable inputs. In
  this delegated path, model metadata records `method='poststratify'` while
  returned weights keep the canonical `rake_weight` name.
- **CLI `--num_lambdas` now parses as a positive integer.** Fractional,
  zero, negative, and non-numeric values fail fast during argument parsing
  instead of being accepted after coercion/truncation or failing later
  during IPW adjustment.
- **Validation-path cleanup in `asmd`, `poststratify`, and `rake`** removes
  redundant/unreachable branches with no behavior loss:
  - `asmd(...)` uses a single authoritative invalid-`std_type` error path
    (`Unknown std_type ...`).
  - `poststratify(..., store_fit_metadata=True)` drops an unreachable
    "missing stored training weights" guard, and predict-time ratio-column
    collisions now use deterministic suffix-based naming (`_cell_ratio`,
    `_cell_ratio_tmp`, `_cell_ratio_tmp2`, ...).
  - `rake._predict_weights_from_model(...)` uses already-validated fit-time
    target weights directly for non-transfer replay.
- **Security: `ws` updated from 8.20.0 to 8.20.1** in website dependencies.
  Fixes CVE-2026-45736 (GHSA-58qx-3vcg-4xpx): uninitialized memory disclosure
  in `websocket.close()` when a `TypedArray` is passed as the reason argument.

## Documentation

- **README cross-link to diff-diff.** New "Design-based inference" parent
  section in
  [README.md](https://github.com/facebookresearch/balance/blob/main/README.md)
  introduces the diff-diff integration above the API tour with a canonical
  `Sample.from_frame` → `set_target` → `adjust` → `fit_did` snippet. The
  Docusaurus tutorials index and the website landing page
  (`HomepageFeatures.js`) gain matching cross-references;
  `.github/copilot-instructions.md` gets a new review-checklist bullet for
  changes that touch `balance/interop/diff_diff.py`.
- **Survey-weighted DiD tutorial.** New
  `tutorials/balance_diff_diff_brfss.ipynb` walks through a BRFSS-style
  staggered-adoption smoking-ban DiD use case end-to-end: load synthetic
  survey microdata via `dd.generate_survey_did_data`, reweight to ACS
  demographic marginals via `balance.ipw`, aggregate to a state-quarter panel
  via `to_panel_for_did`, fit Callaway-Sant'Anna doubly-robust DiD via
  `fit_did`, run HonestDiD sensitivity, build a combined diagnostic via
  `as_balance_diagnostic`, and contrast with the unweighted estimate.
  Self-contained and deterministic — CI re-executes via nbconvert. Committed
  with cleared outputs; `deploy-website.yml` re-runs and bakes outputs into
  the rendered Docusaurus pages.

## Code Quality & Refactoring

- **All-zero weight inputs to `_check_weights_series_are_valid` now emit a
  `UserWarning`** (when `require_positive=False`, the default). Previously,
  weighted statistics over an all-zero weight vector silently produced `NaN` /
  `inf` (`sum(w*x)/sum(w) = 0/0`). Callers that already passed
  `require_positive=True` (e.g. `design_effect`, `nonparametric_skew`,
  `prop_above_and_below`, `weighted_median_breakdown_point`) keep their
  `ValueError` behaviour. This affects internal callers like
  `descriptive_stats` → `asmd`, which previously masked the failure mode.
- Removed the scheduled migration `FutureWarning`s from `SampleFrame.weight_column`,
  `SampleFrame.id_column`, and `BalanceFrame.id_column`; the accessors continue to return
  column names, while `weight_series` and `id_series` return data.
- Diagnostics construction now wires `adjustment_failure` metadata from model
  outputs when available (instead of hardcoding success), and supports an
  optional `adjustment_failure_reason` diagnostics row for richer failure
  reporting in downstream tooling.
- Plotly distribution plotting now gracefully handles missing notebook mime
  rendering dependencies (`nbformat`) by skipping the interactive plot with a
  warning, avoiding runtime crashes in non-notebook/test environments.

## Tests

- Expanded targeted test coverage for predict-time metadata validation,
  replay/transfer edge cases, and error/warning paths in
  `weighted_comparisons_stats`, `poststratify`, and `rake`.
- **CI matrix entry for diff-diff integration.** The `Build and Test` workflow
  exercises `tests/test_interop_diff_diff.py` on Python 3.12 against both the
  minimum pin (`==3.3.0`) and the resolved-latest within `>=3.3.0,<4`, via
  new `extras` and `diff-diff-pin` matrix axes restricted to `ubuntu-latest`.
  The bare-import-balance matrix (no `[did]` extra) continues to cover Python
  3.9–3.14 across `ubuntu-latest` / `macos-latest` / `windows-latest`. A new
  `notebook-ci.yml` workflow nbconvert-executes the BRFSS tutorial on every
  PR touching `tutorials/**.ipynb` or `balance/interop/**.py`. A new
  `diff-diff-canary.yml` workflow runs weekly against the latest diff-diff
  release from PyPI and opens (or updates) a GitHub issue tagged
  `diff-diff-incompatibility` on failure. The `coverage.yml` workflow installs
  with the `[did]` extra so the new tests run under coverage. Internal Buck
  test-matrix targets (`:balance_tests_pss2`, `:balance_tests_pss3`) gain a
  direct `fbsource//third-party/pypi/diff-diff:diff-diff` dep.

# 0.20.0 (2026-04-26)

## Breaking Changes

- **`id_column` now returns the column name (`str`)** on `SampleFrame`,
  `BalanceFrame`, and `Sample`. Previously it returned ID *data*
  (`pd.Series`), which was inconsistent with `weight_column` (which returned
  a name after 0.19.0). Use `id_series` for ID data, `weight_series` for
  weight data. The accessor naming convention is now consistent:
  - `*_column` → column name (`str`): `id_column`, `weight_column`
  - `*_series` → column data (`pd.Series`): `id_series`, `weight_series`
  - `df_*` → DataFrame: `df_covars`, `df_weights`, `df_outcomes`

  Both `id_column` and `weight_column` emit `FutureWarning`s pointing at the
  new data-returning accessors; warnings will be removed after 2026-06-01.
  The `BalanceDFSource` protocol was updated accordingly (`id_column` →
  `id_series`); custom implementations must rename this property.

- **Unknown kwargs to `poststratify(...)` now raise `TypeError`** instead of
  being silently ignored, to catch typos. `store_fit_metadata` must be a
  boolean.

## New Features

- **Added sklearn-style `fit` / `predict_weights` workflow on `BalanceFrame`**
  - New entry points `BalanceFrame.fit(...)`, `design_matrix(on=..., data=...)`,
    `predict_proba(on=..., output=..., data=...)`, and `predict_weights(data=...)`
    enable training a weighting model on one BalanceFrame and applying it to new
    data via `data=...` for one-liner holdout scoring
    (`fitted.predict_weights(data=holdout_bf)`).
  - Supports IPW, CBPS, and poststratify methods. Each stores the fit-time
    metadata needed to reconstruct weights (training design weights, trimming
    options, CBPS coefficients, poststratify cell-ratio tables, NA handling).
  - `BalanceFrame.set_fitted_model(fitted)` applies a fitted model from one
    BalanceFrame to another for holdout scoring workflows.

- **Added formula support in `poststratify`**
  - `poststratify(...)` and `BalanceFrame.adjust(method="poststratify", ...)`
    now accept `formula=` (string or list) as an alternative to `variables=`.
  - Only interaction-style operators are supported: `:` (interaction),
    `.` (all common columns), `-` (exclude), and optional leading `~`.
    Additive `+` and `*` are explicitly rejected because post-stratification
    defines cells by the *joint* distribution — `a + b`, `a * b`, and `a:b`
    would all produce identical cells, and rejecting `+`/`*` prevents users
    from silently writing what looks like a main-effects model.
  - Strict formula validation: empty/non-string entries, unknown variables,
    transformed terms, and passing both `variables` and `formula` all raise
    explicit `ValueError`. Note: raking operates on *marginals*, so `+`/`*`
    will be meaningful when raking gains its own `formula=` argument.

- **Added `BalanceFrame.set_as_pre_adjust()`** to lock in the current
  responder state as the new pre-adjust baseline. Supports `inplace=False`
  (default, immutable) and `inplace=True`. Clears the adjustment model and
  unadjusted link since the object is no longer considered adjusted.


## Code Quality & Refactoring

- **Safer target replacement on adjusted objects** — `BalanceFrame.set_target(...)`
  now warns when replacing the target on an adjusted object in-place, since
  this resets responder weights to pre-adjust values and drops the current
  adjustment result.

- **Modernized weight dtype checks for pandas 3.0 compatibility** —
  `SampleFrame.set_weights()` paths now use explicit exact-`float64` checks
  instead of deprecated float-dtype helpers, and always coerce assigned
  weights to exact `float64`.

- **Cleaned up legacy Python 2 `__future__` compatibility imports in
  weighting methods** — replaced obsolete imports with
  `from __future__ import annotations` in `adjust_null`, `cbps`,
  `poststratify`, and `rake`. Note: with this future import enabled,
  runtime annotation introspection changes (`__annotations__` become
  postponed/stringized).

## Tests

- Added coverage for the new fit/predict_weights workflow (IPW, CBPS,
  poststratify), pickle/deepcopy roundtrips of fitted BalanceFrames,
  raw-covariate fit-matrix persistence (`use_model_matrix=False`),
  near-separation stability, empty-input validation, formula parsing edge
  cases (interaction syntax, dot expansion, explicit `~` formulas,
  validation failures), `set_as_pre_adjust()` behavior (copy / in-place /
  inherited-view sync), target-replacement warning emission, weight-column
  casting when active weight dtype is non-float/float32, and chained
  IPW→poststratify adjustment behavior.

# 0.19.0 (2026-04-06)

## Highlights

This is a major architecture release. balance now has two new foundational
classes — **`SampleFrame`** and **`BalanceFrame`** — that cleanly separate data
representation from adjustment logic. The existing `Sample` API is **fully backward
compatible**; `Sample` now inherits from both new classes
(`Sample → BalanceFrame → SampleFrame`) and all existing code continues to work
unchanged. The new classes can also be used directly for a more explicit,
composable workflow — see the new tutorial notebook for a complete walkthrough.

For full technical details — including ASCII diagrams of the class hierarchy,
internal structure, column classification, object lifecycle, linked-samples
expansion, data flow, and the `Sample.__new__` guard — see
[`docs/architecture/architecture_0_19_0.md`](https://github.com/facebookresearch/balance/blob/main/docs/architecture/architecture_0_19_0.md).

## Breaking Changes

- **Removed `Sample.design_effect()`** — use `sample.weights().design_effect()` instead.
  Deprecated since 0.18.0.
- **Removed `Sample.design_effect_prop()`** — use `sample.weights().design_effect_prop()` instead.
  Deprecated since 0.18.0.
- **Removed `Sample.plot_weight_density()`** — use `sample.weights().plot()` instead.
  Deprecated since 0.18.0.
- **Removed `Sample.covar_means()`** — use `sample.covars().mean()` instead
  (with `.rename(index={'self': 'adjusted'}).reindex(['unadjusted', 'adjusted', 'target']).T` for the same format).
  Deprecated since 0.18.0.
- **Removed `Sample.outcome_sd_prop()`** — use `sample.outcomes().outcome_sd_prop()` instead.
  Deprecated since 0.18.0.
- **Removed `Sample.outcome_variance_ratio()`** — use `sample.outcomes().outcome_variance_ratio()` instead.
  Deprecated since 0.18.0.

## New Features

- **Added `SampleFrame` — DataFrame container with explicit column-role metadata**
  (`sample_frame.py`). Holds a DataFrame and tracks which columns are covariates,
  weights, outcomes, predicted outcomes, and ignored.
  - Factory methods: `from_frame()` (with explicit `covar_columns` parameter
    and auto-detection of id/weight columns) and `from_csv()`.
  - DataFrame view properties: `df_covars`, `df_outcomes`, `df_weights`,
    `df_ignored`, `id_series`, `weight_series`.
  - Column-role list properties: `covar_columns`, `weight_columns_all`,
    `outcome_columns`, `predicted_outcome_columns`, `ignored_columns`.
  - Weight management: `add_weight_column()`, `set_active_weight()`,
    `rename_weight_column()`, `set_weight_metadata()` / `weight_metadata()` for
    provenance tracking.
  - Comprehensive input validation (null/negative/non-numeric weights, null IDs,
    duplicate IDs, overlapping column roles).
  - See
    [`docs/architecture/architecture_0_19_0.md`](https://github.com/facebookresearch/balance/blob/main/docs/architecture/architecture_0_19_0.md)
    for column classification rules, auto-detection logic, and internal structure.

- **Added `BalanceFrame` — adjustment orchestrator for survey weighting**
  (`balance_frame.py`). Pairs a responder `SampleFrame` with a target `SampleFrame`
  for reweighting.
  - Public constructor: `BalanceFrame(sample=..., target=...)`. Target is optional —
    `BalanceFrame(sample=sf)` creates a target-less instance.
  - Core API: `set_target()`, `adjust()`, `covars()` / `weights()` / `outcomes()`
    (BalanceDF views), `summary()`, `diagnostics()`.
  - `adjust(method="ipw")` returns a **new** BalanceFrame (immutable pattern) with
    adjusted weights. Supports `"ipw"`, `"cbps"`, `"rake"`, `"poststratify"`,
    `"null"`, and custom callables.
  - Convenience properties: `df` (responder-only DataFrame, mirrors `Sample.df`),
    `df_all` (combined responder + target + unadjusted with `"source"` column),
    `has_target`, `is_adjusted`, `model`.
  - Covariate overlap validation at construction and `set_target()`.
  - `to_csv()`, `to_download()`, `keep_only_some_rows_columns()` for export
    and filtering.
  - See
    [`docs/architecture/architecture_0_19_0.md`](https://github.com/facebookresearch/balance/blob/main/docs/architecture/architecture_0_19_0.md)
    for property delegation, adjustment flow, and linked-samples expansion.

- **Compound/sequential adjustments** — `adjust()` can now be called multiple
  times on the same object. Each call uses the current (previously adjusted)
  weights as design weights, compounding adjustments. For example, run IPW first
  to correct broad imbalances, then rake on a specific variable for fine-tuning.
  The active weight column always keeps its original name (e.g., `"weight"`);
  the original unadjusted baseline is always preserved for diagnostics
  (`asmd_improvement()` shows total improvement across all steps). See
  [`docs/architecture/architecture_0_19_0.md`](https://github.com/facebookresearch/balance/blob/main/docs/architecture/architecture_0_19_0.md)
  for the weight history tracking mechanism (`weight_pre_adjust`,
  `weight_adjusted_N` columns).

- **`Sample` refactored to inherit from `SampleFrame` and `BalanceFrame`** —
  `Sample` is now a thin facade (~242 lines) via multiple inheritance
  (`Sample → BalanceFrame → SampleFrame`). All adjustment, diagnostics, and
  data-access logic lives in the base classes. **No public API changes** — all
  existing `Sample` methods continue to work identically.

- **`Sample.is_adjusted` is now a `@property` returning `_CallableBool`** — works
  both as `sample.is_adjusted` (property) and `sample.is_adjusted()` (legacy
  method call). `_CallableBool` also supports arithmetic via `__mul__`/`__rmul__`.

- **Added bidirectional conversion between Sample, SampleFrame, and BalanceFrame**
  - `SampleFrame.from_sample(sample)` / `Sample.to_sample_frame()`: convert a
    Sample to a SampleFrame with proper column-role mapping.
  - `BalanceFrame.from_sample(sample)` / `Sample.to_balance_frame()`: convert a
    Sample (with target) to a BalanceFrame, preserving adjustment state.
  - `BalanceFrame.to_sample()`: convert a BalanceFrame back to a Sample.

- **Added formula support to `Sample.covars()` for downstream diagnostics**
  - `Sample.covars()` now accepts a `formula` argument and stores it on the
    returned `BalanceDFCovars` object.
  - `BalanceDFCovars.kld()` now honors formula-driven model matrices (including
    interactions such as `"age_group * gender"`) when a formula is provided via
    `covars(formula=...)`.
  - Formula settings are now propagated to linked covariate views (`target`,
    `unadjusted`) so comparative diagnostics run on consistent design matrices.

## Code Quality & Refactoring

- **Defined `BalanceDFSource` protocol and decoupled `BalanceDF` from `Sample`**
  — Added `BalanceDFSource` runtime-checkable protocol that both `Sample` and
  `SampleFrame` satisfy, enabling `BalanceDF` to work with either. Removed the
  hard `from balance.sample_class import Sample` import from `balancedf_class.py`.
  See [`docs/architecture/architecture_0_19_0.md`](https://github.com/facebookresearch/balance/blob/main/docs/architecture/architecture_0_19_0.md)
  for protocol members and satisfaction diagram.

- **Extracted `_build_summary()` and `_build_diagnostics()` into `summary_utils.py`**
  — Standalone functions accepting plain DataFrames/Series, enabling code reuse
  across `Sample` and `BalanceFrame` without circular imports.

- **`BalanceDF.__init__()`: added optional `links` parameter** for explicit link
  injection, allowing BalanceDF to work with sources that do not carry mutable
  `_links` (e.g. `SampleFrame`).

- **Typing modernization** — `Dict` → `dict`, `Tuple` → `tuple`, `List` → `list`
  in annotations. `cast()` replaced with `_assert_type()` where applicable.
  Internal naming standardized across `BalanceDF` helpers (snake_case convention).

## Tutorials

- Added `balance_quickstart_new_api.ipynb` — end-to-end tutorial demonstrating the
  new SampleFrame/BalanceFrame API. Mirrors the original `balance_quickstart.ipynb`
  step-by-step but uses only the new classes (no `Sample`). Covers: loading data,
  creating SampleFrames, building a BalanceFrame, adjusting (IPW + CBPS), inspecting
  diagnostics (summary, ASMD, covariate means, design effect), visualization
  (plotly, seaborn KDE, ASCII plots), outcome analysis, transformations, compound
  adjustments, filtering rows/columns, and exporting to CSV.

## Documentation

- **Added `ARCHITECTURE.md`** — new top-level architecture document covering the class hierarchy,
  5-step workflow, key classes, weighting methods, supporting modules, and file layout.
  `CLAUDE.md` now links to this file instead of duplicating architecture content.
- **Added `docs/architecture/architecture_0_19_0.md`** — detailed technical record of the 0.19.0
  architecture with ASCII diagrams covering: class hierarchy before/after, SampleFrame internals,
  BalanceFrame internal structure, object lifecycle state transitions, BalanceDF linked-samples
  expansion, BalanceDFSource protocol, BalanceDF class hierarchy, data flow, _links graph, and
  Sample.__new__ guard.
- **Updated `README.md`** — added "Developer and AI assistant resources" section linking to
  `ARCHITECTURE.md` and `CLAUDE.md`.

## LLM/GenAI

- **Updated `CLAUDE.md` project context files** for Claude Code users, covering architecture,
  build/test instructions (Meta and open-source), code conventions, and pre-submit checklist.
- **Updated `.github/copilot-instructions.md`** review checklist to add missing conventions
  (MIT license header, `from __future__ import annotations`, factory pattern, seed fixing,
  deprecation style).

## Tests

- Added comprehensive test suites for the new classes:
  - `test_balance_frame.py`: ~120 tests covering construction, adjustment (all
    methods), covars/weights/outcomes integration, summary/diagnostics, analytics,
    df/export/filter, missing data, end-to-end equivalence with Sample API,
    conversion from/to Sample.
  - `test_sample_frame.py`: protocol conformance, weight/id/covar/outcome access,
    set_weights, BalanceDF construction, Sample-to-SampleFrame conversion.
  - `test_sample.py`: internal SampleFrame backing, `_CallableBool`, conversion
    methods, `is_adjusted` property/callable.
  - `test_balancedf.py`: `BalanceDFSource` protocol conformance, mock sources,
    regression tests for existing Sample API.
  - `test_sample_diagnostics_helper.py`: verifies `_build_summary()` and
    `_build_diagnostics()` produce identical output to `Sample` methods.

# 0.18.0 (2026-03-24)

## New Features

- **Implemented `r_indicator()` with validated sample-variance formula**
  - Added a public `r_indicator(sample_p, target_p)` implementation in
    `weighted_comparisons_stats` using the documented Eq. 2.2.2 formulation
    over concatenated propensity vectors and explicit input-size validation.
  - Added validation for non-finite and out-of-range propensity values,
    and expanded unit coverage for formula correctness and edge cases.
  - Added `BalanceDFWeights.r_indicator()` as a convenience wrapper, so
    `sample.weights().r_indicator()` computes the r-indicator directly.

## Deprecations

- **`Sample.design_effect()` is deprecated** — use `sample.weights().design_effect()` instead.
  The method already exists on `BalanceDFWeights`; the `Sample` method now emits a
  `DeprecationWarning` and delegates. Will be removed in balance 0.19.0.
- **`Sample.design_effect_prop()` is deprecated** — use `sample.weights().design_effect_prop()` instead.
  New method added to `BalanceDFWeights`. Will be removed in balance 0.19.0.
- **`Sample.plot_weight_density()` is deprecated** — use `sample.weights().plot()` instead.
  Will be removed in balance 0.19.0.
- **`Sample.covar_means()` is deprecated** — use `sample.covars().mean()` instead
  (with `.rename(index={'self': 'adjusted'}).reindex([...]).T` for the same format).
  Will be removed in balance 0.19.0.
- **`Sample.outcome_sd_prop()` is deprecated** — use `sample.outcomes().outcome_sd_prop()` instead.
  New method added to `BalanceDFOutcomes`. Will be removed in balance 0.19.0.
- **`Sample.outcome_variance_ratio()` is deprecated** — use `sample.outcomes().outcome_variance_ratio()` instead.
  New method added to `BalanceDFOutcomes`. Will be removed in balance 0.19.0.

## LLM/GenAI

- **Added `CLAUDE.md` project context files** for Claude Code users, covering architecture,
  build/test instructions (Meta and open-source), code conventions, and pre-submit checklist.
- **Added `.github/copilot-instructions.md`** review checklist.

## Bug Fixes

- **`prepare_marginal_dist_for_raking` / `_realize_dicts_of_proportions`: fixed memory explosion from LCM expansion**
  - When proportions had high decimal precision or many covariates were passed,
    the LCM of the individual per-variable array lengths could reach tens of
    millions (or more), causing OOM crashes.
  - Both functions now accept a `max_length` parameter (default `10000`). When
    the natural LCM exceeds `max_length`, the output is capped at `max_length`
    rows and counts are allocated via the **Hare-Niemeyer (largest remainder)**
    method, which guarantees the total stays exactly `max_length` with minimal
    rounding error per category.
  - A warning is logged whenever the cap is applied.
  - A new internal helper `_hare_niemeyer_allocation` implements the allocation logic.

# 0.17.0 (2026-03-17)

## Breaking Changes

- **CLI: unmentioned columns now go to `ignore_columns` instead of `outcome_columns`**
  - Previously, when `--outcome_columns` was not explicitly set, all columns that
    were not the id, weight, or a covariate were automatically classified as
    outcome columns. Now those columns are placed into `ignore_columns` instead.
  - Columns that are explicitly mentioned — the id column, weight column,
    covariate columns, and outcome columns — are **not** ignored.

## New Features

- **ASCII comparative histogram and plot improvements**
  - Added `ascii_comparative_hist` for comparing multiple distributions against a
    baseline using inline visual indicators (`█`, `▒`, `▐`, `░`).
  - Comparative ASCII plots now order datasets as population → adjusted → sample.
  - `ascii_plot_dist` accepts a new `comparative` keyword (default `True`) to
    toggle between comparative and grouped-bar histograms for numeric variables.

## Code Quality & Refactoring

- **Moved dataset loading implementations out of `balance.datasets.__init__`**
  - Refactored `load_sim_data`, `load_cbps_data`, and `load_data` into
    `balance.datasets.loading_data` and re-exported them from
    `balance.datasets` to preserve the public API while keeping module
    responsibilities focused.

## Documentation

- **ASCII plot documentation and tutorial examples**
  - Added rendered text-plot examples to ASCII plot docstrings and documented
    `library="balance"` support. Updated `balance_quickstart.ipynb` with
    adjusted vs unadjusted ASCII plot examples.
- **Improved `keep_columns` documentation**
  - Updated docstrings for `has_keep_columns()`, `keep_columns()`, and the
    `--keep_columns` argument to clarify that keep columns control which columns
    appear in the final output CSV. Keep columns that are not id, weight,
    covariate, or outcome columns will be placed into ``ignore_columns`` during
    processing but are still retained and available in the output.
- **Clarified `_prepare_input_model_matrix` argument docs**
  - Updated docstrings in `balance.utils.model_matrix` with
    explicit descriptions for `sample`, `target`, `variables`, and `add_na`
    behavior when preparing model-matrix inputs.

## Bug Fixes

- **Weight diagnostics now consistently accept DataFrame inputs**
  - `design_effect`, `nonparametric_skew`, `prop_above_and_below`, and
    `weighted_median_breakdown_point` now explicitly normalize DataFrame inputs
    to their first column before computation, matching validation behavior and
    returning scalar/Series outputs consistently.
- **Model-matrix robustness improvements**
  - `_make_df_column_names_unique()` now avoids suffix collisions when columns
    like `a`, `a_1`, and repeated `a` names appear together, renaming
    duplicates deterministically to prevent downstream clashes.
  - `_prepare_input_model_matrix()` now raises a deterministic `ValueError`
    when the input sample has zero rows, instead of relying on an assertion.
- **Stabilized `prop_above_and_below()` return paths**
  - `prop_above_and_below()` now builds concatenated outputs only from present
    Series objects and returns `None` when both `below` and `above` are `None`,
    avoiding ambiguous concat inputs while preserving existing behavior for valid
    threshold sets.
- **Validated and normalized comma-separated CLI column arguments**
  - CLI column-list arguments now trim surrounding whitespace and reject empty
    entries (for example, `"id,,weight"`) with clear `ValueError` messages,
    preventing malformed column specifications from silently propagating.
  - Applied to `--covariate_columns`, `--covariate_columns_for_diagnostics`,
    `--batch_columns`, `--keep_columns`, and `--outcome_columns` parsing.

## Tests

- **Added end-to-end adjustment test with ASCII plot output and expanded ASCII plot edge-case coverage**
  - `TestAsciiPlotsAdjustmentEndToEnd` runs the full adjustment pipeline and
    asserts exact expected ASCII output. Added tests for `ascii_plot_dist` with
    `comparative=False` and mixed categorical+numeric routing.
- **Expanded warning coverage for `Sample.from_frame()` ID inference**
  - Added assertions that validate all three expected warnings are emitted when inferring an `id` column and default weights, including ID guessing, ID string casting, and automatic weight creation.
- **Expanded IPW helper and diagnostics test coverage**
  - Added tests for `link_transform()` and `calc_dev()` to validate behavior
    for extreme probabilities and finite 10-fold deviance summaries.
  - Refactored diagnostics tests to use a shared IPW setup helper, added
    edge-case assertions for solver/penalty values, NaN coercion of non-scalar
    inputs, and now assert labels match fitted model parameters.
- **Expanded `prop_above_and_below()` edge-case coverage**
  - Added focused tests for empty threshold iterables, mixed `None` threshold groups in dict mode, and explicit all-`None` threshold handling across return formats.
- **Added unit coverage for CLI I/O and empty-batch handling**
  - Added focused tests for `BalanceCLI.process_batch()` empty-sample failure payloads, `load_and_check_input()` CSV loading paths, and `write_outputs()` delimiter-aware output writing for both adjusted and diagnostics files.

# 0.16.0 (2026-02-09)

## Breaking Changes

- **Require positive weights for weight diagnostics that normalize or aggregate**
  - `design_effect`, `nonparametric_skew`, `prop_above_and_below`, and
    `weighted_median_breakdown_point` now raise a `ValueError` when all weights
    are zero.
  - **Migration:** ensure your weights include at least one positive value
    before calling these diagnostics, or catch the `ValueError` if all-zero
    weights are possible in your workflow.

## New Features

- **Outcome weight impact diagnostics**
  - Added paired outcome-weight impact tests (`y*w0` vs `y*w1`) with confidence intervals.
  - Exposed in `BalanceDFOutcomes`, `Sample.diagnostics()`, and the CLI via
    `--weights_impact_on_outcome_method`.
- **Pandas 3 support**
  - Updated compatibility and tests for pandas 3.x
- **Categorical distribution metrics without one-hot encoding**
  - KLD/EMD/CVMD/KS on `BalanceDF.covars()` now operate on raw categorical variables
    (with NA indicators) instead of one-hot encoded columns.
- **Misc**
  - **Raw-covariate adjustment for custom models**
    - `Sample.adjust()` now supports fitting models on raw covariates (without a model matrix)
      for IPW via `use_model_matrix=False`. String, object, and boolean columns are converted
      to pandas `Categorical` dtype, allowing sklearn estimators with native categorical
      support (e.g., `HistGradientBoostingClassifier` with `categorical_features="from_dtype"`)
      to handle them correctly. Requires scikit-learn >= 1.4 when categorical columns are
      present.
  - **Validate weights include positive values**
    - Added a guard in weight diagnostics to error when all weights are zero.
  - **Support configurable ID column candidates**
    - `Sample.from_frame()` and `guess_id_column()` now accept candidate ID column names
      when auto-detecting the ID column.
  - **Formula support for BalanceDF model matrices**
    - `BalanceDF.model_matrix()` now accepts a `formula` argument to build
      custom model matrices without precomputing them manually.


## Bug Fixes

- **Removed deprecated setup build**
  - Replaced deprecated `setup.py` with `pyproject.toml` build in CI to avoid build failure.
- **Hardened ID column candidate validation**
  - `guess_id_column()` now ignores duplicate candidate names and validates that candidates are non-empty strings.
- **Hardened pandas 3 compatibility paths**
  - Updated string/NA handling and discrete checks for pandas 3 dtypes, and refreshed tests to accept string-backed dtypes.

## Packaging & Tests

- **Pandas 3.x compatibility**
  - Expanded the pandas dependency range to allow pandas 3.x releases.
- **Direct util imports in tests**
  - Refactored util test modules to import helpers directly from their modules instead of via `balance_util`.

# 0.15.0 (2026-01-20)

## Breaking Changes

- **Numerical change: `poststratify()` now treats missing values as their own
  category by default**, filling poststratification variables with `"__NaN__"`.
  Previously their treatment depended on pandas `groupby` / `merge` defaults.
  **Migration:** pass `na_action="drop"` to approximate the legacy behaviour. See
  the poststratify entry under New Features.
- **Numerical change: `model_matrix(add_na=False)` now actually drops rows
  containing NA**, where it previously only logged a warning. Code relying on the
  old behaviour may see fewer rows.
  **Migration:** handle missingness explicitly or pass `add_na=True`. See the
  entry under Bug Fixes.

## New Features

- **Added EMD/CVMD/KS distribution diagnostics**
  - `BalanceDF` now exposes Earth Mover's Distance (EMD), Cramér-von Mises distance (CVMD), and Kolmogorov-Smirnov (KS) statistics for comparing adjusted samples to targets.
  - These diagnostics support weighted or unweighted comparisons, apply discrete/continuous formulations, and respect `aggregate_by_main_covar` for one-hot categorical aggregation.
- **Exposed outcome columns selection in the CLI**
  - Added `--outcome_columns` to choose which columns are treated as outcomes
    instead of defaulting to all non-id/weight/covariate columns. Remaining columns are moved to `ignored_columns`.
- **Improved missing data handling in `poststratify()`**
  - `poststratify()` now accepts `na_action` to either drop rows with missing
    values or treat missing values as their own category during weighting.
  - **Default change** (listed under Breaking Changes): the default behavior now
    fills missing values in
    poststratification variables with `"__NaN__"` and treats this as a distinct
    category during weighting. Previously, missing values were not handled
    explicitly, and their treatment depended on pandas `groupby` and `merge`
    defaults. To approximate the legacy behavior where missing values do not
    form their own category, pass `na_action="drop"` explicitly.
- **Added formula support for `descriptive_stats` model matrices**
  - `descriptive_stats()` now accepts a `formula` argument that is always
    applied to the data (including numeric-only frames), letting callers
    control which terms and dummy variables are included in summary statistics.

## Documentation

- **Documented the balance CLI**
  - Added full API docstrings for `balance.cli` and a new CLI tutorial notebook.
- **Created Balance CLI tutorial**
  - Added CLI command echoing, a `load_data()` example, and richer diagnostics exploration with metric/variable listings and a browsable diagnostics table. https://import-balance.org/docs/tutorials/balance_cli_tutorial/
- **Synchronized docstring examples with test cases**
  - Updated user-facing docstrings so the documented examples mirror tested inputs
    and outputs.

## Code Quality & Refactoring

- **Added warning when the sample size of 'target' is much larger than 'sample' sample size**
  - `Sample.adjust()` now warns when the target exceeds 100k rows and is at
    least 10x larger than the sample, highlighting that uncertainty is
    dominated by the sample (akin to a one-sample comparison).
- **Split util helpers into focused modules**
  - Broke `balance.util` into `balance.utils` submodules for easier navigation.

## Bug Fixes

- **Updated `Sample.__str__()` to format weight diagnostics like `Sample.summary()`**
  - Weight diagnostics (design effect, effective sample size proportion, effective sample size)
    are now displayed on separate lines instead of comma-separated on one line.
  - Replaced "eff." abbreviations with full "effective" word for better readability.
  - Improves consistency with `Sample.summary()` output format.
- **Numerically stable CBPS probabilities**
  - The CBPS helper now uses a stable logistic transform to avoid exponential
    overflow warnings during probability computation in constraint checks.
- **Silenced pandas observed default warning**
  - Explicitly sets `observed=False` in weighted categorical KLD calculations
    to retain current behavior and avoid future pandas default changes.
- **Fixed `plot_qq_categorical` to respect the `weighted` parameter for target data**
  - Previously, the target weights were always applied regardless of the
    `weighted=False` setting, causing inconsistent behavior between sample
    and target proportions in categorical QQ plots.
- **Restored CBPS tutorial plots**
  - Re-enabled scatter plots in the CBPS comparison tutorial notebook while
    avoiding GitHub Pages rendering errors and pandas colormap warnings. https://import-balance.org/docs/tutorials/comparing_cbps_in_r_vs_python_using_sim_data/
- **Clearer validation errors in adjustment helpers**
  - `trim_weights()` now accepts list/tuple inputs and reports invalid types explicitly.
  - `apply_transformations()` raises clearer errors for invalid inputs and empty transformations.
- **Fixed `model_matrix` to drop NA rows when requested**
  - `model_matrix(add_na=False)` now actually drops rows containing NA values while preserving categorical levels, matching the documented behavior.
  - Previously, `add_na=False` only logged a warning without dropping rows; code relying on the old behavior may now see fewer rows and should either handle missingness explicitly or use `add_na=True`.

## Tests

- **Aligned formatting toolchain between Meta internal and GitHub CI**
  - Added `["fbcode/core_stats/balance"]` override to Meta's internal `tools/lint/pyfmt/config.toml` to use `formatter = "black"` and `sorter = "usort"`.
  - This ensures both internal (`pyfmt`/`arc lint`) and external (GitHub Actions) environments use the same Black 25.1.0 formatter, eliminating formatting drift.
  - Updated CI workflow, pre-commit config, and `requirements-fmt.txt` to use `black==25.1.0`.
- **Added Pyre type checking to GitHub Actions** via `.pyre_configuration.external` and a new `pyre` job in the workflow. Tests are excluded due to external typeshed stub differences; library code is fully type-checked.
- **Added test coverage workflow and badge to README** via `.github/workflows/coverage.yml`. The workflow collects coverage using pytest-cov, generates HTML and XML reports, uploads them as artifacts, and displays coverage metrics. A coverage badge is now shown in README.md alongside other workflow badges.
- **Improved test coverage for edge cases and error handling paths**
  - Added targeted tests for previously uncovered code paths across the library, addressing edge cases including empty inputs, verbose logging, error handling for invalid parameters, and boundary conditions in weighting methods (IPW, CBPS, rake).
  - Tests exercise defensive code paths that handle empty DataFrames, NaN convergence values, invalid model types, and non-convergence warnings.
- **Split test_util.py into focused test modules**
  - Split the large `test_util.py` file (2325 lines) into 5 modular test files that mirror the `balance/utils/` structure:
    - `test_util_data_transformation.py` - Tests for data transformation utilities
    - `test_util_input_validation.py` - Tests for input validation utilities
    - `test_util_model_matrix.py` - Tests for model matrix utilities
    - `test_util_pandas_utils.py` - Tests for pandas utilities (including high cardinality warnings)
    - `test_util_logging_utils.py` - Tests for logging utilities
  - This improves test organization and makes it easier to locate tests for specific utilities.

## Contributors

@neuralsorcerer, @talgalili

# 0.14.0 (2025-12-14)

## Breaking Changes

- **`Sample.diagnostics()` for IPW now always emits iteration/intercept summaries
  plus hyperparameter settings.**
  **Migration:** code that indexes diagnostics rows positionally, or asserts on an
  exact row count, needs updating. See the entry under Code Quality & Refactoring.
- **Numerical change: percentile-based weight clipping may shift by roughly one
  observation at typical limits**, after `trim_weights()` moved to percentile
  quantiles with explicit clipping bounds for cross-platform consistency.
  **Migration:** none required, but re-check any hard-coded expected weights. See
  the entry under Bug Fixes.

## New Features

- **Enhanced adjusted sample summary output**
  - `Sample.__str__()` now displays adjustment details (method, trimming
    parameters, design effect, effective sample size) when printing adjusted
    samples ([#194](https://github.com/facebookresearch/balance/pull/194),
    [#57](https://github.com/facebookresearch/balance/issues/57)).
- **Richer `Sample.summary()` diagnostics**
  - Adjusted sample summary now groups covariate diagnostics, reports design
    effect alongside ESSP/ESS, and surfaces weighted outcome means when
    available.
- **Warning of high-cardinality categorical features in `.adjust()`**
  - Categorical features where ≥80% of values are unique are flagged before
    weight fitting to help identify problematic columns like user IDs
    ([#195](https://github.com/facebookresearch/balance/pull/195),
    [#65](https://github.com/facebookresearch/balance/issues/65)).
- **Ignored column handling for Sample inputs**
  - `Sample.from_frame` accepts `ignore_columns` for columns that should remain
    on the dataframe but be excluded from covariates and outcome statistics.
    Ignored columns appear in `Sample.df` and can be retrieved via
    `Sample.ignored_columns()`.

## Code Quality & Refactoring

- **Consolidated diagnostics helpers**
  - Added `_concat_metric_val_var()` helper and `balance.util._coerce_scalar`
    for robust diagnostics row construction and scalar-to-float conversion.
  - **Behaviour change** (listed under Breaking Changes): `Sample.diagnostics()`
    for IPW now always emits
    iteration/intercept summaries plus hyperparameter settings.

## Bug Fixes

- **Early validation of null weight inputs**
  - `Sample.from_frame` now raises `ValueError` when weights contain `None`,
    `NaN`, or `pd.NA` values with count and preview of affected rows.
- **Percentile weight trimming across platforms**
  - `trim_weights()` now computes thresholds via percentile quantiles with
    explicit clipping bounds for consistent behavior across Python/NumPy
    versions.
  - **Numerical change** (listed under Breaking Changes): percentile-based
    clipping may shift by roughly one
    observation at typical limits.
- **IPW diagnostics improvements**
  - Fixed `multi_class` reporting, normalized scalar hyperparameters to floats,
    removed deprecated `penalty` argument warnings, and deduplicated metric
    entries for stable counts across sklearn versions.

## Tests

- **Added Windows and macOS CI testing support**
  - Expanded GitHub Actions to run on `ubuntu-latest`, `macos-latest`, and
    `windows-latest` for Python 3.9-3.14.
  - Added `tempfile_path()` context manager for cross-platform temp file
    handling and configured matplotlib Agg backend via `conftest.py`.

## Contributors

@neuralsorcerer, @talgalili, @wesleytlee

# 0.13.0 (2025-12-02)

## New Features

- **Propensity modeling beyond static logistic regression**
  - `.adjust(method='ipw')` now accepts any sklearn classifier via the `model`
    argument, enabling the use of models like random forests and gradient
    boosting while preserving all existing trimming and diagnostic features.
    Dense-only estimators and models without linear coefficients are fully
    supported. Propensity probabilities are stabilized to avoid numerical
    issues.
  - Allow customization of logistic regression by passing a configured
    :class:`~sklearn.linear_model.LogisticRegression` instance through the
    `model` argument. Also, the CLI now accepts
    `--ipw_logistic_regression_kwargs` JSON to build that estimator directly for
    command-line workflows.
- **Covariate diagnostics**
  - Added KL divergence calculations for covariate comparisons (numeric and
    one-hot categorical), exposed via `sample.covars().kld()` alongside
    linked-sample aggregation support.
- **Weighting Methods**
  - `rake()` and `poststratify()` now honour `weight_trimming_mean_ratio` and
    `weight_trimming_percentile`, trimming and renormalising weights through the
    enhanced `trim_weights(..., target_sum_weights=...)` API so the documented
    parameters work as expected
    ([#147](https://github.com/facebookresearch/balance/pull/147)).

## Documentation

- Added comprehensive post-stratification tutorial notebook
  (`balance_quickstart_poststratify.ipynb`)
  ([#141](https://github.com/facebookresearch/balance/pull/141),
  [#142](https://github.com/facebookresearch/balance/pull/142),
  [#143](https://github.com/facebookresearch/balance/pull/143)).
- Expanded poststratify docstring with clear examples and improved statistical
  methods documentation
  ([#141](https://github.com/facebookresearch/balance/pull/141)).
- Added project badges to README for build status, Python version support, and
  release tracking
  ([#145](https://github.com/facebookresearch/balance/pull/145)).
- Added example of using custom logistic regression and custom sklearn
  classifier usage in (`balance_quickstart.ipynb`).
- Shorten the welcome message (for when importing the package).

## Code Quality & Refactoring

- **Raking algorithm refactor**
  - Removed `ipfn` dependency and replaced with a vectorized NumPy
    implementation (`_run_ipf_numpy`) for iterative proportional fitting,
    resulting in significant performance improvements and eliminating external
    dependency ([#135](https://github.com/facebookresearch/balance/pull/135)).

- **IPW method refactoring**
  - Reduced Cyclomatic Complexity Number (CCN) by extracting repeated code
    patterns into reusable helper functions: `_compute_deviance()`,
    `_compute_proportion_deviance()`, `_convert_to_dense_array()`.
  - Removed manual ASMD improvement calculation and now uses existing
    `compute_asmd_improvement()` from `weighted_comparisons_stats.py`

- **Type safety improvements**
  - Migrated 32 Python files from `# pyre-unsafe` to `# pyre-strict` mode,
    covering core modules, statistics, weighting methods, datasets, and test
    files
  - Modernized type hints to PEP 604 syntax (`X | Y` instead of `Union[X, Y]`)
    across 11 files for improved readability and Python 3.10+ alignment
  - Type alias definitions in `typing.py` retain `Union` syntax for Python 3.9
    compatibility
  - Enhanced plotting function type safety with `TypedDict` definitions and
    proper type narrowing
  - Replaced assert-based type narrowing with `_assert_type()` helper for
    better error messages and pyre-strict compliance

- **Renamed Balance**_DF to BalanceDF_\*\*\*\*
  - BalanceCovarsDF to BalanceDFCovars
  - BalanceOutcomesDF to BalanceDFOutcomes
  - BalanceWeightsDF to BalanceDFWeights

## Bug Fixes

- **Utility Functions**
  - Fixed `quantize()` to preserve column ordering and use proper TypeError
    exceptions ([#133](https://github.com/facebookresearch/balance/pull/133))
- **Statistical Functions**
  - Fixed division by zero in `asmd_improvement()` when `asmd_mean_before` is
    zero, now returns `0.0` for 0% improvement
- **CLI & Infrastructure**
  - Replaced deprecated argparse FileType with pathlib.Path
    ([#134](https://github.com/facebookresearch/balance/pull/134))
- **Weight Trimming**
  - Fixed `trim_weights()` to consistently return `pd.Series` with
    `dtype=np.float64` and preserve original index across both trimming methods
  - Fixed percentile-based winsorization edge case: `_validate_limit()` now
    automatically adjusts limits to prevent floating-point precision issues
    ([#144](https://github.com/facebookresearch/balance/issues/144))
  - Enhanced documentation for `trim_weights()` and `_validate_limit()` with
    clearer examples and explanations

## Tests

- Enhanced test coverage for weight trimming with
  `test_trim_weights_return_type_consistency` and 11 comprehensive tests for
  `_validate_limit()` covering edge cases, error conditions, and boundary
  conditions

## Contributors

@neuralsorcerer, @talgalili, @wesleytlee

# 0.12.1 (2025-11-03)

## New Features

- Added a welcome message when importing the package.

## Documentation

- Added 'CHANGELOG' to the docs website.
  https://import-balance.org/docs/docs/CHANGELOG/

## Bug Fixes

- Fixed plotly figures in all the tutorials.
  https://import-balance.org/docs/tutorials/

# 0.12.0 (2025-10-14)

## New Features

- **Support for Python 3.13 + 3.14**
  - Update setup.py and CI/CD integration to include Python 3.13 and 3.14.
  - Remove upper version constraints from numpy, pandas, scipy, and scikit-learn
    dependencies for Python 3.12+.

## Contributors

@talgalili, @wesleytlee

# 0.11.0 (2025-09-24)

## New Features

- **Python 3.12 support** - Complete support for Python 3.12 alongside existing
  Python 3.9, 3.10, and 3.11 support (with CI/CD integration).
  - **Implemented Python version-specific dependency constraints** - Added
    conditional version ranges for numpy, pandas, scipy, and scikit-learn that
    vary based on Python version (e.g., numpy>=1.21.0,<2.0 for Python <3.12,
    numpy>=1.24.0,<2.1 for Python >=3.12)
  - **Pandas compatibility improvements** - Replaced
    `value_counts(dropna=False)` with `groupby().size()` in frequency table
    creation to avoid FutureWarning
  - Fixed various pandas deprecation warnings and improved DataFrame handling
- **Numerical change: improved raking algorithm** - Completely refactored rake
  weighting from DataFrame-based to array-based ipfn algorithm using
  multi-dimensional arrays and itertools for better performance and compatibility
  with latest Python versions. **Variables are now automatically alphabetized** to
  ensure consistent results regardless of input order, so raking a given input can
  produce different weights than in 0.10.0.
- **poststratify method enhancement** - New `strict_matching` parameter (default
  True) handles cases where sample cells are not present in target data. When
  False, issues warning and assigns weight 0 to uncovered samples

## Bug Fixes

- **Type annotations** - Enhanced Pyre type hints throughout the codebase,
  particularly in utility functions
- **Sample class improvements** - Fixed weight type assignment (ensuring float64
  type), improved DataFrame manipulation with `.infer_objects(copy=False)` for
  pandas compatibility, and enhanced weight setting logic
- **Website dependencies** - Updated various website dependencies including
  Docusaurus and related packages

## Tests

**Comprehensive test refactoring**, including:

- **Enhanced test validation** - Added detailed explanations of test
  methodologies and expected behaviors in docstrings
- **Improved test coverage** - Tests now include edge cases like NaN handling,
  different data types, and error conditions
- **Improved test organization** (more granular) across all test modules
  (test_stats_and_plots.py, test_balancedf.py, test_ipw.py, test_rake.py,
  test_cli.py, test_weighted_comparisons_plots.py, test_cbps.py,
  test_testutil.py, test_adjustment.py, test_util.py, test_sample.py)
- **Updated GitHub workflows** to include Python 3.12 in build and test matrix
- **Fix 261 "pandas deprecation" warnings!**
- **Added type annotations** - Converted test_balancedf.py to pyre-strict with.

## Documentation

- **GitHub issue template for support questions** - Added structured template to
  help users ask questions about using the balance package

## Contributors

@talgalili, @wesleytlee, @dependabot

# 0.10.0 (2025-01-06)

## New Features

- Dependency on glmnet has been removed, and the `ipw` method now uses sklearn.
- The transition to sklearn should enable support for newer python versions
  (3.11) as well as the Windows OS!
- **Numerical change:** the `ipw` method uses logistic regression with
  L2-penalties instead of L1-penalties for computational reasons. The transition
  from glmnet to sklearn and use of L2-penalties will lead to slightly different
  generated weights compared to previous versions of Balance.
- Unfortunately, the sklearn-based `ipw` method is generally slower than the
  previous version by 2-5x. Consider using the new arguments `lambda_min`,
  `lambda_max`, and `num_lambdas` for a more efficient search over the `ipw`
  penalization space.

## Misc

- Update license from GPL v2 to
  [MIT license](https://github.com/facebookresearch/balance/blob/main/LICENSE).
- Updated Python and package compatibility. Balance is now compatible with
  Python 3.11, but no longer compatible with Python 3.8 due to typing errors.
  Balance is currently incompatible with Python 3.12 due to the removal of
  distutils.

## Contributors

@wesleytlee, @talgalili, @SarigT

# 0.9.1 (2023-07-30)

## Bug Fixes

- Fix E721 flake8 issue (see:
  https://github.com/facebookresearch/balance/actions/runs/5704381365/job/15457952704)
- Remove support for python 3.11 from release.yml

## Documentation

- Added links to presentation given at ISA 2023.
- Fixed misc typos.

# 0.9.0 (2023-05-22)

## News

- Remove support for python 3.11 due to new test failures. This will be the case
  until glmnet will be replaced by sklearn. hopefully before end of year.

## New Features

- All plotly functions: add kwargs to pass arguments to update_layout in all
  plotly figures. This is useful to control width and height of the plot. For
  example, when wanting to save a high resolution of the image.
- Add a `summary` methods to `BalanceWeightsDF` (i.e.:
  `Sample.weights().summary()`) to easily get access to summary statistics of
  the survey weights. Also, it means that `Sample.diagnostics()` now uses this
  new summary method in its internal implementation.
- `BalanceWeightsDF.plot` method now relies on the default `BalanceDF.plot`
  method. This means that instead of a static seaborn kde plot we'll get an
  interactive plotly version.

## Bug Fixes

- datasets
  - Remove a no-op in `load_data` and accommodate deprecation of pandas syntax
    by using a list rather than a set when selecting df columns (thanks @ahakso
    for the PR).
  - Make the outcome variable (`happiness`) be properly displayed in the
    tutorials (so we can see the benefit of the weighting process). This
    included fixing the simulation code in the target.
- Fix `Sample.outcomes().summary()` so it will output the ci columns without
  truncating them.

## Documentation

- Fix text based on updated from version 0.7.0 and 0.8.0.
  - https://import-balance.org/docs/docs/general_framework/adjusting_sample_to_population/
- Fix tutorials to include the outcome in the target.

## Contributors

@talgalili, @SarigT, @ahakso

# 0.8.0 (2023-04-26)

## New Features

- Add `rake` method to .adjust (currently in beta, given that it doesn't handles
  marginal target as input).
- Add a new function `prepare_marginal_dist_for_raking` - to take in a dict of
  marginal proportions and turn them into a pandas DataFrame. This can serve as
  an input target population for raking.

## Misc

- The `ipw` function now gets max_de=None as default (instead of 1.5). This
  version is faster, and the user can still choose a threshold as desired.
- Adding hex stickers graphics files

## Documentation

- New section on
  [raking.](https://import-balance.org/docs/docs/statistical_methods/rake/)
- New notebook (in the tutorial section):
  - [**quickstart_rake**](https://import-balance.org/docs/tutorials/quickstart_rake/) -
    like the
    [**quickstart**](https://import-balance.org/docs/tutorials/quickstart/)
    tutorial, but shows how to use the rake (raking) algorithm and compares the
    results to IPW (logistic regression with LASSO).

## Contributors

@talgalili, @SarigT

# 0.7.0 (2023-04-10)

## New Features

- Add `plotly_plot_density` function: Plots interactive density plots of the
  given variables using kernel density estimation.
- Modified `plotly_plot_dist` and `plot_dist` to also support 'kde' plots. Also,
  these are now the default options. This automatically percolates to
  `BalanceDF.plot()` methods.
- `Sample.from_frame` can now guess that a column called "weights" is a weight
  column (instead of only guessing so if the column is called "weight").

## Bug Fixes

- Fix `rm_mutual_nas`: it now remembers the index of pandas.Series that were
  used as input. This fixed erroneous plots produced by seaborn functions which
  uses rm_mutual_nas.
- Fix `plot_hist_kde` to work when dist_type = "ecdf"
- Fix `plot_hist_kde` and `plot_bar` when having an input only with "self" and
  "target", by fixing `_return_sample_palette`.

## Misc

- All plotting functions moved internally to expect weight column to be called
  `weight`, instead of `weights`.
- All adjust (ipw, cbps, poststratify, null) functions now export a dict with a
  key called `weight` instead of `weights`.

## Contributors

@talgalili, @SarigT

# 0.6.0 (2023-04-05)

## New Features

- Variance of the weighted mean
  - Add the `var_of_weighted_mean` function (from
    balance.stats_and_plots.weighted_stats import var_of_weighted_mean):
    Computes the variance of the weighted average (pi estimator for ratio-mean)
    of a list of values and their corresponding weights.
    - Added the `var_of_mean` option to stat in the `descriptive_stats` function
      (based on `var_of_weighted_mean`)
    - Added the `.var_of_mean()` method to BalanceDF.
  - Add the `ci_of_weighted_mean` function (from
    balance.stats_and_plots.weighted_stats import ci_of_weighted_mean): Computes
    the confidence intervals of the weighted mean using the (just added)
    variance of the weighted mean.
    - Added the `ci_of_mean` option to stat in the `descriptive_stats` function
      (based on `ci_of_weighted_mean`). Also added kwargs support.
    - Added the `.ci_of_mean()` method to BalanceDF.
    - Added the `.mean_with_ci()` method to BalanceDF.
    - Updated `.summary()` methods to include the output of `ci_of_mean`.
- All bar plots now have an added ylim argument to control the limits of the y
  axis. For example use:
  `plot_dist(dfs1, names=["self", "unadjusted", "target"], ylim = (0,1))` Or
  this: `s3_null.covars().plot(ylim = (0,1))`
- Improve 'choose_variables' function to control the order of the returned
  variables
  - The return type is now a list (and not a Tuple)
  - The order of the returned list is based on the variables argument. If it is
    not supplied, it is based on the order of the column names in the
    DataFrames. The df_for_var_order arg controls which df to use.
- Misc
  - The `_prepare_input_model_matrix` and downstream functions (e.g.:
    `model_matrix`, `sample.outcomes().mean()`, etc) can now handle DataFrame
    with special characters in the column names, by replacing special characters
    with '\_' (or '\_i', if we end up with columns with duplicate names). It
    also handles cases in which the column names have duplicates (using the new
    `_make_df_column_names_unique` function).
  - Improve choose_variables to control the order of the returned variables
    - The return type is now a list (and not a Tuple)
    - The order of the returned list is based on the variables argument. If it
      is not supplied, it is based on column names in the DataFrames. The
      df_for_var_order arg controls which df to use.

## Contributors

@talgalili, @SarigT

# 0.5.0 (2023-03-06)

## New Features

- The `datasets.load_data` function now also supports the input "sim_data_cbps",
  which loads the simulated data used in the CBPS R vs Python tutorial. It is
  also used in unit-testing to compare the CBPS weights produced from Python
  (i.e.: balance) with R (i.e.: the CBPS package). The testing shows how the
  correlation of the weights from the two implementations (both Pearson and
  Spearman) produce a correlation of >0.98.
- cli improvements:
  - Add an option to set formula (as string) in the cli.

## Documentation

- New notebook (in the tutorial section):
  - Comparing results of fitting CBPS between R's `CBPS` package and Python's
    `balance` package (using simulated data).
    [link](https://import-balance.org/docs/tutorials/comparing_cbps_in_r_vs_python_using_sim_data/)

## Contributors

@stevemandala, @talgalili, @SarigT

# 0.4.0 (2023-02-08)

## New Features

- Added two new flags to the cli:
  - `--standardize_types`: This gives cli users the ability to set the
    `standardize_types` parameter in Sample.from_frame to True or False. To
    learn more about this parameter, see:
    https://import-balance.org/api_reference/html/balance.sample_class.html#balance.sample_class.Sample.from_frame
  - `--return_df_with_original_dtypes`: the Sample object now stores the dtypes
    of the original df that was read using Sample.from_frame. This can be used
    to restore the original dtypes of the file output from the cli. This is
    relevant in cases in which we want to convert back the dtypes of columns
    from how they are stored in Sample, to their original types (e.g.: if
    something was Int32 it would be turned in float32 in balance.Sample, and
    using the new flag will return that column, when using the cli, to be back
    in the Int32 type). This feature may not be robust to various edge cases. So
    use with caution.
- In the logging:
  - Added warnings about dtypes changes. E.g.: if using Sample.from_frame with a
    column that has Int32, it will be turned into float32 in the internal
    storage of sample. Now there will be a warning message indicating of this
    change.
  - Increase the default length of logger printing (from 500 to 2000)

## Bug Fixes

- Fix pandas warning: SettingWithCopyWarning in from_frame (and other places in
  sample_class.py)
- sample.from_frame has a new argument `use_deepcopy` to decide if changes made
  to the df inside the sample object would also change the original df that was
  provided to the sample object. The default is now set to `True` since it's
  more likely that we'd like to keep the changes inside the sample object to the
  df contained in it, and not have them spill into the original df.

## Contributors

@SarigT, @talgalili

# 0.3.1 (2023-02-01)

## Bug Fixes

- Sample.from_frame now also converts int16 and in8 to float16 and float16. Thus
  helping to avoid `TypeError: Cannot interpret 'Int16Dtype()' as a data type`
  style errors.

## Documentation

- Added ISSUE_TEMPLATE

## Contributors

@talgalili, @stevemandala, @SarigT

# 0.3.0 (2023-01-30)

## New Features

- Added compatibility for Python 3.11 (by supporting SciPy 1.9.2) (props to
  @tomwagstaff-opml for flagging this issue).
- Added the `session-info` package as a dependency.

## Bug Fixes

- Fixed pip install from source on Windows machines (props to @tomwagstaff-opml
  for the bug report).

## Documentation

- Added `session_info.show()` outputs to the end of the three tutorials (at:
  https://import-balance.org/docs/tutorials/)
- Misc updates to the README.

## Contributors

@stevemandala, @SarigT, @talgalili

# 0.2.0 (2023-01-19)

## New Features

- cli improvements:
  - Add an option to set weight_trimming_mean_ratio = None for no trimming.
  - Add an option to set transformations to be None (i.e. no transformations).
- Add an option to adapt the title in:
  - stats_and_plots.weighted_comparison_plots.plot_bar
  - stats_and_plots.weighted_comparison_plots.plot_hist_kde

## Bug Fixes

- Fix (and simplify) balanceDF.plot to organize the order of groups (now
  unadjusted/self is left, adjusted/self center, and target is on the right)
- Fix plotly functions to use the red color for self when only compared to
  target (since in that case it is likely unadjusted):
  balance.stats_and_plots.weighted_comparisons_plots.plotly_plot_qq and
  balance.stats_and_plots.weighted_comparisons_plots.plotly_plot_bar
- Fix seaborn_plot_dist: output None by default (instead of axis object). Added
  a return_Axes argument to control this behavior.
- Fix some test_cbps tests that were failing due to non-exact matches (we made
  the test less sensitive)

## Documentation

- New blog section, with the post:
  [Bringing "balance" to your data ](https://import-balance.org/blog/2023/01/09/bringing-balance-to-your-data/)
- New tutorial:
  - [**quickstart_cbps**](https://import-balance.org/docs/tutorials/quickstart_cbps/) -
    like the
    [**quickstart**](https://import-balance.org/docs/tutorials/quickstart/)
    tutorial, but shows how to use the CBPS algorithm and compares the results
    to IPW (logistic regression with LASSO).
  - [**balance_transformations_and_formulas**](https://import-balance.org/docs/tutorials/balance_transformations_and_formulas/) -
    This tutorial showcases ways in which transformations, formulas and penalty
    can be included in your pre-processing of the covariates before adjusting
    for them.
- API docs:
  - New: highlighting on codeblocks
  - a bunch of text fixes.
- Update README.md
  - logo
  - with contributors
  - typo fixes (props to @zbraiterman and @luca-martial).
- Added section about "Releasing a new version" to CONTRIBUTING.md
  - Available under
    ["Docs/Contributing"](https://import-balance.org/docs/docs/contributing/#releasing-a-new-version)
    section of website

## Misc

- Added automated Github Action package builds & deployment to PyPi on release.
  - See
    [release.yml](https://github.com/facebookresearch/balance/blob/main/.github/workflows/release.yml)

## Contributors

@stevemandala, @SarigT, @talgalili

# 0.1.0 (2022-11-20)

## Summary

- balance released to the world!

## Contributors

@SarigT, @talgalili, @stevemandala
