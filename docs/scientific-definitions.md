**Implemented scientific versions**

Experiments are run afresh with the versioned definitions below; agreement with historical results is not an acceptance criterion. Every analysis declares its graph version, resolution, inventory source, architecture ordering, threshold and distance convention. Graph analysis never changes the all-position component/head intervention scopes.

**Graphs: `influence-v2`**

Edge `weight`/`strength` is `1 - cosine_similarity`, transformed once. An edge is retained when **similarity < threshold**, strictly; NaN observations are missing and never become edges. All selected inventory nodes are graph nodes, including isolates. Shortest-path metrics use `distance = 1 / (strength + epsilon)` (`inverse-strength-paths-v2`). Incoming closeness uses the graph, outgoing closeness its reversal, betweenness uses `distance`, and strengths/PageRank use `weight`. Mixed whole/head populations overlap and are rejected. A component view keeps whole components; a head view replaces eligible attention components with individual heads and keeps non-head components.

Ordering is architecture reachability for the supported sites. Within parallel Pythia blocks, q→rotary-q→z, k→rotary-k→z and v→z are admissible, and attention and MLP are independent branches. Head paths within one layer require matching heads. In sequential blocks, attention also precedes post-MLP, and earlier layers precede later ones. A new adapter must define and validate additional inventories. Graph metadata records full selected and active-node counts, admissible pairs, density relative to them, `measured_admissible_pairs`, `measurement_coverage` and `measurement_status`, so partial intervention subsets are labeled partial.

**Inventory and activation metrics**

`tl-existing-sites-v2` records the embedding and existing q/k/v/rotary-q/rotary-k/z/post-MLP hooks, optional attention-head indices and the tensor axes each hook owns. Query and key/value head counts are recorded separately, and grouped-query architectures are rejected until validated. Pythia weights load with recorded unprocessed normalization, writing and unembedding conventions.

`hf-olmo2-sites-v1` records the reduced OLMo 2 inventory used by the Hugging Face forward-hook adapter (`allenai/OLMo-2-0425-1B`, then `allenai/OLMo-2-1124-7B`), both multi-head attention: the token embedding (`embed_tokens` output); the per-layer query, key and value components (`{q,k,v}_proj` output, head-split `[batch, position, head, d_head]`); the attention output component `z` (the input to `o_proj`, head-split); and the feed-forward module `mlp` (the input to `down_proj`, `[batch, position, d_mlp]`). The head axis is 2, the feature axis −1 and the sequence axis 1 — the same convention as the TransformerLens adapter, so the activation metrics, graph construction and replacements are unchanged. Relative to `tl-existing-sites-v2` this inventory drops the positional-embedding and rotary-query/rotary-key components: OLMo 2 applies rotary position embeddings inline (no separate positional component) and the adapter does not monkeypatch the attention implementation to expose post-rotary query/key sites. OLMo 2 uses sequential (not parallel) attention/feed-forward blocks with RMSNorm and the reordered normalisation of the OLMo 2 design and query–key normalisation; the `influence-v2` sequential ordering below already covers this (attention precedes the feed-forward module within a layer, and earlier layers precede later ones). The OLMo adapter must be validated against the source model's clean logits before any sweep.

`masked-cosine-relative-l2-v1` averages feature-axis cosine over valid positions (and over eligible heads for whole components), and also records relative Frobenius change and zero-norm fractions. Relative L2 is null, with an explicit status, when the clean norm is at most 1e-12. Behavioral effects and activation changes are stored separately.

**Checkpoints and tokens seen**

Each checkpoint branch is resolved to an immutable commit before any artifact is written, and the number of tokens seen is recorded as provenance so trajectories can be compared on training progress rather than raw step index. For Pythia the convention is `tokens = step × 2,097,152`. OLMo 2 instead encodes the tokens seen directly in the branch name (`stage{N}-step{M}-tokens{T}B`, tokens in billions); the first analysed OLMo 2 campaign uses the stage-1 trajectory, since later stages change the data distribution and add separate ingredients. Family differences in tokenizer, data and optimizer are part of what the cross-family comparison varies, and head indices do not imply correspondence across independent runs.

**Tasks and scoring**

- `induction-repeat-target-logprob-v1` (`random-token-induction-v1` data): the prompt is `BOS A A[:-1]` with seeded distinct non-special tokens, scored by FP32 full-vocabulary log-probability of the withheld token, in nats. This is a development probe.
- `tigges-2024-{ioi,gendered_pronoun,greater_than,sva}-v1`: built from the checksummed official supplement and retokenized per model; see the [task protocols](tigges-2024-task-protocols.md).
  - IOI and pronouns use a logit difference.
  - Greater-than and SVA use full-vocabulary probability group sums.
  - Clean labels are anchored for corrupt and patched runs.
  - Greater-than candidates are standalone two-digit suffix tokens after the century token, with per-example canonical-continuation counts.

Sample, calibration, candidate, position, mask and donor manifests are saved in `dataset.json`.

**Replacements**

Zero, calibrated mean (`position-aligned-example-mean-v1` by default, `global-valid-position-mean-v1` as a labeled alternative) and donor replacement:
- matched counterfactual, noising or denoising;
- seeded non-self equal-length resampling.

Calibration prompts never equal any evaluation clean or corrupt prompt, and per-position coverage is recorded. Recovery `(patched - corrupt) / (clean - corrupt)` uses dataset means, with per-example values as diagnostics; it is undefined when the gap is at most `recovery_epsilon`.

**Storage and resume**

`fresh-reference-v2` commits one deterministic zip shard per example chunk (`records.json` plus a float32 `[record, observation, field]` array). The manifest holds the work plan, source/config/model/dataset identities and checksums. Resume validates all of them under a writer lock. Example batches align with shards, so resumed outputs are bit-identical. CPU analysis and export verify completed manifests and hashes before use.

**Archived results**

Historical outputs (fixed-passage token-2205 scores, legacy matrices, notebook pickles and figures) are kept under the ignored `artifacts/legacy-results/`. Their generating code is in Git history at commit `850411f`. The dashboard's `import-legacy` labels them `legacy-notebook-v1` / `legacy-induction-token2205-v1` and reports unavailable fields. Earlier diagnostics found that those outputs are not reproducible from the current recovered checkpoint revision. That is recorded for traceability and does not block new work.

**Research-question analysis (feature tables and RQ dashboard tabs)**

Terminology: the thresholded component-influence graphs are called **influence networks** here (not "circuits", which is reserved for the mechanistic-interpretability sense).

`analysis.export.normalize` writes three compact longitudinal feature tables (one row per training step per setting; also backfillable onto existing exports with `scripts/build_features.py`, which streams one trajectory slice at a time so it never loads a whole table):
- `trajectory_features` — per (trajectory, threshold, step): the **oriented behavioral score** (`metrics.orientation.oriented_score`, guaranteed higher-is-better), graph-level topology (`num_edges`, `density`, `active_nodes`, `admissible_density`, `measurement_coverage`) and an `is_live` flag (`active_nodes>0 & num_edges≥1`) marking degenerate (near-empty) influence networks.
- `trajectory_metric_features` — per (trajectory, threshold, centrality metric, step): centrality concentration (`mean`, `max`, `gini`, `top5_share`) and hub dynamics (`size`, `churn`, `final_jaccard`) at quantiles {0.90, 0.95, 0.99}.
- `hub_composition` — per (trajectory, threshold, metric, quantile, step, component type): the fraction of upper-tail hub members of each component type.

Time-series method (`analysis.timeseries`): training-step series are non-stationary and irregularly sampled, so correlating levels is spurious. Series are **prewhitened** (first difference by default, or AR(1) residual) before correlating, and significance uses an autocorrelation-adjusted effective sample size `n_eff = n·(1−r1)/(1+r1)` with band `±1.96/√n_eff`.
- **RQ1 (Topology)** fits one multivariate model — `y` = oriented behavioral score, `X` = the Overview topology metrics — via prewhitened standardized OLS (adjusted R² + standardized coefficients), plus per-metric lead-lag cross-correlation and cross-task/cross-size comparisons. Topology metrics are collinear, so joint R² and sign are more trustworthy than single coefficients.
- **RQ2 (Hubs)** relates hub turnover (churn) to performance, shows a scree curve with quantile / fixed-k / auto-elbow cutoffs, hub component-type composition, and cross-task hub Jaccard overlap.
- **RQ3 (Phases)** segments trajectories with `ruptures` (PELT) and labels recurring regimes with an `hmmlearn` Gaussian HMM; phase boundaries are compared across signals as aligned strips. Phases do not depend on the units of a signal: kernel (rbf) change points and HMM regimes are fitted on standardized series, and the HMM keeps the best of five starts. Stored HMM regimes carry a `version`; tables built before version 2 are ignored and refitted live until `scripts/build_features.py` is rerun.

Known data caveats surfaced in the tabs: **pythia-2.8b** has a near-constant `clean_score` across training (a data/export artifact, excluded from aggregates by default, pending investigation); the default **donor/noising/resample** ablation yields near-empty influence networks on small models and the `ioi` task (the `is_live` banner warns), while `zero/noising` and `mean/noising/*` are robust throughout.

**Environment note**

An unrelated unlocked TorchVision in the shared environment is ABI-incompatible with locked PyTorch. `resources.disable_optional_vision=true` (or `--disable-optional-vision`) disables Transformers' optional vision imports for these text-only runs and is recorded in manifests.
