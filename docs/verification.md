# Packaging verification

The release is prepared separately from the experiment directories. Original
training sources, checkpoints, dataset caches and manuscript versions are not
modified by packaging.

Seventeen computation objects are copied verbatim using Python's AST source
segments. Their hashes and relative source locations are recorded in
`source_objects.json`. Only imports are relocated into the `pare` package.
The portable CLI replaces machine-specific paths and GPU allocation utilities.

Completed checks (2026-11-17):

- Six CPU unit tests: all three dataset forwards, PLIF state reset, gradient
  propagation, checkpoint round trip, score bounding, exact error decomposition,
  sign-retention condition, metric boundaries, and symmetric additive kernels.
- Original-versus-packaged CPU comparison with the same seed: identical state
  keys, initial tensors and all forward outputs for all three dataset widths.
- CLI help and an isolated synthetic one-epoch train/fit/evaluate workflow.

These are code-packaging checks, not new benchmark runs. Reproducing the paper
requires the matching prepared features and split IDs, the specified 30-epoch
schedule, and the registered MUStARD++ fold-local selection procedure.

## v31 synchronization, 2026-11-21

The README, method guide and approved four-panel Figure 1 now follow the
sarcasm-focused manuscript. The portable CLI adds an explicit `mustard` key for
the original corpus, using the same architecture, native-feature reference path,
validation selection and eight-metric evaluator as the existing sarcasm adapter.
The dataset keys keep the two corpora's prepared arrays and reference bundles
distinct. Existing model objects and parameter shapes are unchanged.

Eight CPU unit tests pass. Added checks establish identical initialized forward
outputs, losses, separation penalties, native summaries and metrics for the two
sarcasm adapters on matched synthetic inputs. A second check verifies the exact
residual-form composition and attainable-score bounds shown in Figure 1.
These checks do not train or replace benchmark models.
