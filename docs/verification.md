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
