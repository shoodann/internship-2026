# Alignment tuning notes

## Selected result

- Candidate: `std_x_1.075`
- Scale: `0.0106588310`
- Effective beta: `93.818919`
- Validation score: `0.54770270`

## Explanation

Model: `Qwen/Qwen3-8B`. Tied input/output embeddings: `False`. When these weights are tied, the paper alignment can be approximately a scalar identity matrix. This experiment tunes only the global scale while preserving every hidden-state direction. Calibration prompts generate candidate scales; separate validation prompts choose among them. The selected value is not fitted directly on the final latent-reasoning test.

The score penalizes deviations from the input embedding's standard deviation, RMS, and middle-98% width. It also includes a smaller one-dimensional sorted-distribution distance term. This is a stability heuristic, not a replacement for the paper's multivariate Wasserstein bound or a proof of semantic preservation.
