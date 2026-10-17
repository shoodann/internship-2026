# Alignment tuning notes

## Selected result

- Candidate: `calibration_width`
- Scale: `0.0071082573`
- Effective beta: `140.681459`
- Validation score: `0.16643653`

## Explanation

Qwen3-0.6B ties its input and output embedding weights, so the paper alignment is approximately a scalar identity matrix. This experiment therefore tunes only the global scale while preserving every hidden-state direction. Calibration prompts generate candidate scales; separate validation prompts choose among them. The selected value is not fitted directly on the final latent-reasoning test.

The score penalizes deviations from the input embedding's standard deviation, RMS, and middle-98% width. It also includes a smaller one-dimensional sorted-distribution distance term. This is a stability heuristic, not a replacement for the paper's multivariate Wasserstein bound or a proof of semantic preservation.
