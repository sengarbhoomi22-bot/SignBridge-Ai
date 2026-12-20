# MediaPipe-to-229D Isolated Parity Report

## Final verdict

**HUMAN PARITY TEST BLOCKED**

No explicitly approved human-recorded video was supplied for this experiment. The harness was built, but no human parity result is claimed.

## Actual software-test results

The isolated test suite covers:

- 229D feature ordering and dimensions.
- Left/right hand assignment.
- Missing-hand and missing-pose behavior.
- Shoulder normalization edge cases.
- Numerical comparison metrics and per-feature output.
- Alignment mismatch reporting.
- Browser JSON schema validation.

Test result:

- `8 passed`

## Actual human-video results

No human video was provided. Therefore:

- Python landmark extraction: NOT RUN.
- Browser landmark extraction: NOT RUN.
- Feature alignment: NOT TESTED.
- Coordinate difference metrics: NOT TESTED.
- Torso normalization parity: NOT TESTED.
- `m_norm` parity: NOT TESTED.
- Final 229D parity: NOT TESTED.

No landmark coordinates were fabricated.

## Tolerance justification

No acceptable error threshold is established by the verified preprocessing semantics.

The experiment reports:

- Mean absolute error.
- RMSE.
- Maximum absolute error.
- Per-feature differences.

The report explicitly sets `tolerance_status` to `NOT ESTABLISHED`. A future isolated prototype must derive tolerances from controlled same-frame runtime evidence rather than choosing thresholds after seeing results.

## Missingness

The existing training representation deliberately zero-fills missing hand/pose blocks and uses separate indicators. The browser probe returns empty arrays. The harness preserves this distinction and never infers coordinates from zeros.

## Scientific limitations

- Browser and Python MediaPipe runtime parity is unknown.
- Browser/Python model asset hashes match, but identical assets do not prove identical output.
- Handedness and mirroring require a controlled known-left/known-right reference.
- Pose index semantics require same-frame browser/Python comparison.
- World coordinates are captured but not used as replacements for normalized image coordinates.
- No model training or evaluation was performed.
- No Signer 7, test partition, restricted benchmark data, or quarantined recording was used.

## Files

- `run_parity.py`
- `browser_probe.html`
- `tests/test_parity.py`
- `README.md`
- `report.md`
