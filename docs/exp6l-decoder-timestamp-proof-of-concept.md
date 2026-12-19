# Experiment 6L — Isolated Video Timestamp Decoder Proof of Concept

## Research question and verdict

Can PyAV preserve per-frame PTS and time bases, and do decoded timestamps remain attached to the intended frames for controlled constant- and variable-rate video?

**Result:** Yes for the generated FFV1/Matroska CFR, VFR, irregular-gap, and duplicate-PTS fixtures. The decoded frame markers and PTS sequences exactly matched the assigned synthetic inputs. PyAV is suitable for a **controlled preprocessing prototype**, but this result does not justify production adoption.

**Missing PTS remains untested at the decoder level.** The installed encoder/muxer rejected a fixture containing a missing PTS before a decodable file was produced. A non-monotonic PTS fixture was rejected similarly. For truncated media, PyAV returned three frames from a file shortened to 60% of its encoded byte length without raising a decode exception. These behaviors limit what can be concluded about malformed-source handling.

The results are machine-readable in [`exp6l_decoder_timestamp_results.json`](../reports/exp6l_decoder_timestamp_results.json); the research-only utility is [`exp6l_decoder_timestamp_poc.py`](../scripts/exp6l_decoder_timestamp_poc.py).

## Isolated setup and exact invocation

The only available interpreter was CPython 3.12.10 on Windows AMD64. PyAV and OpenCV were absent from the active interpreter. A disposable venv was created in the system temporary directory, outside the project, and only the PyAV wheel was installed:

```powershell
py -3.12 -m venv <TEMP>\signbridge-exp6l-<unique>\venv
<TEMP>\signbridge-exp6l-<unique>\venv\Scripts\python.exe -m pip install --only-binary=:all: av==19.1.0
<TEMP>\signbridge-exp6l-<unique>\venv\Scripts\python.exe scripts\exp6l_decoder_timestamp_poc.py --results-json reports\exp6l_decoder_timestamp_results.json
```

The installed version was PyAV 19.1.0. Its bundled FFmpeg library versions were libavutil 61.19.100, libavcodec 63.24.100, libavformat 63.16.100, libavdevice 63.5.100, libavfilter 12.8.100, libswscale 10.5.100, and libswresample 7.6.100. No `ffmpeg` executable was installed or invoked.

The [script](../scripts/exp6l_decoder_timestamp_poc.py) generates temporary media using PyAV's own mux/encode APIs: Matroska container, FFV1 codec, 64x48 grayscale frames, nominal encoder rate 25 fps, and an assigned time base of 1/1000 seconds per tick. The output of each synthetic frame is filled with a unique grayscale marker equal to its one-based input sequence number. The script puts all fixture files in a unique system temporary directory, verifies that directory is outside the repository, and removes it when the run finishes. Exact PTS input arrays, encoding settings, dependency version, library versions, invocation, and observations are also recorded in the JSON.

This is an isolated decoder test, not a SignBridge preprocessing run. The current pipeline and its dependencies were not changed.

## Timestamp extraction and validation

For each decoded frame, the script records:

- Zero-based `output_sequence_index`, independent of any claimed source-file frame numbering.
- PyAV `frame.index` if exposed; it was `null` for these decoded frames.
- `frame.pts`, `frame.time_base`, exact rational seconds (`PTS × time_base`), and a floating-point seconds representation for convenience.
- `frame.duration` when positive, with duration ticks and converted seconds.
- Corruption flag, grayscale marker, and decoded-frame order.

It also records stream time base, start time, duration and frame count when available, and average/base/guessed rates. A missing stream duration remains `null`; the stream frame count was `0` (unknown) for these generated fixtures. Timestamps are never reconstructed from a nominal FPS.

| Fixture | Intended PTS (ticks, 1/1000 s) | Decoded PTS | Decoded marker order | Result |
|---|---|---|---|---|
| CFR | `0, 40, 80, 120, 160, 200, 240, 280, 320, 360` | Exact match; 10 frames | Exact match | Strictly increasing; each interval is 40 ms |
| VFR | `0, 40, 120, 160, 300, 340, 500, 700` | Exact match; 8 frames | Exact match | Unequal intervals (40, 80, 40, 140, 40, 160, 200 ms) preserved |
| Irregular gaps | `0, 40, 80, 240, 280, 560` | Exact match; 6 frames | Exact match | 160 ms and 280 ms gaps preserved without dropping marker frames |
| Duplicate PTS | `0, 40, 40, 80, 120` | Exact match; 5 frames | Exact match | Duplicate retained and strict-increasing check is false |

For these fixtures, stream and frame time bases were both 1/1000. Exact rational conversion matched the intended PTS and the decoded marker sequence, establishing frame-to-PTS alignment for this codec/container path.

The VFR fixture's average, base, and guessed rates were all 25 fps, and reported `frame.duration` was 40 ticks for all frames, even though consecutive PTS deltas varied. These scalar rate fields and frame durations therefore did **not** describe the observed irregular PTS intervals in this fixture. Use consecutive validated PTS values for interval calculations; do not infer VFR status or elapsed intervals from these rate/duration fields alone.

## Missing, non-monotonic, and decode-error cases

- **Missing PTS:** assigning `None` to a frame was rejected during muxing at output frame index 2 (`ArgumentError`, errno 22). No decodable fixture was produced, so this run does not establish how PyAV's decoder behaves when an input file genuinely contains a frame with missing PTS. Keep absent decoder PTS as `null`; do not fill it from FPS.
- **Non-monotonic PTS:** the decreasing-PTS fixture was likewise rejected during muxing at output frame index 2. Decoder behavior for successfully encoded non-monotonic PTS remains unestablished.
- **Truncated decode:** the 1,456-byte CFR file was truncated to 873 bytes (60%). PyAV decoded three frames, fewer than the original ten, with no decode exception and no corrupt flag on the returned frames. A successful decode call alone is not evidence that the whole source was decoded or that truncation was reported.
- **Duplicate PTS:** unlike the missing/decreasing cases, the muxer accepted duplicate PTS; PyAV returned them unchanged and aligned to the corresponding marker frames.

The script reports fixture-generation failures separately from decoder output, so a muxer rejection is not misreported as a decoder test result.

## Answers to the 6L decision questions

1. **Does PyAV expose usable PTS?** Yes, for these controlled fixtures. `frame.pts` plus `frame.time_base` preserved the assigned CFR, VFR, irregular-gap, and duplicate values exactly.
2. **Are timestamps aligned with decoded frames?** Yes for the tested fixtures: each decoded grayscale marker remained in sequence and its frame PTS matched the assigned PTS at the same output position.
3. **Can irregular frame intervals be recovered?** Yes. VFR and deliberate PTS-gap intervals were recovered from consecutive PTS and rational time bases without using nominal FPS.
4. **What happens when PTS is missing?** This run cannot answer decoder behavior: the FFV1/Matroska muxer rejected the `None` PTS fixture before it could be decoded. Preserve missing PTS as unknown until a valid missing-PTS fixture can be constructed and tested.
5. **Is PyAV suitable for a controlled preprocessing prototype?** Yes. Its per-frame integer PTS and rational time base provide the right interface to prototype timing capture, mapping, serialization, and QC on a bounded synthetic fixture set.
6. **What limitations remain?** Missing and non-monotonic decoder inputs were not exercised; truncation was not surfaced as an exception; stream frame count/duration were unknown; frame index API values were absent; frame durations/rate summaries did not represent VFR intervals; PTS is presentation timing, not sensor acquisition timing; and production-format, Windows deployment, performance, and data-level alignment remain untested.

## Relationship to Experiments 6I–6K and 6J

The findings support the [6J additive metadata schema](./exp6j-preprocessing-timing-provenance-design.md): store integer PTS, its time base, output-frame mapping, and validation status; keep missing values optional; distinguish source PTS from generated MediaPipe timestamps and nominal FPS. They do not change the [6I provenance findings](./exp6i-temporal-sampling-provenance-audit.md) or the [6K conditional-feasibility verdict](./exp6k-decoder-timestamp-feasibility-audit.md).

This POC tests PyAV on generated Matroska/FFV1 media only. It does not show that the current OpenCV decoder can provide equivalent timing or that changing the production decoder is required. Before proposing production adoption, test representative source containers/codecs and all target Windows environments; validate incomplete, missing, duplicate, and invalid timestamp behavior; compare output frame parity; and measure throughput and memory. Until then, keep timing unknown when PTS is unavailable.

## Scope, safety, and verification

- Only synthetic video was generated, in a temporary directory outside the repository; the script removed it after the run.
- No SignBridge dataset video, Signer 7 file, or test partition was enumerated, opened, or processed.
- No production preprocessing code, project dependency manifest, lockfile, or environment configuration was modified.
- PyAV 19.1.0 was installed only in a disposable system-temp venv. No training, inference, or checkpoint loading occurred.
- Experiment 6F scripts, results, checkpoints, outputs, and process were not accessed or interfered with.
- The generated JSON records the run configuration, scenario outcomes, runtime/library versions, and scope checks. JSON parsing and outcome consistency were verified.
