# Exact Python/Browser Input Pixel Parity

## Verdict

**INCONCLUSIVE**

Exact RGB pixel parity was established for all 29 controlled PNG frames. This proves input-decoder pixel equality, but it does not prove MediaPipe runtime parity.

## Method

The audit used the existing controlled frame bundle:

- Source frames: `0, 30, 60, ..., 840`
- Frame count: 29
- Dimensions: 1280×720
- Channel count: 3
- Pixel dtype: `uint8`

Python:

1. `cv2.imdecode(..., cv2.IMREAD_COLOR)`
2. `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)`
3. Canonical contiguous RGB bytes
4. SHA-256 of canonical bytes

Browser:

1. HTML `Image` from the shared PNG data URL
2. Canvas dimensions 1280×720
3. `drawImage(image, 0, 0, 1280, 720)`
4. `getImageData`
5. Extract RGB channels from RGBA
6. Canonical contiguous RGB bytes
7. SHA-256 of canonical bytes

No resize, rotation, mirroring, channel conversion, or other transformation was applied by the browser probe.

## Exact pixel results

All 29 frames:

- Pixel-array equality: 29/29
- Maximum absolute channel difference: `0`
- Mean absolute channel difference: `0`
- Differing pixel count: `0`
- Differing channel count: `0`
- RGB SHA-256 match: 29/29

The first frame hash was:

```text
c90f9d06febb5a3cf680045e14bf8781894e2fa585e632efc5e8180011164ba9
```

The browser canvas color space was `srgb`.

## RGB channel ordering

The direct RGB comparison was exact for all frames.

The best channel permutation was `RGB` with:

- MAE: `0`
- Maximum absolute difference: `0`
- Exact: true

No channel swap was detected.

## Timestamp audit

The timestamp audit was separate from pixel comparison.

For all 29 source timestamps:

- Python conversion: `int(timestamp_ms)`
- Browser conversion: `Math.round(timestamp_ms)`
- Frames with conversion difference: `0`
- Maximum timestamp difference: `0 ms`

The source timestamp fractions were all below 0.5 ms, so integer truncation and rounding produced the same values.

## Classification

| Classification | Result |
|---|---|
| Exact pixel parity | **CONFIRMED** |
| Minor decoder rounding differences | Not observed |
| Material pixel differences | Not observed |
| Unknown | No |

## Interpretation

The Python OpenCV and browser HTML Image/canvas paths produced identical canonical RGB bytes for all 29 controlled PNG frames.

This removes decoded-pixel inequality as the explanation for the observed MediaPipe pose differences.

It does not prove MediaPipe runtime parity. Remaining possible differences include:

- Python/browser runtime implementation;
- internal image resize/crop;
- delegate behavior;
- runtime graph/numerical behavior;
- semantic pose-index parity.

## Limitations

- The sample is 29 controlled frames, not the full 853-frame video.
- Browser canvas color management was `srgb`.
- The browser probe uses HTML Image/canvas, while MediaPipe receives the HTML Image directly.
- Exact browser internal decode behavior cannot be inspected beyond the canvas output.
- No numerical tolerance was invented.

See [`input_pixel_parity.json`](./input_pixel_parity.json).
