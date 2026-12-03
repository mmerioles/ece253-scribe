# Sheet05 assisted-registration experiment

All three captures completed. This is a separate, manually initialized experiment; it is not included in the automatic 28-capture batch.

| Method | Pooled CER (30 lines) |
| --- | ---: |
| Raw | 7.7% |
| Rowley-Brooke, shared alignment | 84.5% |
| Protection off | 88.4% |
| Improved, foreground protection | 19.3% |

Filtering damages readable foreground letters on this sheet. Foreground protection is substantially better than the shared baseline, but raw OCR is better on every capture. Retain the raw images for this case.

## Reproduce

```powershell
uv run bleed/sheet05_assisted.py
uv run bleed/sheet05_assisted.py --score
```

The script mirrors the back once, maps explicitly selected paper corners, then uses the existing dense NCC alignment with a 96-pixel search radius (usual default: 14). Approximate corners are recorded in code and each recover_run.json. Front01 includes an extrapolated cropped bottom edge. The same default restoration parameters are used, with no text reconstruction or truth-text injection.

These are approximate assisted registrations, not verified pixel-perfect ground truth. Residual misregistration and classification errors can both contribute to erased strokes; this experiment does not isolate them. A low-resolution SIFT attempt was rejected visually because its homography collapsed the page, despite passing existing inlier-count checks.

Baseline means this repository's paper-style restoration using the same registration, labels, and background plate as the improved method. OCR uses the existing ten boxes and truth.txt per capture, with the same model revision and normalization as the main batch. The three captures share the same ten sentences and are not independent pages. Labels remain subject to user review.

A small inpainting optimization caches the median of unchanged source pixels instead of recomputing it for each fallback patch. Targeted comparisons were pixel-identical, including an empty-source case, and all 14 existing tests passed.

Full-resolution images, alignment overlays, OCR crops/predictions, and diagnostics are in ../../outputs/sheet05-assisted/. Source and input hashes are in summary.json.

## Comparisons

Left: raw. Middle: matched Rowley-Brooke. Right: foreground protection.

### Capture 1

![Capture 1](front-01.jpg)

### Capture 2

![Capture 2](front-02.jpg)

### Capture 3

![Capture 3](front-03.jpg)
