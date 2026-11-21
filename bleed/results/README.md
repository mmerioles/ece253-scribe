# Bleed removal results

**Foreground protection helps on the main dataset. Sheet05 works best raw.**

OCR error (CER): **lower is better**.

| Method | Main dataset: 28 photos | Sheet05: 3 photos* |
| --- | ---: | ---: |
| Raw image | 98.7% | **7.7%** |
| Rowley-Brooke baseline | 53.6% | 84.5% |
| + Foreground protection | **26.8%** | 19.3% |

- **Main dataset:** roughly 50% less error than the baseline. Improved on all 28 photos.
- **Sheet05:** filtering erases parts of readable letters. Keep the raw image.

*Sheet05 required manual alignment assistance and is reported separately.*

## Example

Left: raw. Middle: baseline. Right: foreground protection.

![Sheet04 comparison](2026-11-20-improved/sheet04.png)

[Main dataset](2026-11-20-improved/README.md) | [Sheet05 experiment](sheet05-assisted/README.md)

<details>
<summary>Evaluation notes</summary>

CER counts character edits against reference text. Scores pool the same text crops per method. Photos include repeated captures. The baseline is our Rowley-Brooke implementation with shared alignment. Settings were developed on sheet08; labels still need user review. This is an experiment, not a held-out benchmark.

</details>
