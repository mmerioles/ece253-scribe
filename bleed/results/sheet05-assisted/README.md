# Sheet05: filtering hurts

**Keep the raw images for this sheet.**

3 photos, 30 text lines. Lower CER is better.

| Method | OCR error (CER) |
| --- | ---: |
| Raw | **7.7%** |
| Rowley-Brooke baseline | 84.5% |
| + Foreground protection | 19.3% |

Manual alignment assistance let all three photos run. Protection saves more writing than the baseline, but still erases parts of letters. Raw wins on all three photos.

Left: raw. Middle: baseline. Right: foreground protection.

![Capture 1](front-01.jpg)

<details>
<summary>Other two photos</summary>

![Capture 2](front-02.jpg)

![Capture 3](front-03.jpg)

</details>

[Method and reproduction](DETAILS.md) | [Full scores](summary.json) | [Summary](../README.md)
