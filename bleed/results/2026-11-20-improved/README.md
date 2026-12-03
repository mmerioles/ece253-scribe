# Main dataset

**Foreground protection cuts OCR error roughly in half versus the baseline.**

28 photos, 280 text lines. Lower CER is better.

| Method | OCR error (CER) |
| --- | ---: |
| Raw | 98.7% |
| Rowley-Brooke baseline | 53.6% |
| + Foreground protection | **26.8%** |

Improved on all 28 photos. Some missing strokes and background ink remain.

Sheet05 failed automatic alignment. Its [assisted experiment](../sheet05-assisted/README.md) is excluded here.

## Example

Left: raw. Middle: baseline. Right: foreground protection.

![Sheet04](sheet04.png)

<details>
<summary>More examples</summary>

![Sheet01](sheet01.png)

![Sheet02](sheet02.png)

![Sheet03](sheet03.png)

![Sheet06](sheet06.png)

![Sheet07](sheet07.png)

![Sheet08](sheet08.png)

![Sheet09](sheet09.png)

![Sheet10](sheet10.png)

</details>

[All numbers and details](DETAILS.md) | [Full results](summary.json) | [Run instructions](../../BATCH.md)
