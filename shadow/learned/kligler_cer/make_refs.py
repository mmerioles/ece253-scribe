"""Reference text and line boxes for the 3 pages of Kligler et al.'s test split, typed from the shadow-free
targets. Every photo of a page was shot from the same tripod position and shares one target, so one set of
boxes per page serves all its photos (and every method's output, which keeps the photo's size).

    uv run --group shadow python shadow/learned/kligler_cer/make_refs.py

Writes refs/<page>.txt (one line of text per box) and refs/<page>.boxes.json ([left, top, right, bottom] as
fractions of the image), the format main.py's read_inputs() expects. Boxes are given here in target pixels.
Page natiCHW03 is mostly Japanese, which TrOCR cannot read, and its colour names are printed, not handwritten.
Its handwritten pen sizes ("0.5mm") were tried and dropped: TrOCR misreads them even on the shadow-free target
(61 % CER, e.g. "0.4mm" -> "different"), so they would measure the reader, not the shadow. Only its title is used.
"""
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
TARGETS = HERE.parents[1] / "third_party/kligler/test/target"

PAGES = {
    "natiCHW01": [  # notebook page on grid paper
        ("Office Supply Geek.com", (600, 120, 1950, 310)),
        ("Pilot Hi-Tec-C Coleto Multi Pen (5 Color)", (380, 420, 2690, 600)),
        ("-375 for the body from Jetpens.com", (690, 715, 2500, 895)),
        ("-Refills are $2.00 each and available in", (690, 885, 2780, 1015)),
        (".3mm, .4mm, and .5mm in various colors", (930, 1070, 2680, 1190)),
        ("-Blue .5mm", (690, 1330, 1380, 1455)),
        ("-Orange .5mm", (690, 1500, 1370, 1625)),
        ("-Green .5mm", (690, 1640, 1380, 1750)),
        ("-Purple .5mm", (690, 1770, 1390, 1895)),
        ("-Red .3mm", (690, 1910, 1390, 2015)),
        ("Writing Sample in Doane Paper Idea Journal", (460, 2200, 2610, 2385)),
    ],
    "natiCHW02": [  # classroom chart: one box per written line in each cell
        ("Measurement", (370, 165, 1240, 350)),
        ("Name", (40, 525, 390, 660)),
        ("What it", (420, 462, 760, 560)),
        ("means", (460, 555, 760, 650)),
        ("Tools to", (850, 475, 1135, 560)),
        ("measure", (850, 560, 1135, 650)),
        ("Units of", (1265, 395, 1620, 505)),
        ("measurement", (1260, 505, 1770, 600)),
        ("Length", (15, 790, 395, 940)),
        ("measuring", (420, 690, 765, 780)),
        ("how long", (425, 768, 785, 855)),
        ("something is", (420, 853, 835, 945)),
        ("from end to", (420, 940, 805, 1018)),
        ("end", (480, 1013, 620, 1092)),
        ("ruler", (840, 700, 1015, 780)),
        ("measuring", (840, 808, 1120, 885)),
        ("tape", (855, 885, 1015, 972)),
        ("yard stick", (845, 990, 1120, 1070)),
        ("inches = in.", (1255, 705, 1635, 785)),
        ("feet = ft.", (1255, 780, 1560, 852)),
        ("yard = yd.", (1255, 850, 1565, 930)),
        ("centimeter = cm.", (1200, 922, 1745, 992)),
        ("Capacity", (15, 1268, 405, 1400)),
        ("measuring", (425, 1128, 740, 1212)),
        ("how much", (435, 1200, 775, 1288)),
        ("a container", (435, 1290, 775, 1376)),
        ("can hold", (445, 1374, 740, 1456)),
        ("inside", (505, 1455, 690, 1525)),
        ("measuring", (843, 1130, 1120, 1215)),
        ("cup", (870, 1205, 995, 1288)),
        ("gallon jug", (848, 1365, 1150, 1465)),
        ("gallon = gal.", (1320, 1128, 1695, 1208)),
        ("quart = qt.", (1312, 1228, 1660, 1312)),
        ("pint = pt.", (1315, 1336, 1605, 1416)),
        ("cup = c.", (1327, 1434, 1565, 1497)),
        ("ounce = oz.", (1345, 1500, 1660, 1578)),
        ("Weight", (25, 1790, 370, 1932)),
        ("measuring", (435, 1647, 775, 1732)),
        ("how heavy", (435, 1736, 805, 1820)),
        ("an object", (450, 1825, 800, 1908)),
        ("is", (540, 1920, 635, 1990)),
        ("balance", (845, 1652, 1065, 1728)),
        ("scale", (875, 1720, 1040, 1788)),
        ("scale", (885, 1945, 1045, 2022)),
        ("ounces = oz.", (1255, 1655, 1615, 1732)),
        ("pounds = lbs.", (1255, 1744, 1640, 1820)),
        ("tons", (1262, 1832, 1395, 1908)),
        ("gram = g.", (1258, 1938, 1540, 2006)),
        ("kilogram = kg.", (1255, 2026, 1645, 2110)),
    ],
    "natiCHW03": [  # pen refill list: only the handwritten title (see the docstring)
        ("Hi-TEC-C COLETO", (190, 45, 1255, 145)),
    ],
}


def main():
    out = HERE / "refs"
    out.mkdir(exist_ok=True)
    for page, lines in PAGES.items():
        W, H = Image.open(TARGETS / f"{page}_01.jpg").size
        boxes = [[round(l / W, 4), round(t / H, 4), round(r / W, 4), round(b / H, 4)] for _, (l, t, r, b) in lines]
        (out / f"{page}.txt").write_text("\n".join(s for s, _ in lines) + "\n", encoding="utf-8")
        (out / f"{page}.boxes.json").write_text(json.dumps(boxes, indent=1), encoding="utf-8")
        print(f"{page}: {len(lines)} lines, {sum(len(s) for s, _ in lines)} characters ({W}x{H})")


if __name__ == "__main__":
    main()
