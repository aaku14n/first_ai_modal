"""Plot alignment diagnostics for 20 seeded training clips. No evaluation material."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[1] / "artifacts/syspin-hi-f-10h-e4/combined"
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def render(out=OUT, *, recovered=False):
    ids = json.loads((out / "map-ids.json").read_text())
    assert len(ids) == len(set(ids)) == (5 if recovered else 20)
    folder = out / "maps"
    folder.mkdir(exist_ok=True)
    overview = Image.new("RGB", (1220, 2250) if recovered else (1500, 1530), "#f3f6fa")
    heading = ImageDraw.Draw(overview)
    heading.text(
        (18, 9),
        "E4   /   CTC alignment    •    Five recovered clips"
        if recovered
        else "E4   /   CTC phoneme alignment    •    20 training samples",
        font=ImageFont.truetype(FONT, 24),
        fill="#112441",
    )
    heading.text(
        (18, 43),
        "Time runs left to right. Cyan shows probability, gold shows the path. Mel spectra below.",
        font=ImageFont.truetype(FONT, 17),
        fill="#384f64",
    )
    with np.load(out / "review-maps.npz", allow_pickle=False) as store:
        for i, k in enumerate(ids):
            mel, scores, ends = [store[str(i) + a] for a in ("mel", "scores", "ends")]
            width = 1440
            tile = Image.new("RGB", (width, 540), "white")
            d = ImageDraw.Draw(tile)
            label = k.split("_f_")[-1]
            d.text(
                (12, 6),
                f"{i + 1:02}    {label}     /     {len(ends)} sounds      /      {ends[-1] / 100:.2f} s",
                fill="#152a42",
                font=ImageFont.truetype(FONT, 42),
            )

            def band(a, scale, y, h, tile=tile, width=width):
                color = np.array([11, 25, 45]) + np.clip(a, 0, 1)[:, :, None] * np.array(scale)
                tile.paste(
                    Image.fromarray(color.astype("uint8")).resize((width, h), Image.Resampling.NEAREST),
                    (0, y),
                )

            band(np.sqrt(scores), [46, 214, 185], 60, 315)
            band((mel[::-1] + 1.55) / 3.1, [196, 198, 193], 380, 155)
            start = 0
            for j, end in enumerate(ends):
                x0, x1 = [int(x * width / scores.shape[1]) for x in (start, end)]
                y = 60 + int((j + 0.5) * 315 / len(ends))
                d.line((x0, y, x1, y), fill="#ffc85c", width=2)
                d.line((x1, 380, x1, 398), fill="#f6b651", width=1)
                if end - start < 2:
                    d.line((x0, 379, x1, 379), fill="#ec4155", width=6)
                start = end
            tile.save(folder / f"{i + 1:02}.png")
            if recovered:
                overview.paste(tile.resize((1152, 432), Image.Resampling.LANCZOS), (34, 76 + i * 434))
                if i == 4:
                    overview.save(out / "recovered.png")
                continue
            overview.paste(
                tile.resize((732, 273), Image.Resampling.LANCZOS),
                (11 + 746 * (i % 2), 80 + 288 * ((i % 10) // 2)),
            )
            if i in [9, 19]:
                overview.save(out / f"alignment-review-{i // 10 + 1}.png")
                overview.paste("#f3f6fa", (0, 75, 1500, 1530))


if __name__ == "__main__":
    render()
