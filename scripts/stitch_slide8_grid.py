import json, os
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "results/slide8_visuals"

def load_font(size):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

FONT_TITLE = load_font(22)
FONT_LINE1 = load_font(18)
FONT_LINE2 = load_font(17)

ROWS = [
    {
        "tag": "exp1",
        "title": "Exp. 1: Asymmetric T-zone + Reflective Glasses + Camera Contamination (Episode 4)",
        "ep_file": "results/exp1_glasses_contam_finalDC/episodes.jsonl",
        "episode_id": 4,
        "steps": [(0, "step0_init"), (1, "step_mid"), (2, "step_best")],
    },
    {
        "tag": "exp2",
        "title": "Exp. 2: Asymmetric T-zone Only + Camera Contamination (Episode 2)",
        "ep_file": "results/exp2_noglasses_contam_finalDC/episodes.jsonl",
        "episode_id": 2,
        "steps": [(0, "step0_init"), (3, "step_mid"), (5, "step_best")],
    },
]

row_blocks = []
for row in ROWS:
    with open(row["ep_file"]) as f:
        eps = [json.loads(line) for line in f if json.loads(line).get("policy") == "learned"]
    ep = next(e for e in eps if e["episode_id"] == row["episode_id"])

    cards = []
    for st_idx, role in row["steps"]:
        img_path = os.path.join(OUT_DIR, f"{row['tag']}_{role}_s{st_idx}.png")
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"Missing rendered image: {img_path}")
        im = Image.open(img_path).convert("RGB")
        st = ep["trace"][st_idx]

        d_str = f"{st['det_score']:.3f}" if st.get("det_score") is not None else "N/A"
        c_str = f"{st['top1']:.3f}" if st.get("top1") is not None else "N/A"
        g_str = f"{st['glare']:.3f}" if st.get("glare") is not None else "N/A"
        acc_str = "ACCEPTED" if st.get("accepted") else "REJECTED"

        w, h = im.size
        card = Image.new("RGB", (w, h + 72), (24, 28, 36))
        card.paste(im, (0, 72))
        draw = ImageDraw.Draw(card)
        draw.text(
            (12, 10),
            f"Step {st_idx} | az={st['az']:.1f} deg, el={st['el']:.1f} deg [{acc_str}]",
            fill=(110, 255, 145) if st.get("accepted") else (255, 215, 105),
            font=FONT_LINE1,
        )
        draw.text(
            (12, 40),
            f"D_t = {d_str}   |   C_t = {c_str}   |   G_t = {g_str}",
            fill=(175, 230, 255),
            font=FONT_LINE2,
        )
        cards.append(card)

    cw, ch = cards[0].size
    row_w = cw * 3 + 24
    row_h = ch + 48
    block = Image.new("RGB", (row_w, row_h), (14, 17, 23))
    rdraw = ImageDraw.Draw(block)
    rdraw.text((12, 12), row["title"], fill=(255, 255, 255), font=FONT_TITLE)
    for idx, c in enumerate(cards):
        block.paste(c, (idx * (cw + 12), 48))
    row_blocks.append(block)

bw, bh = row_blocks[0].size
canvas = Image.new("RGB", (bw, bh * 2 + 18), (14, 17, 23))
canvas.paste(row_blocks[0], (0, 0))
canvas.paste(row_blocks[1], (0, bh + 18))

out_grid = os.path.join(OUT_DIR, "SLIDE8_GRID_2x3.png")
canvas.save(out_grid)
print(f"[SUCCESS] Saved 2x3 grid: {out_grid} ({canvas.size[0]}x{canvas.size[1]})")
