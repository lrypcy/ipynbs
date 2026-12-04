"""把 SpinQuant 两张宽论文截图重排成窄栏竖版，便于博客正文 1:1 显示。

背景：原截图 Figure1 1841px、Figure2 1244px 宽，博客正文栏约 610px，
等比缩放后左右子图文字不可读。这里把子区域按逻辑顺序竖排到 600px 宽，
保证正文里 1:1 不缩放，内容仍是论文原图 + 原 caption、未改动。

运行：~/Software/miniconda3/bin/python reflow_figures.py
依赖：PIL
输入：figures/raw/spinquant_figure{1,2}_screenshot.png
输出：figures/raw/spinquant_figure{1,2}_narrow.png
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RAW = HERE / "figures" / "raw"
OUT_W = 600
PAD = 8
BG = (255, 255, 255)


def font(size):
    for p in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def fit(img, width):
    w, h = img.size
    return img.resize((width, round(h * width / w)), Image.LANCZOS)


def wrap(text, fnt, width, draw):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=fnt) <= width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def stack(path, crops, caption, out):
    im = Image.open(path).convert("RGB")
    cap_font = font(15)
    tmp = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    cap_lines = wrap(caption, cap_font, OUT_W - 2 * PAD, tmp)
    cap_h = len(cap_lines) * 20 + 12

    parts = [fit(im.crop(box), OUT_W - 2 * PAD) for box in crops]
    total_h = sum(p.height for p in parts) + PAD * (len(parts) + 1) + cap_h
    canvas = Image.new("RGB", (OUT_W, total_h), BG)
    draw = ImageDraw.Draw(canvas)
    y = PAD
    for p in parts:
        canvas.paste(p, (PAD, y))
        y += p.height + PAD
    for line in cap_lines:
        draw.text((PAD, y), line, fill=(30, 30, 30), font=cap_font)
        y += 20
    canvas.save(out, optimize=True)
    print(f"[OK] {out.name} {canvas.size}")


def main():
    # Figure 1 原图 1841x701（截图下方另有 caption 区，裁掉只用原图）
    f1 = RAW / "spinquant_figure1_screenshot.png"
    cap1 = (
        "Figure 1: Overall diagram of rotation. (a) The residual stream can be rotated in the "
        "transformer network, resulting in numerically equivalent floating point networks before "
        "and after rotation. The rotated activations exhibit fewer outliers and are easier to "
        "quantize. (b) & (c) The rotation matrix can be integrated with the corresponding weight "
        "matrices and we further define R2, R3, and R4 for reducing outliers inside the block."
    )
    # (a) 整体流程 / (b) attention 分支 / (c) FFN 分支 / 图例
    # (b) 框 x=0..980、(c) 框 x=1000..1841，中间约 20px 空隙
    stack(f1, [(0, 0, 1841, 185), (0, 185, 985, 535), (1000, 185, 1841, 535), (0, 535, 1841, 701)],
          cap1, RAW / "spinquant_figure1_narrow.png")

    # Figure 2 原图 1244x305，四个 3D 子图横排，等分后 2x2 竖排
    f2 = RAW / "spinquant_figure2_screenshot.png"
    cap2 = (
        "Figure 2: Activation distribution in LLaMA-2 7B model before and after rotation. "
        "Outliers exist in particular channels before rotation. Since channel-wise quantization "
        "is not supported in most hardware, outlier removal using rotation enables accurate "
        "token-wise or tensor-wise quantization."
    )
    # 四个子图等分；每幅带上方的 (a)(b)(c)(d) 标签区
    w, h = 1244, 305
    seg = w // 4
    crops2 = [(i * seg, 0, (i + 1) * seg, h) for i in range(4)]
    # 2x2 网格：把两行各自拼成一张再竖排
    im2 = Image.open(f2).convert("RGB")
    row1 = Image.new("RGB", (seg * 2, h), BG)
    row2 = Image.new("RGB", (seg * 2, h), BG)
    row1.paste(im2.crop(crops2[0]), (0, 0)); row1.paste(im2.crop(crops2[1]), (seg, 0))
    row2.paste(im2.crop(crops2[2]), (0, 0)); row2.paste(im2.crop(crops2[3]), (seg, 0))
    tmp1 = RAW / "_row1.png"; tmp2 = RAW / "_row2.png"
    row1.save(tmp1); row2.save(tmp2)
    stack(tmp1, [(0, 0, seg * 2, h)], "", RAW / "_r1.png")
    stack(tmp2, [(0, 0, seg * 2, h)], cap2, RAW / "_r2.png")
    r1 = Image.open(RAW / "_r1.png").convert("RGB")
    r2 = Image.open(RAW / "_r2.png").convert("RGB")
    grid = Image.new("RGB", (OUT_W, r1.height + r2.height - PAD), BG)
    grid.paste(r1, (0, 0)); grid.paste(r2, (0, r1.height - PAD))
    grid.save(RAW / "spinquant_figure2_narrow.png", optimize=True)
    print(f"[OK] spinquant_figure2_narrow.png {grid.size}")
    for t in (tmp1, tmp2, RAW / "_r1.png", RAW / "_r2.png"):
        t.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
