"""把 SpinQuant 论文 Figure 连同 figcaption 一起渲染成截图。

用途：正文引用论文图时，截图自带论文原 caption（Figure 号 + 说明文字），
而不是裸图。图源 arXiv:2405.16406 HTML 版，nonexclusive-distrib 许可，
此处为浏览器渲染后的截图，未改动图像内容。

流程：
1. 抓 https://arxiv.org/html/2405.16406v3 → 抽 figure 的 img src 与 figcaption
2. 下载 img 到 figures/raw/
3. 用无头 Chrome 把「<img> + figcaption」渲染成 PNG 截图

运行：python3 paper_figure_screenshots.py
依赖：curl（走代理）、Google Chrome、PIL（仅用于探测尺寸）
输出：figures/raw/spinquant_figure{1,2}_screenshot.png（含论文原始 figcaption）
      <本站 assets/img/quant>/spinquant_figure{1,2}_screenshot.png（需手工复制）
"""

import html
import json
import pathlib
import re
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE / "figures" / "raw"
FIG.mkdir(parents=True, exist_ok=True)

PAPER_ID = "2405.16406"
PAPER_VER = "v3"
HTML_URL = f"https://arxiv.org/html/{PAPER_ID}{PAPER_VER}"
IMG_BASE = f"https://arxiv.org/html/{PAPER_ID}{PAPER_VER}"
CACHE = HERE / "figures" / f"paper_{PAPER_ID}{PAPER_VER}.html"

# 目标 figure：id -> (img src 文件名, 输出名)
TARGETS = {
    "S1.F1": ("01_overall_diagram_fig.png", "spinquant_figure1_screenshot.png"),
    "S2.F2": ("11_A_distribution_before_after_R_fig.png", "spinquant_figure2_screenshot.png"),
}


def fetch_html():
    if CACHE.exists() and CACHE.stat().st_size > 100000:
        return CACHE.read_text(encoding="utf-8", errors="ignore")
    out = subprocess.run(
        ["curl", "-sSL", "--max-time", "90", "--proxy", "http://127.0.0.1:7890",
         "--noproxy", "", HTML_URL], capture_output=True
    )
    text = out.stdout.decode("utf-8", errors="ignore")
    CACHE.write_text(text, encoding="utf-8")
    return text


def extract(s, fid):
    m = re.search(r'<figure[^>]*id="' + re.escape(fid) + r'"[^>]*>(.*?)</figure>', s, re.S)
    if not m:
        raise RuntimeError(f"figure {fid} not found")
    blk = m.group(1)
    cap = re.search(r'<figcaption[^>]*>(.*?)</figcaption>', blk, re.S)
    if not cap:
        raise RuntimeError(f"figcaption {fid} not found")
    text = re.sub(r'<[^>]+>', '', cap.group(1))
    text = html.unescape(text)
    return re.sub(r'\s+', ' ', text).strip()


def fetch_img(src, dst):
    if dst.exists() and dst.stat().st_size > 5000:
        return
    subprocess.run(
        ["curl", "-sSL", "--max-time", "60", "--proxy", "http://127.0.0.1:7890",
         "--noproxy", "", "-o", str(dst), f"{IMG_BASE}/{src}"], check=False
    )


def png_size(p):
    with open(p, "rb") as f:
        f.read(16)
        import struct
        return struct.unpack(">II", f.read(8))


def render(img_path, caption, out_path):
    """用无头 Chrome 把图和 caption 渲染成一张 PNG。img 必须写绝对 file:// 路径。"""
    w, h = png_size(img_path)
    cap_h = 120 if len(caption) > 200 else 80
    page = HERE / f"_render_{out_path.stem}.html"
    cap_html = html.escape(caption)
    page.write_text(
        f'<html><head><meta charset="utf-8"><style>'
        f'body{{margin:0;background:#fff;font-family:"PingFang SC",Arial,sans-serif;'
        f'display:flex;justify-content:center}}'
        f'.box{{width:{w}px}}img{{width:{w}px;display:block}}'
        f'.cap{{font-size:15px;line-height:1.5;color:#222;margin-top:10px}}'
        f'</style></head><body><div class="box">'
        f'<img src="file://{img_path}">'
        f'<div class="cap">{cap_html}</div></div></body></html>',
        encoding="utf-8",
    )
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    # 每次用唯一 profile 目录，避免残留 Chrome 进程占用导致
    # "Multiple targets are not supported in headless mode" 且截图静默失败
    import tempfile
    profile = tempfile.mkdtemp(prefix="chrome-paper-")
    subprocess.run(
        [chrome, "--headless=new", "--no-sandbox", "--allow-file-access-from-files",
         f"--user-data-dir={profile}",
         "--virtual-time-budget=6000",
         f"--screenshot={out_path}", f"--window-size={w},{h+cap_h}",
         f"file://{page}"], capture_output=True, check=False
    )
    page.unlink(missing_ok=True)


def main():
    s = fetch_html()
    for fid, (src, outname) in TARGETS.items():
        cap = extract(s, fid)
        raw = FIG / src
        fetch_img(src, raw)
        out = FIG / outname
        render(raw, cap, out)
        print(f"[OK] {fid} -> {out} ({out.stat().st_size} bytes) | caption: {cap[:80]}...")


if __name__ == "__main__":
    main()
