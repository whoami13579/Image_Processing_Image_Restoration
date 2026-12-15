"""Build the Traditional Chinese PDF from Markdown and verified local results."""

import argparse
from html import escape
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from image_restoration.algorithms import METHODS
from image_restoration.artifacts import PDF_NAME, pdf_subject, read_student, verify_report_evidence, verify_results
from image_restoration.metrics import format_psnr

ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#1e2e40")
NAVY = colors.HexColor("#163b58")
MUTED = colors.HexColor("#50667a")
PALE = colors.HexColor("#eef3f8")
CONTENT = A4[0] - 92
def register_fonts(regular: Path | None, bold: Path | None):
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    regular = regular or fonts / "msjh.ttc"
    bold = bold or (fonts / "msjhbd.ttc" if regular == fonts / "msjh.ttc" else regular)
    for name, file in (("TC", regular), ("TC-Bold", bold)):
        if not file.is_file():
            raise ValueError("Provide a Traditional Chinese TrueType font with --font and optional --bold-font.")
        pdfmetrics.registerFont(TTFont(name, str(file), subfontIndex=0))
    pdfmetrics.registerFontFamily("TC", normal="TC", bold="TC-Bold", italic="TC", boldItalic="TC-Bold")


def layout_styles():
    body = ParagraphStyle("Body", fontName="TC", fontSize=10.3, leading=17, wordWrap="CJK",
                          textColor=INK, spaceAfter=7)
    return {
        "body": body,
        "h2": ParagraphStyle("H2", parent=body, fontName="TC-Bold", fontSize=19, leading=26,
                             spaceAfter=13, keepWithNext=True, textColor=NAVY),
        "h3": ParagraphStyle("H3", parent=body, fontName="TC-Bold", fontSize=12, leading=18,
                             spaceBefore=8, keepWithNext=True, textColor=NAVY),
        "title": ParagraphStyle("Title", parent=body, fontName="TC-Bold", fontSize=27,
                                leading=39, spaceAfter=19, textColor=NAVY),
        "caption": ParagraphStyle("Caption", parent=body, fontSize=8.1, leading=12, textColor=MUTED),
        "cell": ParagraphStyle("Cell", parent=body, fontSize=8.3, leading=10.5, spaceAfter=0),
        "head": ParagraphStyle("Head", parent=body, fontName="TC-Bold", fontSize=8.3,
                               leading=10.5, textColor=colors.white, spaceAfter=0),
        "code": ParagraphStyle("Code", fontName="Courier", fontSize=8.5, leading=12,
                               textColor=NAVY, leftIndent=14, spaceAfter=9, spaceBefore=3),
    }


def rich(text):
    return re.sub(r"`([^`]+)`", r"<font color='#163b58'>\1</font>", escape(text))


def make_table(rows, styles, widths=None):
    widths = widths or [1 / len(rows[0])] * len(rows[0])
    cells = [[Paragraph(rich(str(cell)), styles["head" if i == 0 else "cell"])
              for cell in row] for i, row in enumerate(rows)]
    table = Table(cells, colWidths=[w * CONTENT for w in widths], repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, -1), (-1, -1), .4, PALE),
    ]))
    return table


def figure(path: Path, max_height: float):
    with PillowImage.open(path) as image:
        ratio = min(CONTENT / image.width, max_height / image.height)
        return Image(str(path), width=image.width * ratio, height=image.height * ratio)


def image_story(name, outputs, record, styles):
    stem = Path(name).stem
    names = {"degraded": "退化影像", "inverse": "直接反濾波與低通濾波", "wiener": "維納濾波"}
    rows = [["方法", "MSE", "PSNR (dB)", "飽和 (%)", "耗時 (ms)"]]
    for method, m in record["metrics"].items():
        runtime = record["runtime_ms"].get(method)
        rows.append([names[method], f"{m['mse']:.3f}", format_psnr(m["psnr_db"]),
                     f"{m['saturated_pct']:.3f}", f"{runtime:.2f}" if runtime is not None else "-"])
    gain = record["metrics"]["wiener"]["psnr_db"] - record["metrics"]["inverse"]["psnr_db"]
    p = record["parameters"]
    lp = filter_name(p)
    return [
        figure(outputs / "comparisons" / f"{stem}_comparison.png", 355),
        Paragraph("圖 1　原圖、退化圖與兩種復原圖，灰階顯示範圍均為 0 至 255。", styles["caption"]),
        figure(outputs / "spectra" / f"{stem}_spectrum.png", 160),
        Paragraph("圖 2　退化影像的中心化頻譜，以及 v = 0 橫切線的四項振幅響應。", styles["caption"]),
        make_table(rows, styles, [.38, .14, .16, .16, .16]),
        Spacer(1, 6),
        Paragraph(rich(f"{lp}，D0 = {p['cutoff']:g} bins，Wiener K = {p['wiener_k']:g}。"
                       f"共同正向 FFT 與退化響應 {record['runtime_ms']['shared_fft_model']:.2f} ms。"
                       f"維納法相對直接反濾波的 PSNR 差值為 {gain:+.3f} dB。"), styles["caption"]),
    ]


def filter_name(p):
    if p["low_pass"] == "butterworth":
        return f"Butterworth n={p['order']}"
    return p["low_pass"].title()


def dynamic_blocks(results, outputs, fit, trials, styles):
    records = results["images"]
    floor = fit["floor_sensitivity"]
    calibration = [["影像", "個別 k × 10³", "共用 k 預測 MSE", "殘差標準差", "端點像素 (%)"]]
    selection = [["影像", "低通濾波器", "D0 (bins)", "Wiener K", "預測雜訊 σ（反濾波）"]]
    metric_table = [["影像", "退化 MSE", "退化 dB", "反濾波 MSE", "反濾波 dB", "維納 MSE", "維納 dB"]]
    families = [["影像", "Ideal", "Butterworth", "Gaussian"]]
    for name, row in records.items():
        m = floor["images"][name]
        q = m["pooled"]
        calibration.append([name, f"{m['k'] * 1000:.6f}", f"{q['noiseless_prediction_mse']:.3f}",
                            f"{q['interior_residual_std']:.3f}", f"{q['observed_saturation_pct']:.3f}"])
        p = row["parameters"]
        sweep = trials["images"][name]["inverse"]
        selection.append([name, filter_name(p), f"{p['cutoff']:g}", f"{p['wiener_k']:g}",
                          f"{sweep['selected']['noise_gain_std']:.2f}"])
        families.append([name, *(format_psnr(sweep["families"][kind]["psnr_db"])
                                 for kind in ("ideal", "butterworth", "gaussian"))])
        metric_table.append([name, *(value for key in ("degraded", *METHODS)
                                     for value in (f"{row['metrics'][key]['mse']:.2f}",
                                                   format_psnr(row["metrics"][key]["psnr_db"])))])
    fits = (f"四組共用 k 的截尾模型估計值為 {floor['pooled_k']:.12f}，採四捨五入時為 "
            f"{fit['pooled_k']:.12f}。共用與個別 k 的概似比統計量為 {floor['likelihood_ratio']:.3f}，"
            f"獨立像素假設下，以卡方分布的三個自由度近似，p 值為 {floor['nominal_chi_square_p']:.3f}。"
            "資料支持採用單一共用值；此檢驗仍受雜訊獨立性假設限制。")
    nll_gain = sum(fit["images"][name]["pooled"]["negative_log_likelihood"]
                   - floor["images"][name]["pooled"]["negative_log_likelihood"] for name in records)
    residuals = [row["pooled"]["interior_residual_mean"] for row in floor["images"].values()]
    quantization = (f"截尾模型使共用 k 的負對數概似總和下降 {nll_gain:.1f}。"
                    f"在預測灰階 35 至 220 的區域，量化後的平均殘差介於 "
                    f"{min(residuals):.3f} 至 {max(residuals):.3f}，與向下取整約減少半階相符。"
                    "兩種量化模型的 k 極接近，因此對量化假設的敏感度低。")
    gains = [row["metrics"]["wiener"]["psnr_db"] - row["metrics"]["inverse"]["psnr_db"]
             for row in records.values()]
    total = results["processing_seconds"]
    discussion = (f"維納法相對直接反濾波的 PSNR 差值介於 {min(gains):+.3f} 至 {max(gains):+.3f} dB。"
                  f"以本次資料及候選參數計，維納法有 {sum(g > 0 for g in gains)} 組 PSNR 較高。"
                  f"本機批次包含解碼、驗證、復原、圖表及輸出，耗時 {total:.2f} 秒。")
    blocks = {
        "fit": [Paragraph(rich(fits), styles["body"]), make_table(calibration, styles), Spacer(1, 8),
                Paragraph(rich(quantization), styles["body"])],
        "selection": [make_table(selection, styles, [.14, .24, .15, .19, .28]), Spacer(1, 8)],
        "families": [make_table(families, styles), Spacer(1, 8)],
        "metrics": [make_table(metric_table, styles), Spacer(1, 8)],
        "discussion": [Paragraph(rich(discussion), styles["body"])],
    }
    blocks.update({f"image:{name}": image_story(name, outputs, row, styles) for name, row in records.items()})
    return blocks


def markdown_story(lines, styles, blocks):
    story = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        if line == "<!-- page -->":
            story.append(PageBreak())
        elif line == "<!-- compact -->":
            styles = {**styles, "body": ParagraphStyle("CompactBody", parent=styles["body"],
                                                      leading=16, spaceAfter=3)}
        elif line.startswith("### "):
            story.append(Paragraph(rich(line[4:]), styles["h3"]))
        elif line.startswith("## "):
            story.append(Paragraph(rich(line[3:]), styles["h2"]))
        elif re.fullmatch(r"https://\S+", line):
            url = escape(line)
            story.append(Paragraph(f'<link href="{url}" color="{NAVY.hexval()}">{url}</link>', styles["body"]))
        elif line == "```":
            code = []
            while index < len(lines) and lines[index].strip() != "```":
                code.append(lines[index])
                index += 1
            if index == len(lines):
                raise ValueError("Unclosed Markdown code block.")
            index += 1
            story.append(Preformatted("\n".join(code), styles["code"]))
        elif line.startswith("|"):
            rows = []
            while True:
                cells = [cell.strip() for cell in line.strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                    rows.append(cells)
                if index == len(lines) or not lines[index].strip().startswith("|"):
                    break
                line = lines[index].strip()
                index += 1
            story.append(KeepTogether([make_table(rows, styles), Spacer(1, 6)]))
        elif line.startswith("{{") and line.endswith("}}"):
            story.extend(blocks[line[2:-2]])
        else:
            story.append(Paragraph(rich(line), styles["body"]))
    return story


def footer(canvas, doc):
    if doc.page == 1:
        return
    canvas.setStrokeColor(PALE)
    canvas.line(46, 39, A4[0] - 46, 39)
    canvas.setFont("TC", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(46, 26, "影像處理作業三  /  IMAGE RESTORATION")
    canvas.drawRightString(A4[0] - 46, 26, str(doc.page))


def build(project, inputs, outputs, config, student_file, target, font=None, bold_font=None):
    results = verify_results(project, inputs, outputs, config)
    fit, trials, _ = verify_report_evidence(project, outputs, results)
    student = read_student(student_file)
    register_fonts(font, bold_font)
    styles = layout_styles()
    source = (project / "report/report.md").read_text(encoding="utf-8").splitlines()
    if not source or not source[0].startswith("# "):
        raise ValueError("Start report.md with a Markdown level-one title.")
    title = source[0][2:]
    cover = [Spacer(1, 120), Paragraph("IMAGE PROCESSING  /  HOMEWORK 03", styles["caption"]),
             Paragraph(rich(title), styles["title"]), Paragraph("Image Restoration", styles["h2"]), Spacer(1, 32)]
    for label, value in [("姓名", student["name"]), ("學號", student["student_id"])]:
        cover.append(Paragraph(rich(f"{label}　{value}"), styles["body"]))
    cover.append(PageBreak())
    story = cover + markdown_story(source[1:], styles, dynamic_blocks(results, outputs, fit, trials, styles))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        staged = Path(temporary) / target.name
        doc = SimpleDocTemplate(str(staged), pagesize=A4, leftMargin=46, rightMargin=46,
                                topMargin=42, bottomMargin=48, title=title, author=student["name"],
                                subject=pdf_subject(project, outputs, student_file))
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        staged.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "HW3_test_image")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/selected.json")
    parser.add_argument("--student-file", type=Path, default=ROOT / "report/student.json")
    parser.add_argument("--output", type=Path, default=ROOT / "report" / PDF_NAME)
    parser.add_argument("--font", type=Path)
    parser.add_argument("--bold-font", type=Path)
    args = parser.parse_args()
    try:
        build(ROOT, args.input, args.outputs, args.config, args.student_file, args.output, args.font, args.bold_font)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Report unavailable: {error}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
