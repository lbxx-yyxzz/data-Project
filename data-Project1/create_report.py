"""根据已保存的实验结果生成两页 PDF 报告。"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "pdf" / "实验一报告.pdf"
REPO_URL = "https://github.com/lbxx-yyxzz/data-Project1"


def register_fonts() -> None:
    pdfmetrics.registerFont(
        TTFont("CJK", "/Library/Fonts/Arial Unicode.ttf")
    )
    pdfmetrics.registerFont(
        TTFont("CJK-Bold", "/System/Library/Fonts/STHeiti Medium.ttc", subfontIndex=0)
    )


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def header_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D8DEE9"))
    canvas.line(15 * mm, 12 * mm, 195 * mm, 12 * mm)
    canvas.setFont("CJK", 7.5)
    canvas.setFillColor(colors.HexColor("#667085"))
    canvas.drawString(15 * mm, 8 * mm, "当代人工智能实验一")
    canvas.drawRightString(195 * mm, 8 * mm, f"第 {doc.page} / 2 页")
    canvas.restoreState()


def result_table(results: pd.DataFrame, body: ParagraphStyle) -> Table:
    rows = [["模型", "参数", "Accuracy", "Macro-F1", "耗时(s)"]]
    display_names = {
        "LinearSVM": "Linear SVM",
        "LogisticRegression": "Logistic Regression",
        "MultinomialNB": "Multinomial NB",
    }
    for _, row in results.iterrows():
        params = json.loads(row["params"])
        key, value = next(iter(params.items()))
        rows.append(
            [
                display_names[row["model"]],
                f"{key}={value}",
                f"{row['accuracy']:.4f}",
                f"{row['macro_f1']:.4f}",
                f"{row['fit_predict_seconds']:.3f}",
            ]
        )
    table = Table(rows, colWidths=[43 * mm, 29 * mm, 29 * mm, 29 * mm, 25 * mm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "CJK"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.3),
                ("FONTNAME", (0, 0), (-1, 0), "CJK-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#143D59")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#E8F3F8")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C4CE")),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.7),
            ]
        )
    )
    return table


def class_table(report: dict, body: ParagraphStyle) -> Table:
    rows = [["类别", "Precision", "Recall", "F1", "Support"]]
    for label in map(str, range(10)):
        item = report[label]
        rows.append(
            [label, f"{item['precision']:.3f}", f"{item['recall']:.3f}",
             f"{item['f1-score']:.3f}", str(int(item["support"]))]
        )
    table = Table(rows, colWidths=[22 * mm, 30 * mm, 30 * mm, 30 * mm, 28 * mm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, -1), "CJK"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("FONTNAME", (0, 0), (-1, 0), "CJK-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#143D59")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F7FA")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D1D9")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
            ]
        )
    )
    return table


def build() -> None:
    register_fonts()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(ROOT / "outputs" / "validation_results.csv")
    report = json.loads((ROOT / "outputs" / "best_classification_report.json").read_text())
    confusion = pd.read_csv(ROOT / "outputs" / "best_confusion_matrix.csv", index_col=0)

    styles = getSampleStyleSheet()
    link = ParagraphStyle(
        "link", fontName="CJK", fontSize=8.5, leading=11, textColor=colors.HexColor("#175CD3"),
        spaceAfter=4, alignment=TA_LEFT,
    )
    title = ParagraphStyle(
        "title", fontName="CJK-Bold", fontSize=18, leading=22, textColor=colors.HexColor("#102A43"),
        alignment=TA_CENTER, spaceAfter=5,
    )
    subtitle = ParagraphStyle(
        "subtitle", fontName="CJK", fontSize=8.5, leading=11, textColor=colors.HexColor("#52606D"),
        alignment=TA_CENTER, spaceAfter=7,
    )
    h1 = ParagraphStyle(
        "h1", fontName="CJK-Bold", fontSize=11.5, leading=14, textColor=colors.HexColor("#143D59"),
        spaceBefore=5, spaceAfter=3,
    )
    body = ParagraphStyle(
        "body", fontName="CJK", fontSize=8.4, leading=12.2, textColor=colors.HexColor("#202B33"),
        alignment=TA_LEFT, spaceAfter=3,
    )
    note = ParagraphStyle(
        "note", fontName="CJK", fontSize=7.7, leading=10.5, textColor=colors.HexColor("#475467"),
        leftIndent=5, rightIndent=5, borderColor=colors.HexColor("#9CC5D7"), borderWidth=0.6,
        borderPadding=5, backColor=colors.HexColor("#F0F8FB"), spaceBefore=3, spaceAfter=4,
    )

    doc = BaseDocTemplate(
        str(OUT), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm,
        topMargin=13 * mm, bottomMargin=16 * mm, title="实验一 - 新闻文本分类",
        author="lbxx-yyxzz",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="report", frames=[frame], onPage=header_footer)])

    story = [
        p(f'代码仓库：<a href="{REPO_URL}" color="#175CD3">{REPO_URL}</a>', link),
        p("实验一：基于 TF-IDF 的新闻文本分类", title),
        p("十分类任务 | 分层验证 | 三类经典模型 | 随机种子 42", subtitle),
        p("摘要", h1),
        p(
            "本实验研究高维稀疏文本上不同线性分类器的效果。假设为：TF-IDF 能突出具有类别区分度的词项，"
            "而线性 SVM 在稀疏高维空间中应优于朴素贝叶斯和逻辑回归。在相同数据划分与特征下对比 11 组配置，"
            "最优线性 SVM（C=2.0）取得 0.9315 accuracy 和 0.9319 macro-F1，支持该假设。", body),
        p("一、数据与实验设置", h1),
        p(
            "训练集含 7,368 条新闻，类别 0-9 基本均衡；无标签测试集含 2,457 条。先以 8:2 按标签分层划分，"
            "得到 5,894 条训练样本和 1,474 条验证样本。TF-IDF 仅在训练子集拟合：lowercase，Unicode 重音处理，"
            "sublinear TF，max_df=0.95，min_df=2，一元+二元词组，最多 30,000 特征。主指标为 macro-F1，accuracy 用于同分破平局。", body),
        p(
            "<b>变量控制：</b>所有模型共用同一划分、TF-IDF 和硬件环境，只改变分类器与其核心正则参数。测试集不参与任何调参；"
            "验证完成后，才以全部 7,368 条有标签数据重新拟合最优方案并产生 prediction.csv。", note),
        p("二、模型与参数对比", h1),
        p(
            "Multinomial NB 以条件独立假设建模，alpha 控制加性平滑；线性 SVM 通过最大化分类间隔处理高维稀疏向量；"
            "逻辑回归直接优化多类对数损失。C 越大表示正则化越弱。表 1 为验证集全部结果（按 macro-F1 降序）。", body),
        result_table(results, body),
        p(
            "结果表明：SVM 的 C 从 0.1 增至 1.0 时 macro-F1 提升 1.30 个百分点，到 2.0 几乎饱和；"
            "逻辑回归随 C 增大持续改善，但最优值仍比 SVM 低 0.80 个百分点。NB 速度最快，但其条件独立假设限制了性能。", body),
        PageBreak(),
        p("三、分类性能与错误分析", h1),
        p(
            "表 2 展示最优线性 SVM 的分类别结果。类别 9、4、5 的 F1 分别为 0.993、0.983、0.980，说明其词汇特征鲜明；"
            "类别 2 最难（F1=0.819），类别 7 次之（F1=0.869）。", body),
        class_table(report, body),
        p(
            "<b>具体错误：</b>混淆矩阵中，类别 2 最常被分为类别 0 或 1（各 8 条），并有 6 条被分为类别 7；"
            "类别 7 有 10 条被分为类别 2，构成最显著的双向混淆。这表明这些类别共享较多主题词，单纯词频无法充分表达上下文和语义。", note),
        p("四、实验思考", h1),
        p(
            "<b>1. 为什么 SVM 和逻辑回归效果好？</b> TF-IDF 产生的向量维度高、大部分元素为零。"
            "文本类别在这种空间里通常近似线性可分，因此线性模型既能学到大量词项权重，又可通过正则化限制过拟合。"
            "SVM 直接优化间隔，在本数据上比概率损失略有优势。", body),
        p(
            "<b>2. MLP 能否继续提升？</b> 增加层数、神经元或迭代次数可增强表达能力，但 7,368 条样本相对 30,000 维特征并不充足，"
            "容易出现训练分数上升而验证分数下降。合理方案是配合 alpha、早停和降维，并在相同划分上做对照，而不是只比训练集。", body),
        p(
            "<b>3. TF-IDF 之外的表示。</b> 词袋模型简单但忽略全局稀有性；Word2Vec 可表达词的语义相似性，但聚合后会损失词序；"
            "BERT 产生上下文相关表示，有望减少类别 2/7 的混淆，但训练成本和复现要求更高。", body),
        p("五、结论、局限与可复现性", h1),
        p(
            "线性 SVM（C=2.0）在验证集上最优，证明经过适当正则化的线性决策边界适合 TF-IDF 文本。然而，本结论仅基于一次固定划分，"
            "尚未报告多随机种子波动；类别缺少语义名称，限制了内容级错误解释。后续应使用重复分层验证给出均值与方差，"
            "并对易混类别引入字符 n-gram 或预训练语义表示。代码保存了随机种子、完整参数、验证结果、分类报告与混淆矩阵，"
            "运行 <font name='Courier'>python draft_main.py</font> 即可复现。", body),
        Spacer(1, 3),
        p(
            "<b>最终方案：</b>使用全部有标签数据重新拟合相同 TF-IDF 和 Linear SVM（C=2.0），对 2,457 条无标签文本生成单列、无表头的 prediction.csv。", note),
    ]
    doc.build(story)


if __name__ == "__main__":
    build()
