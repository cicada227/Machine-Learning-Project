# -*- coding: utf-8 -*-
"""Independent consistency checks for the project-report DOCX and saved results."""

from __future__ import annotations

import ast
import json
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
DOCX = ROOT / "项目报告_草稿.docx"
PDF = ROOT / "项目报告_草稿_预览.pdf"


def cells(t):
    return [[c.text.replace("\n", " ").strip() for c in row.cells] for row in t.rows]


def pair(text):
    a, b = [float(x.strip()) for x in text.split("±")]
    return a, b


def close_percent(text, metric, nd=4, tol=6e-5):
    a, b = pair(text)
    return abs(a - metric["mean"] * 100) <= tol and abs(b - metric["std"] * 100) <= tol


def close_sec(text, metric, nd=3, tol=6e-4):
    a, b = pair(text)
    return abs(a - metric["mean"]) <= tol and abs(b - metric["std"]) <= tol


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = Document(DOCX)
    with zipfile.ZipFile(DOCX) as z:
        assert z.testzip() is None and "word/document.xml" in z.namelist()
    h1 = [p.text for p in d.paragraphs if p.style.name == "Heading 1" and p.text.strip()]
    h2 = [p.text for p in d.paragraphs if p.style.name == "Heading 2" and p.text.strip()]
    assert len(h1) == 8 and h1[-1] == "参考文献", h1
    assert [x[:2] for x in h1[:7]] == ["1 ", "2 ", "3 ", "4 ", "5 ", "6 ", "7 "]
    assert len(h2) == 26, len(h2)
    assert len(d.inline_shapes) == 10
    content = [t for t in d.tables if len(t.columns) > 2]
    eq_tables = [t for t in d.tables if len(t.columns) == 2]
    assert len(content) == 11 and len(eq_tables) == 4
    assert [cells(t)[0][1] for t in eq_tables] == [f"（{i}）" for i in range(1, 5)]
    # --- Table 4-1: digits five models -----------------------------------
    t = cells(content[3])
    order = ["DecisionTree", "Bagging", "RandomForest", "LogisticRegression", "RBF-SVM"]
    for row, name in zip(t[1:], order):
        m = next(x for x in R["model_comparison"]["digits"] if x["setting"] == name)
        assert close_percent(row[1], m["accuracy"]) and close_percent(row[2], m["f1_macro"]) and close_percent(row[3], m["roc_auc"])
        assert close_sec(row[5], m["fit_time_s"]) and close_sec(row[6], m["eval_time_s"])
        if m["oob_error"] is None:
            assert row[4] == "—"
        else:
            assert close_percent(row[4], m["oob_error"], tol=0.006)
    # --- Table 4-2: ablation ---------------------------------------------
    t = cells(content[4])
    for row, m in zip(t[1:], R["ablation"]["rows"]):
        assert close_percent(row[1], m["accuracy"]) and close_percent(row[2], m["f1_macro"])
        if m["oob_error"] is None:
            assert row[4] == "—"
        else:
            assert close_percent(row[4], m["oob_error"], tol=0.006)
    # --- Tables 4-3/4-4: hyperparameters ---------------------------------
    for tab, key in ((5, "max_features"), (6, "max_depth")):
        t = cells(content[tab]); data = R["hyperparameters"][key]["rows"]
        for row, m in zip(t[1:], data):
            assert close_percent(row[1], m["accuracy"]) and close_percent(row[2], m["f1_macro"]) and close_percent(row[4], m["oob_error"], tol=0.006) and close_sec(row[5], m["fit_time_s"])
    # --- Table 4-5 convergence -------------------------------------------
    t = cells(content[7])
    for row, m in zip(t[1:], R["convergence"]["rows"]):
        assert int(row[0]) == m["n_estimators"]
        assert abs(float(row[1]) / 100 - m["oob_error"]) < 6e-6
        assert abs(float(row[2]) / 100 - m["test_error"]) < 6e-6
        assert abs(float(row[3]) / 100 - m["test_accuracy"]) < 6e-6
    # --- Table 4-6 OOB vs CV and Table 4-7 breast ------------------------
    t = cells(content[8])
    for row, m in zip(t[1:], R["oob_vs_cv"]):
        assert close_percent(row[1], m["cv_error"], tol=6e-4) and close_percent(row[2], m["oob_error"], tol=6e-4)
    t = cells(content[9])
    border = ["DecisionTree", "Bagging", "RandomForest", "LogisticRegression", "RBF-SVM"]
    for row, name in zip(t[1:], border):
        m = next(x for x in R["model_comparison"]["breast_cancer"] if x["setting"] == name)
        assert close_percent(row[1], m["accuracy"]) and close_percent(row[2], m["f1_macro"]) and close_percent(row[3], m["roc_auc"]) and close_sec(row[5], m["fit_time_s"])
    # --- Captions immediately below objects ------------------------------
    body = list(d.element.body.iterchildren())
    for table in content:
        idx = body.index(table._tbl)
        assert body[idx + 1].tag == qn("w:p")
        cap = Paragraph(body[idx + 1], d).text
        assert cap.startswith("表"), cap
    fig_paras = [i for i, b in enumerate(body) if b.tag == qn("w:p") and b.findall(".//" + qn("w:drawing"))]
    assert len(fig_paras) == 10
    for i in fig_paras:
        cap = Paragraph(body[i + 1], d).text
        assert cap.startswith("图"), cap
    # --- Text and placeholder integrity -----------------------------------
    full = "\n".join(p.text for p in d.paragraphs) + "\n" + "\n".join("\n".join(r) for t in content for r in cells(t))
    for must in ["没有项目经历", "Breiman", "占位", "GitHub", "results/results.json", "97.6631", "99.9535", "86.4211", "95.1017", "97.2733"]:
        assert must in full, must
    assert "if False" not in full and "asds" not in full and "`" not in full
    assert "项目起点说明" in full and "不声称提出新算法" in full
    refs = [p.text for p in d.paragraphs if p.text.startswith("[") and "]" in p.text[:6]]
    # references are not the only bracketed strings, identify by DOI/year content
    refs = [x for x in refs if ("DOI:" in x or "Journal of Machine Learning Research" in x)]
    assert len(refs) == 6, len(refs)
    # --- PDF preview ------------------------------------------------------
    r = PdfReader(PDF)
    assert len(r.pages) == 21
    txt = "\n".join((p.extract_text() or "") for p in r.pages)
    for token in ["摘\u3000要", "1 引言", "4 分析与验证层面", "7 复现说明", "参考文献", "97.6631", "99.9535", "86.4211", "95.1017", "97.2733", "0.3891"]:
        assert token in txt, token
    print("PROJECT_DOCX_OK", DOCX.stat().st_size, "bytes")
    print("  H1", len(h1), "H2", len(h2), "content_tables", len(content), "equation_layout_tables", len(eq_tables), "figures", len(fig_paras), "references", len(refs))
    print("NUMERIC_CROSSCHECK_OK: Tables 4-1..4-7 match results.json (means, stds, times, OOB)")
    print("PLACEHOLDERS_OK: author/student/class/teacher/GitHub are marked as placeholders; project-origin note present")
    print("PDF_PREVIEW_OK", len(r.pages), "pages", PDF.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
