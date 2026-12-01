# Building the report and poster files

| File | Builds | Needs |
| --- | --- | --- |
| [`build_docx.py`](build_docx.py) | The Word version of the six-page report, from [`paper/report.tex`](../paper/report.tex) | The course's IEEE Word template (not included), pandoc, pdflatex and pdftoppm |
| [`model_fig.tex`](model_fig.tex) | The model diagram (Fig. 3) that `build_docx.py` renders at 600 dpi; the LaTeX report draws the same diagram itself | pdflatex with TikZ |
| [`build_poster.py`](build_poster.py) | The 48 × 36 in poster | The course's poster template (not included) and python-pptx |

```bash
python tools/build_docx.py Report_Template.docx battery_rul_report.docx
python tools/build_poster.py poster_template.pptx battery_rul_poster.pptx
```

With the templates used for the submission, both scripts reproduce the submitted files exactly (the Word file's text and layout XML, and the poster's slide and images). The PDF is built from `paper/report.tex` by running `pdflatex report.tex` twice in `paper/`.
