# exp184 · First-year PhD report

This experiment collects existing results on gamma oscillations. It has no new
compute or analysis stage. Edit [the article](../report/index.html) directly.
The December 2026 source was [notes/fyp.mdx](../../../notes/fyp.mdx) and its
[PDF export](../../../notes/first-year-report/first-year-report.pdf).
The abstract and navigation were added for the article.

The [manifest](../report/assets/evidence.json) pins the document and all 14
illustrations by SHA-256. Its unbound status means there is no single analysis
run for this synthesis. The figures retain the source export's plotting styles.

From the repository root, verify the illustrations with
`uv run python experiments/exp184/report/figures.py`. Supply
`--restore-from output/pdf/assets` to restore them from the matching local
Typst export. This requires the original exported images.

After editing equations, run
`uv run --project ~/demolab/demolab/tools ~/demolab/demolab/tools/render_math.py experiments/exp184/report/index.html`.
Check the article with
`uv run --no-project ~/demolab/demolab/tools/check_report.py experiments/exp184/report`.
