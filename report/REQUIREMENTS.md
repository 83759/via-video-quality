# Verified Project 2 requirements

Checked **6 December 2026** against the current Fall 2026
[official Project 2 brief](https://github.com/epfml/ML_course/blob/main/projects/project2/project2_description.pdf),
downloaded through GitHub's API and read/rendered locally. This is independent
verification of Project 2 rules, not an assumption from Project 1.

| Requirement | Source page |
| --- | --- |
| Deadline: **17 December 2026, 16:00**, sharp; 30% of course grade; team of three | 1 |
| Main report: **maximum four pages**, LaTeX PDF | 1–2 |
| References, acknowledgments and an additional appendix may use extra pages; appendix may not be graded | 2 |
| **Ethical risks**, 200–400 words, one or two paragraphs, outside the four-page limit; address concrete stakeholders, risk, evaluation and mitigation/barriers | 2–3 |
| Disclose AI/LLM usage in the report appendix; authors remain responsible | 2 |
| Submit PDF and executable documented Python code link through `http://mlcourse.epfl.ch`; use an immutable GitHub `/tree/<final-commit>` link | 2 |
| Meaningful title; all authors and EPFL emails in the submission form | 2 |
| Explain data preparation, feature generation, validation and dependencies/version information; cite external models/libraries/data and document authorized data access | 2, 4 |
| Strong baselines, fair quantified improvements, reproducibility, scientific contribution and clear writing | 4–6 |

Page 6 specifically links to the
[IEEEtran example](https://github.com/epfml/ML_course/tree/main/projects/project1/latex-example-paper).
The draft uses its `10pt,conference,compsocconf` class options and copies
`IEEEtran.cls` and `IEEEtran.bst` **unchanged**, preserving their notices. It does
not copy example prose or example results. Template files and the brief's Git
blob/content hashes are in [`official-sources.json`](official-sources.json).

The downloaded brief has SHA-256
`531d9a003aba30e76d08ff9d33d66dc4a173c4c873e7688d9bd1c2a65cf5e856`
and Git blob `07b6347adefd0924bb04387d7a0f55857113423e`.
The source PDF, extracted text and rendered official pages stay under ignored
`results/final-audit-20261206/official/`.

Do not include confidential clinical data to satisfy generic reproducibility
wording. Explain restricted access and provide safe synthetic checks instead.
Confirm any later course announcements before submission.

## Current draft compliance review

The brief does not prescribe a fixed list of scientific section headings.
The chosen abstract/introduction/data/methods/protocol/results/discussion layout
is our organization. The **explicitly required extra sections** are ethical
risks and the AI/LLM-use appendix. The four-page scientific contribution must
stand on its own because supplementary material may not be graded.

| Item | Draft status / remaining check |
| --- | --- |
| LaTeX and recommended IEEEtran format | Implemented with unchanged official class/style files and standard 10pt conference options. No custom margins or compressed main-text font. |
| Four-page main limit | **Locally verified after visual refactor:** 3 main pages, references/ethics/AI on page 4, using portable Tectonic 0.17.0. All floats are within the main pages. Recheck the fresh ZIP with Overleaf pdfLaTeX and after new results; engine pagination can differ. |
| Ethical risks | Present as two paragraphs, **318** whitespace-delimited words, after the main-text page break. Confirm final word count after edits. |
| AI/LLM appendix | Present; each teammate must complete the disclosure and review responsibility statement. |
| Evidence-backed comparisons | Baseline/error results supported; new final-model results and controlled ablations remain blocked by missing artifacts. The reported 0.531 is explicitly unverified. |
| References and external resources | Six verified academic records are cited. Software/weight provenance and relevant licenses still need final documentation; U-Net origin is unresolved. |
| Submission metadata | Meaningful title present; EPFL emails, final immutable code URL, final reproducibility instructions and human proofreading remain outstanding. |

Overleaf packaging and inspection steps are in [`README.md`](README.md).
Every page of the current local compile was rendered and inspected. This checks
the present draft's native layout, not future edits or Overleaf's different
compiler. The draft remains scientifically incomplete and is not submission-ready.
The internal evidence/completion appendix is optional, is preserved in source,
and is intentionally excluded from the submission PDF and compilation ZIP.

Current collaborative revision: all three author names are confirmed. Named completion comments are source-only; the AI appendix is concise and makes no completed-verification claim. Ethics remains 318 words. Native compilation includes 3 main pages (including deferred floats) plus 1 page of references/ethics/AI.
