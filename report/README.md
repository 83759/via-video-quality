# Building the shared collaborative report

Authors: Houssameddine Abous, Amir Bouchaoui, Habib Aissa.
This is a collaborative skeleton, not a completed scientific paper. Named
completion tasks are LaTeX source comments. Pending metrics are not verified
results; the reported 0.531 is still awaiting artifact verification.

## Build from a clean checkout

From the repository root, install/use the existing project Matplotlib dependency,
then run:

```sh
python report/build_assets.py
python report/check_sources.py
python report/package_overleaf.py
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The first command generates the two vector PDF figures from bundled safe JSON.
Generated figures, compiled reports and ZIPs are intentionally not committed.
No clinical files, private configuration, checkpoints or original experiment
artifacts are needed. TeX Live/MiKTeX needs the standard TikZ, tabularx, booktabs,
amsmath, amssymb, graphicx, xcolor and hyperref packages. Local IEEEtran class and
bibliography style files are included unchanged from the course template.
Without latexmk, run pdflatex, bibtex main, then pdflatex twice.

## Ownership and update locations

| Section | Completion lead |
| --- | --- |
| Abstract, introduction and conclusion | Houssam coordinates; finalize after verified results |
| Dataset and ROI interpretation | Houssam |
| DINOv2 methods, protocol, comparisons and ablations | Habib |
| t0 schema, masking and measured event performance | Habib |
| Deployment, model parity, runtime and devices | Amir |
| Ethics, AI disclosure and final review | All three |

These are editing assignments, not code-authorship claims. Edit source comments
`% TODO(Name): ...` as tasks are completed. Do not put large TODO paragraphs in
the PDF or imply that human verification has already finished.

- `data/dataset.json`: safe label-count and ROI-concentration aggregates, with
  original source hashes. No raw annotations or case identifiers.
- `tables/evidence.json`: safe metric/score aggregates and provenance metadata.
- `tables/model_comparison.csv`: model metrics, status, split/count/seed/policy
  and hash fields. Use full precision; pending rows retain TODO and NA denotes
  not applicable. Set verified only after reviewing the actual artifacts.
- `tables/ablations.csv`: matched control/variant measurements and provenance.
  Keep split, budget and threshold policy fixed. Standard/rich both augment.
- `figures/final_architecture.tex`: editable source-level TikZ pipeline. Confirm
  actual selected branches before representing a clinical final model.
- `figures/deployment_benchmark.tex`: uncompiled comments reserving a future
  measured benchmark; no invented device plot.

Regenerate figures/tables and rerun checks after data edits. Generated table TeX
is included for convenient review, but CSV is the source of truth. Final-model
metrics, augmentation/segmentation effects, t0 handling, uncertainty and phone
benchmarks remain pending. Validation reused for selection is fitted; prior test
inspection prevents describing the holdout as untouched.

## Rubric and final QA

See REQUIREMENTS.md for the official four-page main limit, extra-page references,
200?400-word ethics section, AI appendix and final-commit code permalink.
Avoid the supplied Project 1 feedback weaknesses: provide numerical baselines,
complete settings, honest validation status, video-level uncertainty, consistent
numbers, readable plots and primary references. No separate feedback file was
available during preparation.

The local skeleton previously compiled to three main pages plus one page of
references/ethics/AI. Recheck all main floats as well as text after every update.
Ethics currently has 318 words. The concise AI appendix remains required.
Internal audit/evidence Markdown and evidence_appendix.tex are retained locally
but are not part of this shared report-source contribution or the submission PDF.

## Overleaf

Run the three Python commands above. Upload
`results/report-collaborative-20261206/report-overleaf.zip` via New Project ->
Upload Project. Set pdfLaTeX and main document main.tex; recompile from scratch.
The ZIP contains only compilation inputs, including regenerated vector figures.
Inspect all pages, references, fonts, captions and widths. Keep main material
within four pages, including floats; references may use additional pages.
Do not shrink fonts or margins to enforce the limit. Complete author emails in
the submission form yourself; none have been invented here.
