# Paper draft (IEEE conference template)

- `main.tex`: the paper (IEEEtran, conference mode).
- `supplement.tex`: supplementary material: split sizes, the full feature list, all baselines and models, interval calibration, dropped observations, the new-league check, computing times, and four extra figures.
- `references.bib`: the bibliography. All entries were checked against publisher, proceedings or archive records in December 2026.
- `generated/`: **do not edit by hand.** `numbers.tex` holds every number quoted in the text, and the `tab_*.tex` files hold the result tables. They are rebuilt from `results/` by:

  ```bash
  ~/miniforge3/envs/football/bin/python scripts/make_paper_assets.py
  ```

  `./run_all.sh` also runs this step at the end.

- Figures are read from `../figures/` (see `\graphicspath` in `main.tex`).

## Compile locally

The `football` environment includes `tectonic`, a small LaTeX engine. It downloads the needed LaTeX packages on first use.

```bash
cd paper && ~/miniforge3/envs/football/bin/tectonic main.tex && ~/miniforge3/envs/football/bin/tectonic supplement.tex
```

`./run_all.sh` also compiles both PDFs at the end.

## Compile on Overleaf

1. Upload the `paper/` folder and the `figures/` folder, keeping both at the same level. Alternatively, copy the figures used into `paper/figures/`: `main.tex` uses `fig07` and `fig09`, and `supplement.tex` uses `fig08`, `fig12`, `fig13` and `fig15`.
2. Set the compiler to pdfLaTeX. BibTeX runs automatically.

## Two versions

- `anonymous.tex` is the switch. `\anonymousfalse` gives the final version with the authors and the GitHub link. `\anonymoustrue` gives an anonymous version for a blind review. It works for `main.tex` and `supplement.tex`. Change it and recompile.
- The paper uses A4 paper and has 6 pages including references, which is the limit of the conference.
