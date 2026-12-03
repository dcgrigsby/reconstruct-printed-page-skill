---
name: reconstruct-printed-page
description: Reconstruct one upright image of a printed page from overlapping views in a phone video. Use for a filmed drawing, diagram, plan, or text document when pans, close-ups, skew, shadows, or glare make a single frame inadequate.
---

# Reconstruct a printed page

Use the video of the intended page. The tools run locally and use Tesseract's English language data to decide which way the lettering reads. Check that `uv` is available and that `tesseract --list-langs` includes `eng`.

Set `skill_dir` to the absolute directory containing this SKILL.md. Pass the video and a fresh output directory. Paths with spaces are supported.

```sh
uv run --locked --project "$skill_dir" python "$skill_dir/scripts/reconstruct.py" \
  "$video" --output-dir "$output_dir"
```

1. Open `reference.png` and confirm the intended page, upright lettering, and boundaries. Check `reference.json` for the frame number, time, and whether the reference is complete or partial. If the tool reports ambiguous intent, ask which sheet to use. If it cannot establish orientation, report the uncertainty.
2. Inspect `registered/coverage-preview.png` and compare shared lettering or line junctions across aligned views in `registered/frames/`. Check the matching `masks/` near sheet edges, neighboring paper, and hands. If an obstruction contributes to a region, use clean views or report that region as unreliable.
3. Compare `composite/composite.png` with the reference and the sharpest aligned view at native size. Look for doubled lines, lost fine lettering, and persistent reflections. `composite/source-index.png` maps dominant sources to frame numbers and timestamps in `composite/composite.json`. Zero in `quality-support.png` flags a region for inspection. A defect shared by all views can pass the local quality checks.
4. Where a sweep briefly showed useful detail, rerun in a new directory with higher `--orientation-rate` and `--registration-rate` values. If source changes interrupt words or fine lines, compare a run with `--coherent-strokes`. Retain the version whose detail agrees with the clean sources.

Deliver the reconstructed PNG and identify any region that still needs another view. Unobserved pixels are transparent. A partial reference can grow through overlapping views, but the footage may leave the full page extent unknown. For a reshoot, identify the affected region and ask for a view that includes recognizable surrounding detail.

## Disclaimer

Reconstruction can shift lines, obscure digits, and distort scale even with full coverage. When someone needs an exact dimension or wording, direct them to the original page or current authoritative drawing. The software is distributed under the [Apache License, Version 2.0](LICENSE).
