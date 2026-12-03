# Reconstruct a printed page

Turn a phone video of one printed page into an upright PNG. The skill follows the page through overlapping views, corrects perspective and uneven lighting, and combines detail from the frames. It compares the result with a sharp source view and can restore lettering that blending weakened.

![A whole-page view at 3.2 seconds and a close-up at 7.2 seconds from a phone video, beside the upright Bearhawk Companion drawing reconstructed from 18 aligned frames.](assets/video-to-page.png)

The example uses a 21-second phone video of the Bearhawk Companion three-view drawing by R&B Aircraft Co.

Film the page from a few angles. Include a whole-page view if you can, then move closer to fine details with enough overlap to recognize their surroundings. A legible English label helps establish which way is up. The lighting correction works best on a light paper background.

## Use the skill

From the project where you want to use the skill, install it from GitHub.

```sh
npx skills add dcgrigsby/reconstruct-printed-page-skill --skill reconstruct-printed-page
```

With `uv` and Tesseract's English language data installed, ask your agent to “Reconstruct the printed drawing in my phone video and show me where the footage leaves detail uncertain.” Processing runs on your computer.

## Run directly

```sh
skill_dir="$PWD/skills/reconstruct-printed-page"
uv run --locked --project "$skill_dir" python "$skill_dir/scripts/reconstruct.py" \
  "/path/to/page.mov" --output-dir "/path/to/new-scan"
```

Open `new-scan/composite/composite.png`. The output directory also holds the reference image, aligned source views, coverage and quality maps, and source frame numbers. Transparent pixels mark gaps. Review small labels and linework against the source, especially on curled pages or where glare persists. The tool reports an error when it cannot confidently identify or orient the page.

## Disclaimer

A reconstruction can shift a line, obscure a digit, or distort scale even where every pixel has coverage. Use the PNG as a reading and reference aid. For measurements, fabrication, or other decisions that depend on exact geometry or wording, verify the detail against the original page or the current authoritative drawing.

## License

The skill and its code are distributed under the Apache License, Version 2.0. The license includes the warranty disclaimer and limitation of liability. [Read the license](LICENSE).

## Run the tests

From the repository root, with Tesseract and its English data available, run the synthetic page, alignment, and compositing tests.

```sh
skill_dir="$PWD/skills/reconstruct-printed-page"
PYTHONPATH="$skill_dir/scripts" uv run --locked --project "$skill_dir" \
  python -m unittest discover -s tests -v
```
