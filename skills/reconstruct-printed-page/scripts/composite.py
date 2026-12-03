import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from register import write_png


@dataclass(frozen=True)
class Observation:
    frame_index: int
    timestamp: float
    image: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class InkGroup:
    label: int
    left: int
    top: int
    right: int
    bottom: int


def find_ink_groups(observations, *, short_only=True):
    # Prefer the anchor to avoid doubled glyph edges. Fill holes and clipped
    # highlights from later observations so glare cannot hide a whole word.
    covered = np.zeros_like(observations[0].valid)
    filled = covered.copy()
    guide = np.full(covered.shape, 255, np.uint8)
    for view in observations:
        covered |= view.valid
        missing = view.valid & ~filled
        if missing.any():
            gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY)
            visible = missing & (gray < 250)
            guide[visible] = gray[visible]
            filled |= visible
        if filled.all():
            break
    scale = max(1, min(3, min(guide.shape) / 850))
    radius = round(5 * scale)
    envelope = cv2.morphologyEx(
        guide, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2),
    )
    interior = cv2.erode(covered.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
    ink = (cv2.subtract(envelope, guide) >= 13) & interior
    _, dots, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    large_enough = stats[:, cv2.CC_STAT_AREA] >= round(3 * scale ** 2)
    large_enough[0] = False
    ink = large_enough[dots]
    # Bridge gaps between letters and include the antialiased edge of each
    # stroke. Keep the vertical reach small to leave separate rows independent.
    neighborhood = np.ones((2 * round(scale) + 1, 2 * round(5.75 * scale) + 1), np.uint8)
    expanded = cv2.dilate(ink.astype(np.uint8), neighborhood)
    _, labels, sizes, _ = cv2.connectedComponentsWithStats(expanded)
    groups = []
    for label, (x, y, width, height, _) in enumerate(sizes[1:], start=1):
        short = width <= 210 * scale and height <= 65 * scale
        thin_line = (min(width, height) <= 18 * scale and width <= 620 * scale
                     and height <= 95 * scale)
        if not short_only or short or thin_line:
            groups.append(InkGroup(label, int(x), int(y), int(x + width), int(y + height)))
    return ink, labels, groups


def choose_ink_sources(winners, cost, valid, artifacts, coherence):
    forced = np.zeros_like(winners, dtype=bool)
    if coherence is None:
        return forced
    ink, labels, groups, top, assigned = coherence
    for group in groups:
        box = np.s_[group.top - top:group.bottom - top, group.left:group.right]
        footprint = labels[box] == group.label
        strokes = ink[box] & footprint
        if not strokes.any():
            continue
        view_box = (slice(None), *box)
        eligible = valid[view_box][:, footprint].all(axis=1)
        eligible &= artifacts[view_box][:, strokes].mean(axis=1) <= 0.04
        candidates = np.flatnonzero(eligible)
        if not candidates.size:
            continue
        scores = cost[view_box][:, strokes]
        regret = scores[candidates] - scores.min(axis=0)
        # Prefer a view that works throughout the word over one with a few
        # very sharp letters and a weak remainder.
        mean = regret.mean(axis=1)
        tail = np.percentile(regret, 90, axis=1)
        acceptable = (mean <= 2.75) & (tail <= 5.5)
        if not acceptable.any():
            continue
        choice = int(np.argmin(np.where(acceptable, mean + 0.35 * tail, np.inf)))
        winners[box][footprint] = candidates[choice]
        forced[box][footprint] = True
        assigned.add(group.label)
    return forced


def read_observations(manifest):
    report = json.loads(manifest.read_text())
    if not isinstance(report, dict) or not isinstance(report.get("frames"), list):
        raise ValueError("expected a registration.json manifest")
    rows = [row for row in report["frames"] if row["status"] == "registered"]
    if not rows or len(rows) > np.iinfo(np.uint16).max:
        raise ValueError("expected between 1 and 65535 registered frames")
    height, width = reversed(report["canvas_size"])
    reference = report["reference_frame"]
    rows.sort(key=lambda row: (row["frame_index"] != reference, row["frame_index"]))
    if len({row["frame_index"] for row in rows}) != len(rows):
        raise ValueError("registration report contains duplicate frame indices")
    observations = []
    for row in rows:
        image = cv2.imread(str(manifest.parent / row["image"]), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(manifest.parent / row["mask"]), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None or image.shape[:2] != (height, width):
            raise ValueError(f"missing image or wrong canvas size for frame {row['frame_index']}")
        if mask.shape != (height, width) or np.any((mask != 0) & (mask != 255)):
            raise ValueError(f"expected a binary mask for frame {row['frame_index']}")
        observations.append(Observation(row["frame_index"], row["timestamp_seconds"],
                                        image, mask == 255))
    return observations


def local_mean(values, mask, size):
    kernel = (size, size)
    mass = cv2.boxFilter(mask.astype(np.float32), -1, kernel)
    weights = mask if values.ndim == 2 else mask[:, :, None]
    if values.ndim == 3:
        mass = mass[:, :, None]
    total = cv2.boxFilter(values.astype(np.float32) * weights, -1, kernel)
    return total / np.maximum(mass, 1e-6)


def paper_tone(image, valid):
    # Use a local bright envelope as the paper tone. Closing bridges ink
    # strokes while keeping broad shadows and color casts measurable.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    expanded = cv2.dilate(np.where(valid[:, :, None], image, 0), kernel)
    reached = cv2.dilate(valid.astype(np.uint8), kernel) != 0
    expanded[~reached] = 255
    return local_mean(cv2.erode(expanded, kernel), valid, 19)


def measure(image, valid):
    paper = paper_tone(image, valid)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    structure = gray - local_mean(gray, valid, 5)
    detail = local_mean(np.abs(structure), valid, 19)
    saturated = local_mean(np.max(image, axis=2) >= 253, valid, 19)
    return paper, detail, saturated, structure


def choose_comparison(observations):
    areas = [np.count_nonzero(view.valid) for view in observations]
    minimum_area = .97 * max(areas)
    scores = {}
    for index, (view, area) in enumerate(zip(observations, areas, strict=True)):
        if area < minimum_area:
            continue
        gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fine = cv2.GaussianBlur(gray, (0, 0), .7)
        medium = cv2.GaussianBlur(gray, (0, 0), 1.6)
        broad = cv2.GaussianBlur(gray, (0, 0), 3.2)
        inside = cv2.erode(view.valid.astype(np.uint8), np.ones((25, 25), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
        ink = inside & (broad - fine > 7)
        if ink.sum() < 24:
            continue
        # Stroke detail relative to broader contrast differentiates focus
        # from exposure. The interior mask avoids page edges and alignment gaps.
        finer = np.abs(fine[ink] - medium[ink]).sum()
        coarser = np.abs(medium[ink] - broad[ink]).sum()
        scores[index] = finer / max(1., coarser)
    if not scores:
        return int(np.argmax(areas))
    threshold = .985 * max(scores.values())
    tied = [index for index, score in scores.items() if score >= threshold]
    if len(tied) == 1:
        return tied[0]

    # Among similarly sharp views, prefer linework that agrees with the
    # others. A shifted view can be just as sharp as the registered copies.
    patterns, valid = [], []
    for index in tied:
        view = observations[index]
        gray = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        patterns.append((gray - local_mean(gray, view.valid, 5))[::3, ::3])
        valid.append(view.valid[::3, ::3])
    patterns, valid = np.stack(patterns), np.stack(valid)
    consensus = masked_median(patterns, valid)
    difference = np.abs(patterns - consensus)
    error = np.sum(difference * valid, axis=(1, 2)) / valid.sum(axis=(1, 2))
    return tied[int(np.argmin(error))]


def restore_degraded_groups(result, sources, support, view, source_id, clean):
    ink, labels, groups = find_ink_groups([view], short_only=False)
    base = cv2.cvtColor(view.image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fused = cv2.cvtColor(result[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    base -= local_mean(base, view.valid, 5)
    fused -= local_mean(fused, result[:, :, 3] != 0, 5)
    restored = np.zeros_like(view.valid)
    height, width = restored.shape
    kernel = np.ones((9, 9), np.uint8)
    for group in groups:
        box = np.s_[max(0, group.top - 4):min(height, group.bottom + 4),
                    max(0, group.left - 4):min(width, group.right + 4)]
        footprint = labels[box] == group.label
        stroke = ink[box] & footprint
        if stroke.sum() < 8 or not np.all(clean[box][stroke]):
            continue
        # Include nearby ink edges so a displaced stroke cannot survive just
        # outside the reference word. Preserve distinct neighboring groups.
        region = cv2.dilate(footprint.astype(np.uint8), kernel) != 0
        region &= footprint | (labels[box] == 0)
        if not np.all(view.valid[box][region]) or np.mean(clean[box][region]) < .98:
            continue
        original, combined = base[box][region], fused[box][region]
        original_energy = np.linalg.norm(original)
        combined_energy = np.linalg.norm(combined)
        if combined_energy > 1.4 * original_energy:
            # A sharper view may have recovered more stroke detail than
            # the comparison frame, even when their edges disagree.
            continue
        correlation = np.dot(original, combined) / max(1., original_energy * combined_energy)
        if combined_energy < .77 * original_energy or correlation < .78:
            restored[box] |= region
    result[restored, :3] = view.image[restored]
    sources[restored] = source_id
    support[restored] = 1
    return int(restored.sum())


def masked_median(values, included):
    included = included.copy()
    # Define the median on empty pixels so partial-page holes stay quiet.
    included[0] |= ~included.any(axis=0)
    if values.ndim == 4:
        included = included[..., None]
    return np.nanmedian(np.where(included, values, np.nan), axis=0)


def line_disagreement(structure, target, mask):
    cross = local_mean(structure * target, mask, 19)
    power = np.sqrt(local_mean(structure ** 2, mask, 19) *
                    local_mean(target ** 2, mask, 19))
    correlation = cross / np.maximum(power, 1e-6)
    return np.where(power >= 1, np.maximum(0.85 - correlation, 0), 0)


def detect_lighting_artifacts(mean_paper, detail, clipped, valid, tone_floor):
    unsaturated = (clipped < 0.35) & valid
    alternative_detail = np.max(np.where(unsaturated, detail, 0), axis=0)
    alternative_tone = np.min(np.where(unsaturated, mean_paper, np.inf), axis=0)
    washout = ((clipped >= 0.45) & (alternative_detail > 1.25 * detail + 0.7)
               & (mean_paper - alternative_tone > 8))
    # Clipping alone is also common on clean white paper. A reflection
    # needs evidence of lost detail and a less washed-out alternate view.
    detailed = np.where(valid & ~washout, detail, -1)
    strongest = np.argmax(detailed, axis=0, keepdims=True)
    strongest_detail = np.take_along_axis(detailed, strongest, axis=0)[0]
    strongest_tone = np.take_along_axis(mean_paper, strongest, axis=0)[0]
    # A zoomed-in view can resolve far more ink detail under a different
    # exposure. Require an elevated paper tone within the brighter view
    # before treating its softer linework as diffuse glare.
    local_brightening = mean_paper - tone_floor[:, None, None] > 8
    washout |= (local_brightening & (mean_paper - strongest_tone > 13)
                & (strongest_detail > 1.5 * detail + 0.8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    washout = np.stack([cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel) != 0
                        for mask in washout])
    diffuse = valid & ~washout
    lit_tone = np.max(np.where(diffuse, mean_paper, 0), axis=0)
    lit_detail = np.max(np.where(diffuse & (mean_paper >= lit_tone - 8), detail, 0), axis=0)
    deficit = lit_tone - mean_paper
    shadow = (deficit > 32) | ((deficit > 16) & (lit_detail > 1.2 * detail + 0.5))
    return washout, shadow


def select_region(images, valid, tone_floor, coherence=None, comparison=0):
    measurements = [measure(image, mask) for image, mask in zip(images, valid, strict=True)]
    paper, detail, clipped, structure = (np.stack(values) for values in zip(*measurements))
    del measurements

    washout, shadow = detect_lighting_artifacts(paper.mean(axis=3), detail, clipped, valid, tone_floor)
    trustworthy = valid & ~washout & ~shadow
    trustworthy |= valid & ~trustworthy.any(axis=0)
    target_paper = masked_median(paper, trustworthy)
    typical_detail = masked_median(detail, trustworthy)
    typical_structure = masked_median(structure, trustworthy)
    detail_goal = np.minimum(np.max(np.where(trustworthy, detail, 0), axis=0), typical_detail + 2)
    # A darker exposure is useful if its paper tone can be brought into
    # agreement without exceeding the correction bound.
    tone_delta = target_paper - paper
    correction = np.clip(tone_delta, -24, 24)
    tone_error = np.max(np.abs(tone_delta - correction), axis=3)
    detail_loss = np.maximum(detail_goal - detail - 0.35, 0)
    disagreement = np.stack([line_disagreement(lines, typical_structure, mask)
                             for lines, mask in zip(structure, valid, strict=True)])
    cost = tone_error / 8 + detail_loss * 2.3 + (washout | shadow) * 7 + disagreement * 6
    cost = np.stack([local_mean(score, mask, 15) for score, mask in zip(cost, valid, strict=True)])
    cost[~valid] = np.inf

    covered = valid.any(axis=0)
    winners = np.argmin(cost, axis=0)
    forced = choose_ink_sources(winners, cost, valid, washout | shadow, coherence)
    row, col = np.indices(covered.shape)
    best = cost[winners, row, col]
    best[~covered] = 0
    # Apply the bounded per-channel correction before selecting and blending.
    corrected = np.clip(images + correction, 0, 255)
    winner_pixels = corrected[winners, row, col]

    # Feather nearly tied views only when their corrected color agrees.
    # Misregistered lines and lighting outliers keep a single source.
    agreement = np.max(np.abs(corrected - winner_pixels), axis=3)
    weights = np.maximum(0, 1 - np.maximum(cost - best, 0) / 0.8)
    weights *= np.maximum(0, 1 - agreement / 7)
    if forced.any():
        weights[:, forced] = 0
        weights[winners[forced], row[forced], col[forced]] = 1
    mixed = (corrected * weights[..., None]).sum(axis=0)
    mixed /= np.maximum(weights.sum(axis=0)[:, :, None], 1e-6)
    rgba = np.zeros((*covered.shape, 4), np.uint8)
    rgba[:, :, :3] = np.rint(mixed).astype(np.uint8)
    rgba[:, :, 3] = covered * 255
    source_ids = np.where(covered, winners + 1, 0).astype(np.uint16)
    support = np.count_nonzero(valid & ~washout & ~shadow & (tone_error <= 14) & (detail_loss <= 1.5)
                               & (disagreement <= 0.35),
                               axis=0).astype(np.uint16)
    clean = valid[comparison] & ~washout[comparison] & ~shadow[comparison]
    return rgba, source_ids, support, clean


def compose(observations, coherent_groups=None, *, comparison_report=None):
    height, width = observations[0].valid.shape
    result = np.zeros((height, width, 4), np.uint8)
    sources = np.zeros((height, width), np.uint16)
    support = np.zeros((height, width), np.uint16)
    clean = np.zeros((height, width), bool)
    comparison = choose_comparison(observations)
    tone_floor = []
    for view in observations:
        paper = paper_tone(view.image, view.valid).mean(axis=2)
        levels = paper[view.valid]
        tone_floor.append(np.percentile(levels, 25) if levels.size else 0)
    tone_floor = np.asarray(tone_floor, dtype=np.float32)
    if coherent_groups is not None:
        ink, labels, groups = find_ink_groups(observations)
    # A halo retains continuity across processing bands. Bound working memory
    # without introducing a seam in local estimates at band boundaries.
    halo = 48
    band_height = 96
    for start in range(0, height, band_height):
        end = min(start + band_height, height)
        groups_inside = [] if coherent_groups is None else [
            group for group in groups if group.top < end and group.bottom > start
        ]
        # Score an entire group, even when it intersects two bands.
        top = max(0, min([start, *(group.top for group in groups_inside)]) - halo)
        bottom = min(height, max([end, *(group.bottom for group in groups_inside)]) + halo)
        images = np.stack([view.image[top:bottom] for view in observations])
        masks = np.stack([view.valid[top:bottom] for view in observations])
        band = slice(start - top, end - top)
        coherence = ((ink[top:bottom], labels[top:bottom], groups_inside, top, coherent_groups)
                     if groups_inside else None)
        rgba, winners, quality, clean_comparison = select_region(images, masks, tone_floor,
                                                                coherence, comparison)
        result[start:end] = rgba[band]
        sources[start:end] = winners[band]
        support[start:end] = quality[band]
        clean[start:end] = clean_comparison[band]
    restored = restore_degraded_groups(result, sources, support, observations[comparison],
                                       comparison + 1, clean)
    if comparison_report is not None:
        comparison_report.update(comparison_frame=observations[comparison].frame_index,
                                 pixels_restored_from_comparison=restored)
    return result, sources, support


def write_composite(output, manifest, observations, coherent=False):
    coherent_groups = set() if coherent else None
    comparison_report = {}
    rgba, winners, support = compose(observations, coherent_groups, comparison_report=comparison_report)
    covered = winners != 0
    totals = np.bincount(winners.ravel(), minlength=len(observations) + 1)
    report = {
        "registration_manifest": str(manifest.resolve()),
        "canvas_size": [rgba.shape[1], rgba.shape[0]],
        "covered_pixels": int(covered.sum()),
        "uncovered_pixels": int(totals[0]),
        "covered_pixels_without_quality_support": int(np.count_nonzero(covered & (support == 0))),
        "coherent_groups": len(coherent_groups) if coherent_groups is not None else 0,
        **comparison_report,
        "sources": [
            {"source_id": index, "frame_index": view.frame_index,
             "timestamp_seconds": view.timestamp, "dominant_pixels": int(totals[index])}
            for index, view in enumerate(observations, start=1)
        ],
    }
    with TemporaryDirectory(prefix=".still-composite-", dir=output.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        write_png(stage / "composite.png", rgba)
        write_png(stage / "source-index.png", winners)
        write_png(stage / "quality-support.png", support)
        (stage / "composite.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description="Combine registered views into an upright sheet image.")
    parser.add_argument("registration", type=Path, help="registration.json for this canvas")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the composite")
    parser.add_argument("--coherent-strokes", action="store_true",
                        help="use one source for a word or stroke group when a clean view covers it")
    args = parser.parse_args()
    try:
        args.output_dir.mkdir()
        try:
            observations = read_observations(args.registration)
            report = write_composite(args.output_dir, args.registration, observations,
                                     args.coherent_strokes)
        finally:
            if not (args.output_dir / "composite.json").is_file():
                args.output_dir.rmdir()
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in report.items() if key != "sources"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
