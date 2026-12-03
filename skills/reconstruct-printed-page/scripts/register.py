import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

@dataclass(frozen=True)
class Features:
    size: tuple[int, int]
    points: np.ndarray
    descriptors: np.ndarray | None
    outline: np.ndarray
    gray: np.ndarray | None = None


@dataclass(frozen=True)
class Placement:
    transform: np.ndarray
    matched_to: int | None
    evidence: dict | None = None


def rectangle(width, height):
    return np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])


def page_transform(corners):
    corners = corners.astype(np.float32)
    top, right, bottom, left = np.linalg.norm(
        corners - np.roll(corners, -1, axis=0), axis=1
    )
    size = round((top + bottom) / 2), round((left + right) / 2)
    return cv2.getPerspectiveTransform(corners, rectangle(*size)), size


def open_video(video):
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise ValueError(f"could not open video {video}")
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture


def paper_outline(gray):
    """Estimate visible paper for a partial view, including its dark ink."""
    smooth = cv2.GaussianBlur(gray, (9, 9), 0)
    threshold, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # A third level can separate the dark surround from shadowed paper. A
    # lower threshold needs support at the frame perimeter, away from ink.
    darker = smooth[smooth <= threshold]
    if darker.size:
        lower, _ = cv2.threshold(darker, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        perimeter = np.concatenate((smooth[0], smooth[-1], smooth[1:-1, 0], smooth[1:-1, -1]))
        if np.mean(perimeter <= lower) >= 0.12:
            threshold = lower
    _, mask = cv2.threshold(smooth, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv2.contourArea, default=None)
    if outline is None or cv2.contourArea(outline) < gray.size * 0.1:
        return np.empty((0, 2), np.float32)
    return cv2.approxPolyDP(outline, 1.5, True).reshape(-1, 2).astype(np.float32)


def polygon_mask(size, outline):
    width, height = size
    mask = np.zeros((height, width), np.uint8)
    if len(outline) >= 3:
        cv2.fillPoly(mask, [np.rint(outline).astype(np.int32)], 255)
    return mask


class FeatureMatcher:
    def __init__(self, *, sheet_identity=False):
        self.detector = cv2.SIFT_create(nfeatures=2800, contrastThreshold=0.016)
        self.contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.sheet_identity = sheet_identity

    def extract(self, frame, partial=False, reference=False, outline=None):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        size = (width, height)
        if outline is not None or partial:
            if outline is None:
                outline = paper_outline(gray)
            mask = polygon_mask(size, outline)
        else:
            outline = rectangle(*size)
            mask = None
        if reference:
            margin = min(size) // 50
            if mask is None:
                mask = np.full(gray.shape, 255, np.uint8)
            if margin:
                mask[:margin] = mask[-margin:] = 0
                mask[:, :margin] = mask[:, -margin:] = 0
        corrected = self.contrast.apply(gray)
        points, descriptors = self.detector.detectAndCompute(corrected, mask)
        return Features(size, np.float32([point.pt for point in points]), descriptors, outline,
                        corrected if self.sheet_identity else None)

    def fit(self, source, target):
        if source.descriptors is None or target.descriptors is None:
            return None
        if min(len(source.descriptors), len(target.descriptors)) < 20:
            return None
        ratio = .80 if self.sheet_identity else .76
        minimum_matches = 20 if self.sheet_identity else 27
        forward = [
            first for first, second in self.matcher.knnMatch(source.descriptors, target.descriptors, k=2)
            if first.distance < ratio * second.distance
        ]
        if len(forward) < minimum_matches:
            return None
        targets = sorted({hit.trainIdx for hit in forward})
        reverse = {targets[hit.queryIdx]: hit.trainIdx
                   for hit in self.matcher.match(target.descriptors[targets], source.descriptors)}
        matches = [hit for hit in forward if reverse[hit.trainIdx] == hit.queryIdx]
        if len(matches) < minimum_matches:
            return None
        src = np.float32([source.points[hit.queryIdx] for hit in matches])
        dst = np.float32([target.points[hit.trainIdx] for hit in matches])
        order = np.random.default_rng(142).permutation(len(matches))
        split = len(matches) * 3 // 4
        train, heldout = order[:split], order[split:]
        fit, inlier_mask = cv2.findHomography(src[train], dst[train], cv2.USAC_MAGSAC, 3)
        if fit is None or not valid_projection(fit, source.size):
            return None
        inliers = train[inlier_mask.ravel() != 0]
        if len(inliers) < (14 if self.sheet_identity else 20):
            return None
        errors = np.linalg.norm(project(src[heldout], fit) - dst[heldout], axis=1)
        within_limit = int(np.count_nonzero(errors < 3))
        if within_limit / len(heldout) < 0.6:
            return None
        inlier_area = cv2.contourArea(cv2.convexHull(dst[inliers]))
        target_outline = target.outline.astype(np.float32, copy=False)
        target_area = cv2.contourArea(target_outline)
        spread = inlier_area / max(1, target_area)
        if self.sheet_identity:
            projected = project(source.outline.astype(np.float32), fit)
            overlap, _ = cv2.intersectConvexConvex(projected, target_outline)
            smaller_area = min(cv2.contourArea(projected), target_area)
            # Shared title blocks and borders are weak evidence of sheet identity.
            if (overlap < .30 * smaller_area or inlier_area < .055 * overlap
                    or not linework_agrees(source, target, fit)):
                return None
        elif spread < .025:
            return None
        evidence = {
            "matches": len(matches), "train_inliers": len(inliers),
            "heldout_matches": len(heldout), "heldout_within_3px": within_limit,
            "heldout_median_px": round(float(np.median(errors)), 3),
            "target_feature_spread": round(spread, 4),
        }
        if self.sheet_identity:
            evidence["source_outline_overlap"] = overlap / max(1, cv2.contourArea(projected))
        return fit, evidence


def linework_agrees(source, target, transform):
    # Check more than the matched keypoints. Different drawings can reuse an
    # entire title block, a printed border, and some of the same symbols.
    scale = min(1, 560 / max(target.size))
    size = tuple(round(side * scale) for side in target.size)
    shrink = np.diag([scale, scale, 1])
    mapped = shrink @ transform
    source_outline = project(source.outline.astype(np.float32), mapped)
    source_mask = polygon_mask(size, source_outline)
    target_mask = polygon_mask(size, target.outline * scale)
    kernel = np.ones((3, 3), np.uint8)
    overlap = cv2.erode(source_mask & target_mask, kernel, iterations=3) != 0
    if np.count_nonzero(overlap) < 600:
        return False

    def ink(gray):
        local_paper = cv2.GaussianBlur(gray, (0, 0), 2)
        contrast = cv2.subtract(local_paper, gray)
        cutoff = max(6, .65 * np.percentile(contrast[overlap], 95))
        return ((contrast > cutoff) & overlap).astype(np.uint8)

    source_ink = ink(cv2.warpPerspective(source.gray, mapped, size))
    target_ink = ink(cv2.resize(target.gray, size, interpolation=cv2.INTER_AREA))
    shared_from_source = np.count_nonzero(source_ink & cv2.dilate(target_ink, kernel))
    shared_from_target = np.count_nonzero(target_ink & cv2.dilate(source_ink, kernel))
    return (shared_from_source >= .38 * max(1, np.count_nonzero(source_ink))
            and shared_from_target >= .38 * max(1, np.count_nonzero(target_ink)))


def project(points, transform):
    return cv2.perspectiveTransform(points.reshape(-1, 1, 2), transform).reshape(-1, 2)


def valid_projection(transform, size):
    corners = rectangle(*size)
    denominators = corners @ transform[2, :2] + transform[2, 2]
    if not (np.all(denominators > 0) or np.all(denominators < 0)):
        return False
    outline = project(corners, transform)
    return (np.isfinite(outline).all() and cv2.isContourConvex(outline)
            and cv2.contourArea(outline, oriented=True) > 1)


def paths_agree(first, second, size):
    corners = rectangle(*size)
    error = np.linalg.norm(project(corners, first) - project(corners, second), axis=1)
    return np.median(error) <= 6


def anchor_geometry(report, size):
    width, height = size
    if report["coverage"] == "complete":
        corners = np.asarray(report.get("source_corners"), dtype=np.float32)
        if (corners.shape != (4, 2) or not np.isfinite(corners).all()
                or not cv2.isContourConvex(corners)
                or cv2.contourArea(corners, oriented=True) < 10
                or (corners < 0).any() or (corners >= [width, height]).any()):
            raise ValueError("orientation report has invalid page corners")
        return page_transform(corners)
    turns = report["rotation_clockwise"] // 90
    target_size = (height, width) if turns % 2 else size
    upright = np.roll(rectangle(*size), turns, axis=0)
    return cv2.getPerspectiveTransform(upright, rectangle(*target_size)), target_size


def tracked_outlines(report, stride):
    records = report.get("target_observations")
    if records is None:
        return None
    if not isinstance(records, list):
        raise ValueError("target observations must be a list")
    chosen = {}
    anchor = report["frame_index"]
    frame_size = np.asarray(report["display_frame_size"])
    reference = None
    for record in records:
        frame = record["frame_index"]
        outline = np.asarray(record["outline"], np.float32)
        if (type(frame) is not int or frame < 0 or outline.ndim != 2
                or outline.shape[0] < 3 or outline.shape[1] != 2
                or not np.isfinite(outline).all() or np.any(outline < 0)
                or np.any(outline >= frame_size) or not cv2.isContourConvex(outline)):
            raise ValueError("orientation report has an invalid tracked outline")
        slot = frame // stride
        if slot not in chosen or frame < chosen[slot][0]:
            chosen[slot] = frame, outline
        if frame == anchor:
            reference = outline
    if reference is None:
        raise ValueError("tracked outlines must include the orientation reference")
    return {**dict(chosen.values()), anchor: reference}


def scan_video(video, report, sample_rate, matcher):
    anchor_id = report["frame_index"]
    partial = report["coverage"] == "partial"
    capture = open_video(video)
    samples = {}
    anchor = None
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("video does not report a usable frame rate")
        stride = max(1, round(fps / sample_rate))
        tracked = tracked_outlines(report, stride)
        index = 0
        while capture.grab():
            sampled = (index in tracked if tracked is not None
                       else index % stride == 0 or index == anchor_id)
            if sampled:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"could not decode frame {index}")
                outline = None if tracked is None else tracked[index]
                samples[index] = matcher.extract(frame, partial=partial, outline=outline)
                if index == anchor_id:
                    if list(samples[index].size) != report["display_frame_size"]:
                        raise ValueError("orientation report display dimensions differ from the video")
                    transform, size = anchor_geometry(report, samples[index].size)
                    upright = cv2.warpPerspective(frame, transform, size)
                    aligned_outline = None if outline is None else project(outline, transform)
                    anchor = transform, matcher.extract(
                        upright, partial=partial, reference=True, outline=aligned_outline
                    )
            index += 1
    finally:
        capture.release()
    if anchor is None:
        raise ValueError("orientation report reference frame is absent from the video")
    if partial and len(samples[anchor_id].outline) < 3:
        raise ValueError("could not estimate the visible paper in the partial reference")
    return samples, anchor, fps


def match_frames(samples, anchor, anchor_id, partial, matcher):
    transform, target = anchor
    placed = {anchor_id: Placement(transform, None)}
    for index, source in samples.items():
        if index != anchor_id and (result := matcher.fit(source, target)):
            fit, evidence = result
            placed[index] = Placement(fit, anchor_id, evidence)

    if not partial:
        return placed, {}

    attempts = {}
    conflicts = set()
    # Check direct placements against validated adjacent overlaps before
    # letting them anchor more frames. Either direct placement could be wrong.
    ordered = sorted(placed)
    for left, right in zip(ordered, ordered[1:]):
        result = matcher.fit(samples[right], samples[left])
        if result and not paths_agree(
            placed[right].transform, placed[left].transform @ result[0], samples[right].size
        ):
            conflicts.update({left, right} - {anchor_id})
    for index in conflicts:
        del placed[index]

    # A partial view may share no features with the original anchor. Try a few
    # nearby connected views and compare independent paths when available.
    while True:
        added = {}
        for index in samples.keys() - placed.keys() - conflicts:
            neighbors = sorted(placed, key=lambda other: (abs(other - index), other))[:4]
            for other in neighbors:
                key = (index, other)
                if key not in attempts:
                    attempts[key] = matcher.fit(samples[index], samples[other])
            paths = []
            for other in neighbors:
                result = attempts[index, other]
                if result:
                    fit, evidence = result
                    combined = placed[other].transform @ fit
                    if valid_projection(combined, samples[index].size):
                        paths.append(Placement(combined, other, evidence))
            if not paths:
                continue
            best = max(paths, key=lambda path: path.evidence["train_inliers"])
            if any(not paths_agree(best.transform, path.transform, samples[index].size)
                   for path in paths):
                conflicts.add(index)
            else:
                added[index] = best
        if not added:
            return placed, {index: "neighbor paths disagree" for index in conflicts}
        placed.update(added)


def canvas_geometry(samples, placements, anchor_size, partial):
    if not partial:
        return np.eye(3), anchor_size
    # Retain the full coordinate extent of the upright anchor. Per-frame
    # paper masks distinguish visible page pixels from the rest of the canvas.
    outlines = [rectangle(*anchor_size)]
    outlines.extend(project(samples[index].outline, placement.transform)
                    for index, placement in placements.items() if len(samples[index].outline) >= 3)
    points = np.concatenate(outlines)
    low = np.floor(points.min(axis=0))
    high = np.ceil(points.max(axis=0))
    width, height = (int(extent) for extent in high - low + 1)
    if width * height > 40_000_000:
        raise ValueError("partial canvas exceeds 40 megapixels; inspect the match geometry")
    return np.float64([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1]]), (width, height)


def write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")


def write_results(directory, video, samples, placements, rejected, shift, size, fps, report):
    (directory / "frames").mkdir()
    (directory / "masks").mkdir()
    width, height = size
    coverage = np.zeros((height, width), np.uint16)
    if len(placements) > np.iinfo(coverage.dtype).max:
        raise ValueError("too many registered frames for the coverage PNG; lower the sample rate")
    frames = []
    capture = open_video(video)
    try:
        next_index = 0
        for index, source in samples.items():
            row = {"frame_index": index, "timestamp_seconds": round(index / fps, 3),
                   "source_size": source.size}
            frames.append(row)
            if index not in placements:
                row.update(status="rejected", reason=rejected.get(index, "insufficient alignment evidence"))
                continue
            while next_index <= index:
                if not capture.grab():
                    raise ValueError(f"could not seek forward to frame {index}")
                next_index += 1
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError(f"could not reread frame {index}")
            placement = placements[index]
            matrix = shift @ placement.transform
            matrix /= np.max(np.abs(matrix))
            mask = polygon_mask(source.size, source.outline)
            mask = cv2.warpPerspective(mask, matrix, size, flags=cv2.INTER_LINEAR)
            valid = mask == 255
            aligned = cv2.warpPerspective(frame, matrix, size)
            aligned[~valid] = 0
            coverage += valid
            image_path = f"frames/{index:06d}.png"
            mask_path = f"masks/{index:06d}.png"
            write_png(directory / image_path, aligned)
            write_png(directory / mask_path, valid.astype(np.uint8) * 255)
            row.update(status="registered", matched_to_frame=placement.matched_to,
                       source_to_canvas=matrix.tolist(), evidence=placement.evidence,
                       image=image_path, mask=mask_path)
    finally:
        capture.release()
    write_png(directory / "coverage.png", coverage)
    preview = np.uint8(np.round(coverage.astype(float) * 255 / max(1, int(coverage.max()))))
    preview = cv2.applyColorMap(preview, cv2.COLORMAP_VIRIDIS)
    preview[coverage == 0] = 0
    write_png(directory / "coverage-preview.png", preview)
    manifest = {
        "source_video": str(video.resolve()), "source_fps": fps,
        "reference_coverage": report["coverage"], "reference_frame": report["frame_index"],
        "canvas_size": size, "anchor_origin": shift[:2, 2].astype(int).tolist(),
        "registered_frames": len(placements), "rejected_frames": len(samples) - len(placements),
        "maximum_coverage": int(coverage.max()), "frames": frames,
    }
    (directory / "registration.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def register_sheet(video, report, sample_rate, output):
    # Reserve the requested path so an existing result can never be overwritten.
    output.mkdir()
    try:
        matcher = FeatureMatcher()
        samples, anchor, fps = scan_video(video, report, sample_rate, matcher)
        partial = report["coverage"] == "partial"
        placed, rejected = match_frames(samples, anchor, report["frame_index"], partial, matcher)
        shift, size = canvas_geometry(samples, placed, anchor[1].size, partial)
        with TemporaryDirectory(prefix=".still-register-", dir=output.parent) as temporary:
            stage = Path(temporary) / "results"
            stage.mkdir()
            manifest = write_results(stage, video, samples, placed, rejected, shift, size, fps, report)
            stage.replace(output)
        return manifest
    finally:
        if not (output / "registration.json").is_file():
            output.rmdir()


def main():
    parser = argparse.ArgumentParser(description="Map video stills into a shared sheet coordinate system.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--orientation-report", type=Path, required=True, help="JSON from orient.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for registered stills")
    parser.add_argument("--sample-rate", type=float, default=1, help="target samples per second")
    args = parser.parse_args()
    if not math.isfinite(args.sample_rate) or args.sample_rate <= 0:
        parser.error("--sample-rate must be greater than zero")
    try:
        report = json.loads(args.orientation_report.read_text())
        if (not isinstance(report, dict) or report.get("coverage") not in ("complete", "partial")
                or type(report.get("frame_index")) is not int or report["frame_index"] < 0
                or report.get("rotation_clockwise") not in (0, 90, 180, 270)
                or not isinstance(report.get("display_frame_size"), list)):
            raise ValueError("expected a complete or partial orientation report from orient.py")
        manifest = register_sheet(args.video, report, args.sample_rate, args.output_dir)
    except (OSError, ValueError, TypeError, KeyError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps({key: value for key, value in manifest.items() if key != "frames"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
