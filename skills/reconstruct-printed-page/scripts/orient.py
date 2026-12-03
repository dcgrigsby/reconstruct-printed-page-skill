import argparse
import csv
from dataclasses import dataclass
import functools
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np


from register import FeatureMatcher, Features, open_video, page_transform, polygon_mask
from sheet_regions import find_sheet_regions


@dataclass(frozen=True)
class Candidate:
    frame: int
    score: float
    area: float
    outline: np.ndarray
    corners: np.ndarray | None
    features: Features
    paired: bool = False


@dataclass
class Track:
    views: list[Candidate]
    best: Candidate
    support: float
    paired: bool = False

    def add(self, view):
        self.views.append(view)
        self.support += view.area
        self.paired |= view.paired
        if view.score > self.best.score:
            self.best = view


def associate_view(view, tracks, matcher, *, indices=None, early_match=None, accepts=None):
    best_index, best_inliers = None, 0
    for index in range(len(tracks)) if indices is None else indices:
        track = tracks[index]
        latest = track.views[-1]
        if latest.frame == view.frame:
            continue
        anchors = [latest] if latest.frame == track.best.frame else [latest, track.best]
        for anchor in anchors:
            result = matcher.fit(view.features, anchor.features)
            if result is not None:
                evidence = result[1]
                if accepts is not None and not accepts(track, evidence):
                    continue
                inliers = evidence["train_inliers"]
                if inliers > best_inliers:
                    best_index, best_inliers = index, inliers
                if early_match is not None and inliers >= early_match:
                    return index
                if inliers >= 65:
                    break
    return best_index


def inspect_video(capture, fps, sample_rate, associate=associate_view, matcher=None):
    tracks = []
    if matcher is None:
        matcher = FeatureMatcher()
    sample_stride = max(1, round(fps / sample_rate))
    frame_index = samples = 0
    frame_size = None
    while capture.grab():
        if frame_index % sample_stride == 0:
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError(f"could not decode frame {frame_index}")
            samples += 1
            height, width = frame.shape[:2]
            frame_size = (width, height)
            scale = min(1, 960 / max(width, height))
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            detail = cv2.Laplacian(gray, cv2.CV_32F)
            size = gray.shape[1], gray.shape[0]
            scale_to_source = np.array([width / size[0], height / size[1]])
            regions = find_sheet_regions(gray)
            for region in regions:
                features = matcher.extract(small, outline=region.outline)
                if features.descriptors is None or len(features.descriptors) < 20:
                    continue
                mask = polygon_mask(size, region.outline) != 0
                sharpness = float(np.square(detail[mask]).sum() / gray.size)
                corners = None if region.corners is None else region.corners * scale_to_source
                paired = any(other is not region and min(other.area, region.area)
                             >= .65 * max(other.area, region.area) for other in regions)
                view = Candidate(frame_index, region.area * math.log1p(sharpness), region.area,
                                 region.outline * scale_to_source, corners, features, paired)
                index = associate(view, tracks, matcher)
                if index is None:
                    tracks.append(Track([view], view, view.area, view.paired))
                else:
                    tracks[index].add(view)
        frame_index += 1
    return tracks, samples, frame_size


def rectify(frame, corners):
    transform, size = page_transform(corners)
    return cv2.warpPerspective(frame, transform, size)


def text_evidence(image, tesseract):
    success, png = cv2.imencode(".png", image)
    if not success:
        raise ValueError("could not prepare a frame for text recognition")
    result = subprocess.run(
        [tesseract, "stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"],
        input=png.tobytes(), capture_output=True, check=True, timeout=20,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    rows = csv.DictReader(io.StringIO(result.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE)
    words, score = [], 0.0
    for row in rows:
        text = row["text"] or ""
        letters = sum(character.isalpha() for character in text)
        confidence = float(row["conf"])
        if letters >= 3 and confidence >= 55:
            words.append(text)
            score += min(letters, 12) * (confidence / 100) ** 2
    return score, words


def orient_image(image, tesseract):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(2.5, 1900 / max(gray.shape))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    evidence = []
    for turns in range(4):
        score, words = text_evidence(np.ascontiguousarray(np.rot90(gray, -turns)), tesseract)
        evidence.append((score, words, turns))
    evidence.sort(key=lambda item: item[0], reverse=True)
    score, words, turns = evidence[0]
    runner_up = evidence[1][0]
    if len(words) < 2 or score < 6 or score - runner_up < max(3, score * 0.18):
        return None
    return turns, [round(item[0], 2) for item in sorted(evidence, key=lambda item: item[2])], words


def select_reference(capture, candidates, score_orientation, *, max_attempts=None, fallback=False,
                     prefer_separated=False):
    ranked = sorted(candidates, key=lambda item: (item.corners is not None,
                                                   prefer_separated and item.paired, item.score),
                    reverse=True)
    best = None
    for candidate in ranked[:max_attempts]:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, candidate.frame):
            continue
        ok, frame = capture.read()
        if not ok:
            continue
        if candidate.corners is None:
            mask = polygon_mask(frame.shape[1::-1], candidate.outline)
            # Neutral paper tone keeps neighboring text out of OCR.
            scored = np.where(mask[..., None] != 0, frame, 245).astype(np.uint8)
            image = np.where(mask[..., None] != 0, frame, 0).astype(np.uint8)
        else:
            image = scored = rectify(frame, candidate.corners)
        if best is None:
            best = candidate, image, None
        if score_orientation is None:
            return best
        evidence = score_orientation(scored)
        if evidence is not None:
            return candidate, image, evidence
    return best if fallback else None


def orientation_reference(video, sample_rate, score_orientation):
    capture = open_video(video)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("the video did not report a usable frame rate")
        tracks, samples, frame_size = inspect_video(capture, fps, sample_rate)
        if frame_size is None:
            raise ValueError("the video contained no decodable frames")
        reference, target = None, None
        ranked = sorted(tracks, key=lambda track: track.support, reverse=True)
        if len(ranked) >= 2 and ranked[1].support >= .80 * ranked[0].support:
            raise ValueError("target sheet is ambiguous: unlinked sheet candidates have comparable support")
        for track in ranked:
            candidate_reference = select_reference(capture, track.views, score_orientation)
            if candidate_reference is not None:
                reference, target = candidate_reference, track
                break
            if len(track.views) > 1:
                break
        if reference is None:
            raise ValueError("orientation is uncertain in the sampled frames")
    finally:
        capture.release()

    return describe_reference(reference, target, fps, samples, frame_size)


def describe_reference(reference, target, fps, samples, frame_size):
    candidate, image, evidence = reference
    turns, scores, words = evidence if evidence is not None else (0, [], [])
    corners = candidate.corners
    upright = np.ascontiguousarray(np.rot90(image, -turns))
    return upright, {
        "coverage": "partial" if corners is None else "complete",
        "frame_index": candidate.frame,
        "timestamp_seconds": round(candidate.frame / fps, 3),
        "sampled_frames": samples,
        "complete_sheet_candidates": sum(view.corners is not None for view in target.views),
        "target_sightings": len(target.views),
        "display_frame_size": list(frame_size),
        "orientation": "text" if evidence is not None else "unverified",
        "rotation_clockwise": turns * 90,
        "source_corners": None if corners is None else np.roll(
            corners, turns, axis=0
        ).round(2).tolist(),
        "target_observations": [
            {"frame_index": view.frame, "outline": view.outline.round(2).tolist()}
            for view in target.views
        ],
        "ocr_scores_by_clockwise_rotation": dict(zip((0, 90, 180, 270), scores)),
        "recognized_words": words,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Select and orient a reference image of a printed sheet from video."
    )
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new PNG reference path")
    parser.add_argument("--sample-rate", type=float, default=4, help="target samples per second")
    args = parser.parse_args()
    if not math.isfinite(args.sample_rate) or args.sample_rate <= 0:
        parser.error("--sample-rate must be greater than zero")
    if args.output.suffix.lower() != ".png":
        parser.error("--output must name a PNG file")
    if args.output.exists():
        parser.error("--output already exists")
    tesseract = shutil.which("tesseract")
    if tesseract is None:
        parser.error("Tesseract with English language data is required")
    try:
        score_orientation = functools.partial(orient_image, tesseract=tesseract)
        reference, report = orientation_reference(args.video, args.sample_rate, score_orientation)
        success, png = cv2.imencode(".png", reference)
        if not success:
            raise ValueError("failed to encode the reference image")
        with args.output.open("xb") as output:
            output.write(png.tobytes())
    except subprocess.CalledProcessError as error:
        print("Tesseract failed: " + error.stderr.decode().strip(), file=sys.stderr)
        return 1
    except (ValueError, OSError, subprocess.TimeoutExpired, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
