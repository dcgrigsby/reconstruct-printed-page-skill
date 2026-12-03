from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SheetRegion:
    outline: np.ndarray
    corners: np.ndarray | None
    area: float
    geometry: float


def intersection(first, second):
    return cv2.intersectConvexConvex(first.astype(np.float32), second.astype(np.float32))[0]


def segment(mask, frame_area):
    height, width = mask.shape
    margin = min(width, height) * .012
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < .018 * frame_area:
            continue
        hull = cv2.convexHull(contour)
        filled = area / cv2.contourArea(hull)
        if filled < .83:
            continue
        outline = cv2.approxPolyDP(hull, 1.35, True).reshape(-1, 2)
        if len(outline) < 3:
            continue
        x, y = contour.reshape(-1, 2).T
        inside = (x.min() >= margin and x.max() < width - margin
                  and y.min() >= margin and y.max() < height - margin)
        quad = cv2.approxPolyDP(contour, .018 * cv2.arcLength(contour, True), True)
        corners = None
        if inside and area >= .12 * frame_area and len(quad) == 4 and cv2.isContourConvex(quad):
            quad_area = cv2.contourArea(quad)
            points = quad.reshape(4, 2)
            edges = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
            if min(area, quad_area) / max(area, quad_area) >= .93 and edges.max() / edges.min() <= 3:
                if cv2.contourArea(quad, oriented=True) < 0:
                    points = points[::-1]
                corners = np.roll(points, -int(points.sum(axis=1).argmin()), axis=0)
        # An irregular bright patch completely within the image is weaker
        # evidence than a cropped sheet that actually meets the camera edge.
        if corners is None and inside and filled < .93:
            continue
        regions.append(SheetRegion(outline, corners, area / frame_area, filled))
    return sorted(regions, key=lambda region: region.area, reverse=True)[:4]


def find_sheet_regions(gray):
    """Choose a plausible separation of sheets in one frame."""
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    paper_level = int(np.percentile(smooth, 85))
    thresholds = sorted({max(125, int(otsu)), 170, 185, 195, 205, 215,
                         max(125, paper_level - 6)})
    partitions = []
    for threshold in thresholds:
        _, mask = cv2.threshold(smooth, threshold, 255, cv2.THRESH_BINARY)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        for surface in (mask, closed):
            regions = segment(surface, gray.size)
            if regions:
                partitions.append(regions)
    if not partitions:
        return []

    def score(regions):
        return sum(r.area * r.geometry * (1.35 if r.corners is not None else .83)
                   for r in regions) + .055 * (len(regions) - 1)

    best = max(partitions, key=score)
    largest = best[0]
    largest_area = cv2.contourArea(largest.outline)

    def enclosed(region):
        size = cv2.contourArea(region.outline)
        return intersection(largest.outline, region.outline) >= .96 * size

    # A lower threshold can weld two sheets across the divider. Favor a
    # plausible split supported by a different threshold over that union.
    splits = [
        regions for regions in partitions if len(regions) >= 2
        and regions[0].area < largest.area * .97
        and sum(r.area for r in regions if enclosed(r)) >= largest.area * .76
        and sum(enclosed(r) for r in regions) >= 2
    ]
    if splits:
        best = max(splits, key=score)
    if len(best) == 1 and best[0] is largest:
        # Retain the bright-paper-on-pale-backing case.
        outer = cv2.fillConvexPoly(np.zeros_like(gray), largest.outline, 255)
        for group in sorted(partitions, key=score, reverse=True):
            inner = group[0]
            if (inner.corners is None or inner.area >= .93 * largest.area
                    or cv2.contourArea(inner.outline) < .25 * largest_area or not enclosed(inner)):
                continue
            interior = cv2.fillConvexPoly(np.zeros_like(gray), inner.outline, 255)
            rim = cv2.bitwise_and(outer, cv2.bitwise_not(interior))
            if cv2.mean(smooth, mask=interior)[0] > cv2.mean(smooth, mask=rim)[0] + 18:
                return group
    return best
