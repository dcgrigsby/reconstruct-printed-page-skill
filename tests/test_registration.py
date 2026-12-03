import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from register import match_frames


SCRIPT = Path(__file__).resolve().parents[1] / "skills" / "reconstruct-printed-page" / "scripts" / "register.py"


def drawing(width, height):
    rng = np.random.default_rng(72)
    page = np.full((height, width, 3), 239, dtype=np.uint8)
    for y in range(27, height - 20, 36):
        for x in range(22, width - 25, 34):
            radius = int(rng.integers(3, 11))
            end = tuple((np.array([x, y]) + rng.integers(-13, 14, 2)).tolist())
            cv2.circle(page, (x, y), radius, (40, 40, 40), 1, cv2.LINE_AA)
            cv2.line(page, (x, y), end, (30, 30, 30), 2, cv2.LINE_AA)
            cv2.putText(page, str(rng.integers(10, 99)), (x - 9, y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (45, 45, 45), 1, cv2.LINE_AA)
    return page


class RegistrationTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def register(self, frames, coverage, corners=None, observations=None):
        height, width = frames[0].shape[:2]
        video = self.directory / "panning.mp4"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"mp4v"), 4, (width, height)
        )
        self.assertTrue(writer.isOpened())
        for frame in frames:
            writer.write(frame)
        writer.release()
        orientation = self.directory / "orientation.json"
        orientation.write_text(json.dumps({
            "coverage": coverage,
            "frame_index": 0,
            "display_frame_size": [width, height],
            "rotation_clockwise": 0,
            "source_corners": corners,
            "target_observations": observations,
        }))
        output = self.directory / "registered"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(video), "--orientation-report",
             str(orientation), "--output-dir", str(output), "--sample-rate", "4"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return output, json.loads((output / "registration.json").read_text())

    def check_coverage(self, output, report):
        coverage = cv2.imread(str(output / "coverage.png"), cv2.IMREAD_UNCHANGED)
        self.assertEqual(coverage.dtype, np.uint16)
        masks = [
            cv2.imread(str(output / row["mask"]), cv2.IMREAD_GRAYSCALE)
            for row in report["frames"] if row["status"] == "registered"
        ]
        self.assertTrue(np.array_equal(coverage, np.count_nonzero(masks, axis=0)))
        self.assertTrue((output / "coverage-preview.png").is_file())
        return coverage

    def test_registers_closeup_to_the_right_patch_and_rejects_blank_frame(self):
        sheet = drawing(500, 360)
        anchor = np.full((420, 560, 3), 28, dtype=np.uint8)
        anchor[30:390, 30:530] = sheet
        near = cv2.resize(sheet[25:235, 85:365], (560, 420))
        blank = np.full_like(anchor, 180)
        output, report = self.register(
            [anchor, near, blank], "complete", [[30, 30], [529, 30], [529, 389], [30, 389]]
        )
        self.assertEqual([row["status"] for row in report["frames"]],
                         ["registered", "registered", "rejected"])
        self.assertEqual(report["reference_coverage"], "complete")
        coverage = self.check_coverage(output, report)
        self.assertEqual(int(coverage[10, 10]), 1)
        self.assertEqual(int(coverage[150, 180]), 2)

        row = report["frames"][1]
        registered = cv2.imread(str(output / row["image"]))
        self.assertTrue(np.all(registered[10, 10] == 0))
        sample = np.float32([[[280, 210]]])
        mapped = cv2.perspectiveTransform(sample, np.array(row["source_to_canvas"]))[0, 0]
        self.assertTrue(np.allclose(mapped, [225, 130], atol=2), mapped)

    def test_partial_canvas_expands_through_a_neighbor_and_masks_surroundings(self):
        sheet = drawing(1040, 360)
        frames = []
        for left in (540, 270, 0):
            frame = np.full((420, 500, 3), 28, dtype=np.uint8)
            frame[30:390] = sheet[:, left:left + 500]
            frames.append(frame)
        output, report = self.register(frames, "partial")
        self.assertEqual(report["reference_coverage"], "partial")
        self.assertEqual([row["status"] for row in report["frames"]], ["registered"] * 3)
        self.assertEqual(report["frames"][2]["matched_to_frame"], 1)
        coverage = self.check_coverage(output, report)
        offset_x, offset_y = report["anchor_origin"]
        self.assertGreater(offset_x, 530)
        row = 210 + offset_y
        left_edge = offset_x - 540
        self.assertEqual(int(coverage[row, 25 + left_edge]), 1)
        self.assertEqual(int(coverage[row, 350 + left_edge]), 2)
        self.assertEqual(int(coverage[row, 620 + left_edge]), 2)
        self.assertEqual(int(coverage[row, 1000 + left_edge]), 1)
        self.assertEqual(int(coverage[5 + offset_y, 350 + offset_x]), 0)

    def test_partial_mask_excludes_a_pale_table(self):
        frame = np.full((420, 500, 3), 190, dtype=np.uint8)
        frame[30:390] = drawing(500, 360)
        output, report = self.register([frame], "partial")
        coverage = self.check_coverage(output, report)
        self.assertEqual(int(coverage[5, 210]), 0)
        self.assertEqual(int(coverage[210, 210]), 1)

    def test_partial_mask_retains_a_shadowed_page_edge(self):
        frame = np.full((420, 500, 3), 28, dtype=np.uint8)
        sheet = drawing(500, 360)
        sheet[:, :180] = np.uint8(sheet[:, :180] * 0.42)
        frame[30:390] = sheet
        output, report = self.register([frame], "partial")
        coverage = self.check_coverage(output, report)
        self.assertEqual(int(coverage[210, 80]), 1)
        self.assertEqual(int(coverage[5, 80]), 0)

    def test_partial_registration_uses_the_target_outline_instead_of_nearby_paper(self):
        frame = np.full((420, 500, 3), 32, dtype=np.uint8)
        frame[:315] = drawing(500, 315)
        frame[318:] = (178, 236, 245)
        outline = [[0, 0], [499, 0], [499, 314], [0, 314]]
        output, report = self.register(
            [frame] * 3, "partial",
            observations=[{"frame_index": index, "outline": outline} for index in range(3)],
        )
        coverage = self.check_coverage(output, report)
        offset_x, offset_y = report["anchor_origin"]
        self.assertEqual(int(coverage[100 + offset_y, 240 + offset_x]), 3)
        self.assertEqual(int(coverage[370 + offset_y, 240 + offset_x]), 0)

    def test_complete_reference_still_masks_each_tracked_observation(self):
        sheet = drawing(500, 360)
        frame = np.full((420, 560, 3), 28, dtype=np.uint8)
        frame[30:390, 30:530] = sheet
        clipped = frame.copy()
        clipped[300:390, 30:530] = (189, 229, 243)
        corners = [[30, 30], [529, 30], [529, 389], [30, 389]]
        output, report = self.register(
            [frame, clipped, frame], "complete", corners,
            observations=[
                {"frame_index": 0, "outline": corners},
                {"frame_index": 1, "outline": [[30, 30], [529, 30], [529, 299], [30, 299]]},
            ],
        )
        self.assertEqual([row["frame_index"] for row in report["frames"]], [0, 1])
        coverage = self.check_coverage(output, report)
        self.assertEqual(int(coverage[100, 180]), 2)
        self.assertEqual(int(coverage[320, 180]), 1)

    def test_partial_rejects_direct_paths_that_contradict_a_neighbor(self):
        def translation(x):
            return np.float64([[1, 0, x], [0, 1, 0], [0, 0, 1]])

        class InconsistentMatches:
            def fit(self, source, target):
                shifts = {(1, "upright"): 100, (2, "upright"): 0, (2, 1): 100}
                distance = shifts.get((source.name, target.name))
                if distance is not None:
                    return translation(distance), {"train_inliers": 30}
                return None

        samples = {index: SimpleNamespace(name=index, size=(500, 400)) for index in range(3)}
        anchor = (np.eye(3), SimpleNamespace(name="upright", size=(500, 400)))
        placements, rejected = match_frames(samples, anchor, 0, True, InconsistentMatches())
        self.assertEqual(set(placements), {0})
        self.assertEqual(set(rejected), {1, 2})


if __name__ == "__main__":
    unittest.main()
