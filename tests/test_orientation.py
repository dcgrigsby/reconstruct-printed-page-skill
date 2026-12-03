import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "skills" / "reconstruct-printed-page" / "scripts" / "orient.py"


class OrientationTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def make_video(self, frames):
        height, width = frames[0].shape[:2]
        filename = self.directory / "input.mp4"
        writer = cv2.VideoWriter(
            str(filename), cv2.VideoWriter_fourcc(*"mp4v"), 8, (width, height)
        )
        self.assertTrue(writer.isOpened())
        for still in frames:
            writer.write(still)
        writer.release()
        return filename

    def drawing(self):
        page = np.full((420, 600, 3), 240, dtype=np.uint8)
        for y, text in [
            (90, "AIRPLANE DRAWING"),
            (155, "FUSELAGE STATION"),
            (220, "LEFT WING ASSEMBLY"),
            (285, "VERTICAL STABILIZER"),
        ]:
            cv2.putText(page, text, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (25, 25, 25), 2, cv2.LINE_AA)
        return page

    def run_tool(self, frame):
        blank = np.full_like(frame, 35)
        return self.run_tool_on_frames([blank] * 12 + [frame] * 12 + [blank] * 6)

    def run_tool_on_frames(self, frames):
        filename = self.make_video(frames)
        output = self.directory / "reference.png"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(filename), "--output", str(output)],
            capture_output=True, text=True, timeout=45,
        )
        return result, output

    def test_finds_delayed_complete_sheet_and_turns_it_upright(self):
        page = cv2.rotate(self.drawing(), cv2.ROTATE_90_CLOCKWISE)
        frame = np.full((760, 600, 3), 35, dtype=np.uint8)
        frame[80:680, 90:510] = page
        result, output = self.run_tool(frame)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["coverage"], "complete")
        self.assertEqual(report["rotation_clockwise"], 270)
        self.assertGreaterEqual(report["timestamp_seconds"], 1.5)
        self.assertEqual(len(report["source_corners"]), 4)
        height, width = cv2.imread(str(output)).shape[:2]
        self.assertGreater(width, height)
        self.assertLess(abs(width / height - 600 / 420), 0.04)

    def test_orients_cropped_sheet_without_claiming_complete_coverage(self):
        crop = self.drawing()[:, :550]
        frame = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        result, output = self.run_tool(frame)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["coverage"], "partial")
        self.assertEqual(report["rotation_clockwise"], 90)
        self.assertIsNone(report["source_corners"])
        corrected = cv2.imread(str(output))
        self.assertEqual(corrected.shape, crop.shape)

    def test_tries_a_nearby_complete_frame_when_the_top_candidate_is_unreadable(self):
        unreadable = np.full((760, 600, 3), 35, dtype=np.uint8)
        unreadable[20:730, 30:570] = 240
        for y in range(60, 700, 15):
            cv2.line(unreadable, (45, y), (555, y), (25, 25, 25), 2)

        readable = np.full_like(unreadable, 35)
        readable[80:680, 90:510] = cv2.rotate(self.drawing(), cv2.ROTATE_90_CLOCKWISE)
        result, _ = self.run_tool_on_frames([unreadable, unreadable, readable])
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["coverage"], "complete")
        self.assertEqual(report["frame_index"], 2)

    def test_uses_paper_corners_on_a_light_mounting_board(self):
        frame = np.full((620, 820, 3), 35, dtype=np.uint8)
        frame[30:590, 30:790] = 190
        frame[100:520, 110:710] = self.drawing()
        result, output = self.run_tool_on_frames([frame] * 3)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["coverage"], "complete")
        self.assertTrue(np.allclose(
            report["source_corners"],
            [[110, 100], [709, 100], [709, 519], [110, 519]],
            atol=4,
        ), report["source_corners"])
        self.assertLess(abs(cv2.imread(str(output)).shape[1] - 600), 10)

    def test_ambiguous_frame_produces_no_reference(self):
        frame = np.full((500, 600, 3), 35, dtype=np.uint8)
        frame[50:450, 50:550] = 240
        result, output = self.run_tool(frame)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("orientation is uncertain", result.stderr)
        self.assertFalse(output.exists())

    def test_keeps_the_main_sheet_when_a_neighbor_enters_from_either_side(self):
        page = self.drawing()
        page[:, :5] = (35, 105, 185)
        frames = []
        for left in (80, 170):
            frame = np.full((540, 860, 3), 29, dtype=np.uint8)
            frame[60:480, left:left + 600] = page
            if left == 80:
                frame[60:480, left + 604:] = (183, 228, 246)
            else:
                frame[60:480, :left - 4] = (183, 228, 246)
            frames.extend([frame] * 6)
        result, output = self.run_tool_on_frames(frames)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["coverage"], "complete")
        x = np.array(report["source_corners"])[:, 0]
        self.assertLess(abs(np.ptp(x) - 600), 12)
        width = cv2.imread(str(output)).shape[1]
        self.assertLess(abs(width - 600), 12)

    def test_equally_present_pages_surface_ambiguous_intent(self):
        page = self.drawing()
        neighbor = page[::-1, :, :].copy()
        cv2.putText(neighbor, "SECOND DOCUMENT", (37, 225), cv2.FONT_HERSHEY_SIMPLEX,
                    1.15, (20, 20, 20), 2, cv2.LINE_AA)
        frame = np.full((520, 1360, 3), 30, dtype=np.uint8)
        frame[50:470, 36:636] = page
        frame[50:470, 710:1310] = neighbor
        result, output = self.run_tool_on_frames([frame] * 8)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("target sheet is ambiguous", result.stderr)
        self.assertFalse(output.exists())

    def test_partial_target_excludes_a_neighbor_from_the_tracked_outline(self):
        cropped = self.drawing()[:, :520]
        frame = np.full((540, 520, 3), 29, dtype=np.uint8)
        frame[28:448] = cropped
        frame[453:] = (182, 227, 247)
        result, output = self.run_tool_on_frames([frame] * 8)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["coverage"], "partial")
        self.assertGreaterEqual(report["target_sightings"], 2)
        for view in report["target_observations"]:
            self.assertLess(np.max(np.asarray(view["outline"])[:, 1]), 451)
        image = cv2.imread(str(output))
        self.assertTrue(np.all(image[475:, :, :] == 0))

    def test_weak_divider_does_not_widen_the_main_sheet(self):
        page = self.drawing()
        frame = np.full((540, 940, 3), 29, dtype=np.uint8)
        frame[60:480, 55:655] = page
        neighbor = frame.copy()
        neighbor[60:480, 655:659] = 225
        neighbor[60:480, 659:879] = 239
        cv2.putText(neighbor, "NOTES", (680, 185), cv2.FONT_HERSHEY_SIMPLEX,
                    1.3, (28, 28, 28), 2, cv2.LINE_AA)
        result, output = self.run_tool_on_frames([frame] * 4 + [neighbor] * 8)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(abs(cv2.imread(str(output)).shape[1] - 600), 12)


if __name__ == "__main__":
    unittest.main()
