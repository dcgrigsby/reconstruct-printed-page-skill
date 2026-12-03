import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from composite import InkGroup, choose_ink_sources


SCRIPT = Path(__file__).resolve().parents[1] / "skills" / "reconstruct-printed-page" / "scripts" / "composite.py"


class CompositeTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def composite(self, images, masks=None, coherent=False):
        source = self.directory / "registered"
        source.mkdir()
        height, width = images[0].shape[:2]
        if masks is None:
            masks = [np.full((height, width), 255, np.uint8)] * len(images)
        entries = []
        for index, (image, mask) in enumerate(zip(images, masks, strict=True)):
            filename = f"image-{index}.png"
            mask_name = f"mask-{index}.png"
            self.assertTrue(cv2.imwrite(str(source / filename), image))
            self.assertTrue(cv2.imwrite(str(source / mask_name), mask))
            entries.append({"frame_index": index * 30, "status": "registered",
                            "timestamp_seconds": index, "image": filename, "mask": mask_name})
        (source / "registration.json").write_text(json.dumps({
            "canvas_size": [width, height], "reference_frame": 0, "frames": entries,
        }))
        output = self.directory / "composite"
        options = ["--coherent-strokes"] if coherent else []
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(source / "registration.json"),
             "--output-dir", str(output), *options], capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        image = cv2.imread(str(output / "composite.png"), cv2.IMREAD_UNCHANGED)
        sources = cv2.imread(str(output / "source-index.png"), cv2.IMREAD_UNCHANGED)
        support = cv2.imread(str(output / "quality-support.png"), cv2.IMREAD_UNCHANGED)
        report = json.loads((output / "composite.json").read_text())
        return image, sources, support, report

    def drawing(self):
        image = np.full((320, 400, 3), (224, 231, 238), dtype=np.uint8)
        for y in range(25, 310, 16):
            cv2.line(image, (12, y), (389, y), (127, 145, 171), 1, cv2.LINE_AA)
        for x in range(30, 380, 38):
            cv2.line(image, (x, 20), (x + 12, 300), (80, 119, 166), 1, cv2.LINE_AA)
        return image

    def test_recovers_glare_and_shadow_from_different_observations(self):
        clean = self.drawing()
        glare, shadow, third = (clean.copy() for _ in range(3))
        glare[30:151, 45:181] = np.clip(glare[30:151, 45:181].astype(float) * 0.18 + 218, 0, 255)
        shadow[170:290, 205:355] = shadow[170:290, 205:355] * 0.56
        third[35:150, 224:355] = cv2.GaussianBlur(third, (15, 15), 3)[35:150, 224:355]
        output, provenance, _, report = self.composite([glare, shadow, third])
        result = output[:, :, :3].astype(float)
        for box in (np.s_[60:120, 75:150], np.s_[200:260, 235:325], np.s_[65:120, 255:325]):
            error = np.abs(result[box] - clean[box]).mean()
            self.assertLess(error, 2.5)
        mapping = {item["source_id"]: item["frame_index"] for item in report["sources"]}
        self.assertNotEqual(mapping[int(provenance[90, 100])], 0)
        self.assertNotEqual(mapping[int(provenance[220, 275])], 30)

    def test_uses_masked_observation_and_leaves_unseen_pixels_transparent(self):
        image = self.drawing()
        mask = np.full(image.shape[:2], 255, np.uint8)
        mask[:120, :90] = 0
        output, sources, support, _ = self.composite([image], [mask])
        self.assertTrue(np.array_equal(output[:, :, 3], mask))
        self.assertTrue(np.array_equal(output[mask == 255, :3], image[mask == 255]))
        self.assertTrue(np.all(sources[mask == 0] == 0))
        self.assertTrue(np.all(sources[mask == 255] == 1))
        self.assertTrue(np.all(support[mask == 0] == 0))

    def test_keeps_detail_when_most_views_are_washed_out(self):
        clean = self.drawing()
        washed_out = clean.copy()
        washed_out[35:255, 40:340] = np.clip(
            clean[35:255, 40:340].astype(float) * 0.08 + 236, 0, 255
        )
        output, provenance, _, report = self.composite([washed_out, washed_out, clean])
        box = np.s_[65:220, 70:305]
        self.assertLess(np.abs(output[box][:, :, :3].astype(float) - clean[box]).mean(), 4)
        mapping = {item["source_id"]: item["frame_index"] for item in report["sources"]}
        self.assertEqual(mapping[int(provenance[110, 150])], 60)

    def test_prefers_agreeing_linework_over_a_shifted_sharp_view(self):
        clean = self.drawing()
        shifted = np.roll(clean, (2, 2), axis=(0, 1))
        output, _, _, _ = self.composite([shifted, clean, clean])
        box = np.s_[45:270, 45:355]
        self.assertLess(np.abs(output[box][:, :, :3].astype(float) - clean[box]).mean(), 1)

    def test_restores_a_clean_word_when_fusion_degrades_its_strokes(self):
        clean = np.full((220, 360, 3), 235, np.uint8)
        for y, text in [(65, "ASSEMBLY"), (115, "WING STATION"), (165, "LEFT RIB")]:
            cv2.putText(clean, text, (28, y), cv2.FONT_HERSHEY_SIMPLEX, .8,
                        (65, 65, 65), 1, cv2.LINE_AA)
        softer = cv2.GaussianBlur(clean, (5, 5), .45)
        shifted = [np.roll(softer, (y, 2), axis=(0, 1)) for y in (1, 1, 0)]
        output, sources, _, report = self.composite([*shifted, clean])
        ink = clean[:, :, 0] < 170
        self.assertLess(np.abs(output[ink, :3].astype(float) - clean[ink]).mean(), 5)
        self.assertGreater(np.mean(sources[ink] == 4), .90)
        self.assertEqual(report.get("comparison_frame"), 90)

    def test_corrects_the_sharpest_views_moderate_exposure_shift(self):
        clean = self.drawing()
        blurred = cv2.GaussianBlur(clean, (9, 9), 1.4)
        bright = cv2.add(clean, np.full_like(clean, 8))
        output, provenance, _, _ = self.composite([blurred, blurred, bright])
        box = np.s_[50:265, 45:355]
        self.assertGreater(np.mean(provenance[box] == 3), 0.75)
        self.assertLess(np.abs(output[box][:, :, :3].astype(float) - clean[box]).mean(), 4)

    def test_keeps_even_paper_tone_when_the_sharper_view_is_darker(self):
        clean = self.drawing()
        wide = cv2.GaussianBlur(clean, (9, 9), 1.4)
        closeup = cv2.subtract(clean, np.full_like(clean, 19))
        output, sources, _, _ = self.composite([wide, wide, closeup])
        box = np.s_[60:265, 45:355]
        paper = np.all(clean[box] == (224, 231, 238), axis=2)
        strokes = clean[box][:, :, 0] < 140
        self.assertGreater(np.mean(sources[box][strokes] == 3), 0.8)
        self.assertLess(np.abs(output[box][paper, :3].astype(float) - clean[box][paper]).mean(), 3)
        self.assertLess(np.abs(output[box][strokes, :3].astype(float) - clean[box][strokes]).mean(), 4)

    def test_single_clean_view_can_outvote_two_shadowed_views(self):
        clean = self.drawing()
        shadow = clean.copy()
        shadow[35:255, 40:340] = clean[35:255, 40:340] * 0.55
        output, provenance, support, _ = self.composite([shadow, shadow, clean])
        box = np.s_[70:220, 75:300]
        self.assertLess(np.abs(output[box][:, :, :3].astype(float) - clean[box]).mean(), 3)
        self.assertGreater(np.mean(provenance[box] == 3), 0.95)
        self.assertGreater(np.mean(support[box] > 0), 0.95)

    def test_veiling_glare_can_be_removed_below_sensor_clipping(self):
        clean = self.drawing()
        glare = clean.copy()
        glare[35:255, 40:340] = clean[35:255, 40:340].astype(float) * 0.12 + 222
        output, provenance, _, _ = self.composite([glare, glare, clean])
        box = np.s_[70:220, 75:300]
        self.assertLess(np.abs(output[box][:, :, :3].astype(float) - clean[box]).mean(), 4)
        self.assertGreater(np.mean(provenance[box] == 3), 0.95)

    def overlapping_word_views(self):
        clean = np.full((224, 320, 3), 230, np.uint8)
        cv2.putText(clean, "AILERON", (32, 109), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (63, 63, 63), 2, cv2.LINE_AA)
        cv2.line(clean, (30, 159), (250, 159), (75, 75, 75), 1, cv2.LINE_AA)
        left, right = clean.copy(), clean.copy()
        left[:, 120:] = left[:, 120:] * 0.56
        right[:, :120] = right[:, :120] * 0.56
        return clean, left, right

    def test_one_view_supplies_a_word_and_a_line_across_the_band_boundary(self):
        clean, left, right = self.overlapping_word_views()
        output, sources, _, report = self.composite([left, right, clean], coherent=True)
        ink = clean[:, :, 0] < 140
        self.assertGreaterEqual(report["coherent_groups"], 2)
        self.assertTrue(np.all(sources[ink] == 3))
        self.assertLess(np.abs(output[ink, :3].astype(float) - clean[ink]).mean(), 3)

    def test_finds_words_hidden_by_a_saturated_reference(self):
        clean, left, right = self.overlapping_word_views()
        clipped = np.full_like(clean, 255)
        _, sources, _, report = self.composite([clipped, left, right, clean], coherent=True)
        self.assertGreaterEqual(report["coherent_groups"], 2)
        self.assertTrue(np.all(sources[clean[:, :, 0] < 140] == 4))

    def test_keeps_partial_strokes_when_no_view_covers_the_group(self):
        clean = np.full((120, 240, 3), 230, np.uint8)
        cv2.line(clean, (30, 64), (209, 64), (80, 80, 80), 1, cv2.LINE_AA)
        left = np.zeros(clean.shape[:2], np.uint8)
        right = left.copy()
        left[:, :132] = right[:, 100:] = 255
        output, sources, _, report = self.composite([clean, clean], [left, right], coherent=True)
        self.assertEqual(report["coherent_groups"], 0)
        self.assertTrue(np.all(output[:, :, 3] == 255))
        self.assertTrue(np.array_equal(output[64, 30:210, :3], clean[64, 30:210]))
        self.assertEqual((sources[64, 35], sources[64, 200]), (1, 2))

    def test_considers_other_whole_views_when_the_lowest_score_fails_a_cutoff(self):
        shape = (5, 20)
        ink = np.ones(shape, bool)
        winners = np.full(shape, 2)
        costs = np.float32([[5.6] * 20 + [1.14] * 80,
                            [5.0] * 20 + [1.7375] * 80, [0] * 100]).reshape(3, *shape)
        valid = np.ones_like(costs, bool)
        artifacts = np.zeros_like(valid)
        artifacts[2] = True
        group = InkGroup(1, 0, 0, 20, 5)
        forced = choose_ink_sources(winners, costs, valid, artifacts,
                                    (ink, ink, [group], 0, set()))
        self.assertTrue(forced.all())
        self.assertTrue(np.all(winners == 1))


if __name__ == "__main__":
    unittest.main()
