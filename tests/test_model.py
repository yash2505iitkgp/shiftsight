import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import shiftsight as ss

class TestShiftSight(unittest.TestCase):
    def test_render_deterministic_and_feature_finite(self):
        for k in ss.KINDS:
            a=ss.image(9,k,321)
            np.testing.assert_array_equal(a,ss.image(9,k,321))
            self.assertEqual((a.shape,a.dtype),((48,48),np.uint8))
            self.assertEqual(ss.features(a).shape,(10,))
            self.assertTrue(np.all(np.isfinite(ss.features(a))))

    def test_defect_layer_changes_pixels_under_fixed_nuisance_seed(self):
        clean=ss.image(1,"clean",23)
        for k in ss.KINDS[1:]:
            self.assertGreater(np.count_nonzero(clean != ss.image(1,k,23)),0)

    def test_dataset_no_seed_overlap_and_labels_balanced_within_batch(self):
        rows=ss.all_rows(4)
        self.assertEqual(len({row[2] for row in rows}),len(rows))
        for batch in range(10):
            for k in ss.KINDS:
                self.assertEqual(sum(row[0]==batch and row[1]==k for row in rows),4)

    def test_threshold_validation_and_confusion(self):
        y=np.array([False,True,False,True])
        p=np.array([.1,.6,.4,.8])
        cut=ss.threshold(y,p)
        self.assertAlmostEqual(cut,.6)
        self.assertEqual(ss.metrics(y,p,cut)["tp"],2)
        self.assertEqual(ss.metrics(y,p,cut)["fp"],0)

    def test_end_to_end_small(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            data=ss.run(out,count=12)
            self.assertEqual(data["counts"],{"train":192,"validation":96,"test":96})
            self.assertEqual(set(data["report"]["by_batch"]),{"I","J"})
            self.assertTrue(all(x["batch"] in {"I","J"} for x in data["gallery"]))
            self.assertNotIn("__MODEL_DATA__",(out/"ShiftSight-Demo.html").read_text())
            self.assertEqual(data["counts"],json.loads((out/"results.json").read_text())["counts"])

if __name__=="__main__":
    unittest.main()
