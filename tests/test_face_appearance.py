import unittest
from unittest.mock import MagicMock

import numpy as np

from turkce_altyazi.face_appearance import FaceAppearance
from test_face_tracking import face


class AppearanceTests(unittest.TestCase):
    def row(self):
        return np.array([10,10,100,100,20,40,80,40,50,65,30,90,70,90,.95],dtype=np.float32)

    def test_profile_small_and_clipped_faces_are_not_identity_evidence(self):
        row=self.row()
        self.assertTrue(FaceAppearance.usable(row,120,120))
        row[8]=25
        self.assertFalse(FaceAppearance.usable(row,120,120))
        row=self.row();row[2]=30
        self.assertFalse(FaceAppearance.usable(row,120,120))
        row=self.row();row[0]=-5
        self.assertFalse(FaceAppearance.usable(row,120,120))

    def model(self,blur):
        model=FaceAppearance.__new__(FaceAppearance)
        model.detector=MagicMock()
        model.recognizer=MagicMock()
        model.cv=MagicMock()
        model.detector.detect.return_value=(None,np.array([self.row()]))
        crop=np.ones((112,112,3),dtype=np.uint8)
        model.recognizer.alignCrop.return_value=crop
        model.recognizer.feature.return_value=np.ones((1,128),dtype=np.float32)
        gray=np.full((112,112),94,dtype=np.uint8)
        gray[:,56:]=106
        model.cv.cvtColor.return_value=gray
        model.cv.Laplacian.return_value.var.return_value=blur
        return model,crop

    def test_blurry_face_does_not_extract_a_template_and_crop_is_cleared(self):
        model,crop=self.model(0)
        output=model.extract(np.zeros((120,120,3),dtype=np.uint8),[face(.5,size=.8)])
        self.assertEqual(output,[None])
        self.assertEqual(model.diagnostics[0]['reason'],'sharpness_low')
        self.assertEqual(model.diagnostics[0]['sharpness'],0)
        self.assertEqual(model.diagnostics[0]['sharpness_min'],60)
        model.recognizer.feature.assert_not_called()
        self.assertFalse(np.count_nonzero(crop))

    def test_usable_face_yields_normalized_feature_without_retaining_crop(self):
        model,crop=self.model(100)
        vector=model.extract(np.zeros((120,120,3),dtype=np.uint8),[face(.5,size=.8)])[0]
        self.assertEqual(vector.shape,(128,))
        self.assertEqual(model.diagnostics[0]['reason'],'feature_ready')
        self.assertAlmostEqual(float(np.linalg.norm(vector)),1.,places=6)
        self.assertFalse(np.count_nonzero(crop))
        model.close()
        self.assertIsNone(model.detector)
        self.assertIsNone(model.recognizer)

    def test_dark_but_structured_face_is_not_rejected_by_mean_brightness(self):
        model,crop=self.model(68.42)
        gray=np.full((112,112),18,dtype=np.uint8)
        gray[:,56:]=42  # mean 30, matching the reported failure without an image
        model.cv.cvtColor.return_value=gray
        vector=model.extract(np.zeros((120,120,3),dtype=np.uint8),[face(.5,size=.8)])[0]
        self.assertIsNotNone(vector)
        check=model.diagnostics[0]
        self.assertEqual(check['reason'],'feature_ready')
        self.assertEqual(check['brightness'],30)
        self.assertEqual(check['contrast_span'],24)
        self.assertEqual(check['sharpness_min'],60)

    def test_saturated_or_flat_crop_remains_rejected(self):
        for value,reason in ((0,'exposure_clipped'),(255,'exposure_clipped'),(30,'contrast_low')):
            with self.subTest(value=value):
                model,crop=self.model(100)
                model.cv.cvtColor.return_value=np.full((112,112),value,dtype=np.uint8)
                vector=model.extract(np.zeros((120,120,3),dtype=np.uint8),[face(.5,size=.8)])[0]
                self.assertIsNone(vector)
                self.assertEqual(model.diagnostics[0]['reason'],reason)
                model.recognizer.feature.assert_not_called()
