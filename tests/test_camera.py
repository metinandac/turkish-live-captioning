import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch

import numpy as np

from turkce_altyazi.camera import CameraError,camera_check,ensure_model,FaceLandmarkerDetector,CameraOverlay
from turkce_altyazi.face_tracking import FaceTracker,FrameTracks,TrackedFace
from test_face_tracking import face


class CameraTests(unittest.TestCase):
    def backend(self):
        cv=MagicMock()
        cv.error=RuntimeError
        cv.VideoCapture.return_value.isOpened.return_value=True
        cv.VideoCapture.return_value.read.return_value=(True,np.zeros((80,100,3),dtype=np.uint8))
        cv.waitKey.return_value=ord('q')
        cv.getWindowProperty.return_value=1
        detector=MagicMock()
        detector.detect.return_value=[]
        detector.appearance.return_value=[]
        overlay=MagicMock()
        overlay.draw.side_effect=lambda cv,frame,*rest:frame
        return cv,detector,overlay

    def run_session(self,cv,detector,overlay):
        ticks=iter((1_000_000_000,1_000_000_001,1_000_000_002,1_000_000_003))
        with patch('sys.stdout',new_callable=io.StringIO):
            return camera_check(0,cv_backend=cv,detector_factory=lambda:detector,
                                overlay_factory=lambda:overlay,clock=lambda:next(ticks))

    def assert_closed(self,cv,detector):
        cv.VideoCapture.return_value.release.assert_called_once()
        detector.close.assert_called_once()
        cv.destroyAllWindows.assert_called_once()

    def test_q_and_repeated_session_cleanup(self):
        for _ in range(2):
            cv,detector,overlay=self.backend()
            self.assertIsNone(self.run_session(cv,detector,overlay))
            result=overlay.draw.call_args.args[2]
            self.assertEqual(result.captured_at_ns,1_000_000_001)
            self.assertEqual(result.frame_index,0)
            self.assert_closed(cv,detector)

    def test_close_window_and_ctrl_c_release_all_resources(self):
        for mode in ('closed','property_error','interrupt'):
            with self.subTest(mode=mode):
                cv,detector,overlay=self.backend()
                cv.waitKey.return_value=-1
                if mode=='closed':cv.getWindowProperty.return_value=0
                if mode=='property_error':cv.getWindowProperty.side_effect=RuntimeError
                if mode=='interrupt':cv.VideoCapture.return_value.read.side_effect=KeyboardInterrupt
                self.run_session(cv,detector,overlay)
                self.assert_closed(cv,detector)

    def test_no_camera_and_read_failure_have_distinct_errors(self):
        cv,detector,overlay=self.backend()
        cv.VideoCapture.return_value.isOpened.return_value=False
        with self.assertRaisesRegex(CameraError,'Kamera 0 açılamadı'):
            self.run_session(cv,detector,overlay)
        cv.VideoCapture.return_value.release.assert_called_once()
        detector.close.assert_called_once()
        cv.destroyAllWindows.assert_not_called()
        cv,detector,overlay=self.backend()
        cv.VideoCapture.return_value.read.return_value=(False,None)
        with self.assertRaisesRegex(CameraError,'görüntü okunamadı'):
            self.run_session(cv,detector,overlay)
        self.assert_closed(cv,detector)

    def test_negative_camera_is_rejected_without_loading_model(self):
        factory=MagicMock()
        with self.assertRaisesRegex(CameraError,'Kamera numarası'):
            camera_check(-1,detector_factory=factory)
        factory.assert_not_called()

    def test_window_closed_during_inference_is_not_recreated_by_imshow(self):
        cv,detector,overlay=self.backend()
        cv.waitKey.return_value=-1
        cv.getWindowProperty.side_effect=[1,0]
        self.run_session(cv,detector,overlay)
        cv.imshow.assert_called_once()
        self.assert_closed(cv,detector)

    def test_original_ns_and_strict_mediapipe_ms_are_separate(self):
        cv,detector,overlay=self.backend()
        cv.waitKey.side_effect=[-1,ord('q')]
        self.assertIsNone(self.run_session(cv,detector,overlay))
        result=overlay.draw.call_args.args[2]
        self.assertEqual(result.captured_at_ns,1_000_000_002)
        self.assertEqual([c.args[1] for c in detector.detect.call_args_list],[0,1])
        self.assert_closed(cv,detector)

    def test_visible_count_is_independent_of_person_number_and_dormant_gallery(self):
        overlay=CameraOverlay.__new__(CameraOverlay)
        overlay.font=MagicMock()
        cv=MagicMock()
        cv.cvtColor.side_effect=lambda frame,*unused:frame
        result=FrameTracks(0,1000,(TrackedFace(6,face(.5),'tracked'),),(),(),(1,2,3,4,5))
        with patch('PIL.ImageDraw.Draw') as draw:
            overlay.draw(cv,np.zeros((120,200,3),dtype=np.uint8),result,0)
        messages=[call.args[1] for call in draw.return_value.text.call_args_list]
        self.assertTrue(messages[0].startswith('Görünen yüz: 1 |'))
        self.assertIn('Takip ID 6',messages)

    def test_session_exit_clears_enrolled_gallery_and_input_features(self):
        instances=[]
        snapshots=[]
        class Tracker(FaceTracker):
            def clear(self):
                snapshots.extend(v for p in self.people.values() for v in p.templates)
                super().clear()
        def factory():
            tracker=Tracker();instances.append(tracker);return tracker
        cv,detector,overlay=self.backend()
        cv.waitKey.side_effect=[-1,-1,ord('q')]
        detector.detect.return_value=[face(.3)]
        inputs=[]
        def appearance(*unused):
            vector=np.zeros(128,dtype=np.float32);vector[0]=1
            inputs.append(vector)
            return [vector]
        detector.appearance.side_effect=appearance
        ticks=iter((0,1_000_000_000,1_150_000_000,1_300_000_000))
        with patch('turkce_altyazi.camera.FaceTracker',side_effect=factory),patch('sys.stdout',new_callable=io.StringIO):
            camera_check(cv_backend=cv,detector_factory=lambda:detector,
                         overlay_factory=lambda:overlay,clock=lambda:next(ticks))
        self.assertEqual(len(snapshots),3)
        self.assertTrue(all(not np.count_nonzero(v) for v in snapshots+inputs))
        self.assertFalse(instances[0].people or instances[0].pending or instances[0].bindings)
        self.assert_closed(cv,detector)

    def test_inference_error_is_sanitized_and_resources_close(self):
        cv,detector,overlay=self.backend()
        detector.detect.side_effect=RuntimeError('private-test-token')
        with self.assertRaises(CameraError) as error:
            self.run_session(cv,detector,overlay)
        self.assertNotIn('private-test-token',str(error.exception))
        self.assert_closed(cv,detector)

    def test_cleanup_failure_still_closes_other_resources_and_reports_failure(self):
        cv,detector,overlay=self.backend()
        cv.VideoCapture.return_value.release.side_effect=RuntimeError('private-test-token')
        with self.assertRaisesRegex(CameraError,'kapanışı doğrulanamadı'):
            self.run_session(cv,detector,overlay)
        detector.close.assert_called_once()
        cv.destroyAllWindows.assert_called_once()

    def test_diagnostics_output_failure_does_not_skip_camera_cleanup(self):
        cv,detector,overlay=self.backend()
        reporter=MagicMock()
        reporter.close.side_effect=OSError('private-test-token')
        ticks=iter((0,1_000_000_000))
        with patch('turkce_altyazi.camera_diagnostics.CameraDiagnostics',return_value=reporter), \
                patch('sys.stdout',new_callable=io.StringIO):
            with self.assertRaisesRegex(CameraError,'tanılama çıktısı'):
                camera_check(cv_backend=cv,detector_factory=lambda:detector,diagnostics=True,
                             overlay_factory=lambda:overlay,clock=lambda:next(ticks))
        self.assert_closed(cv,detector)

    def test_existing_invalid_model_is_rejected_without_overwriting_it(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'face.task'
            path.write_bytes(b'invalid model')
            with patch('urllib.request.urlopen') as network:
                with self.assertRaisesRegex(CameraError,'eşleşmiyor'):
                    ensure_model(path)
            network.assert_not_called()
            self.assertEqual(path.read_bytes(),b'invalid model')

    def test_bad_download_does_not_leave_a_model_or_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'face.task'
            response=MagicMock()
            response.__enter__.return_value.read.return_value=b'wrong model'
            with patch('urllib.request.urlopen',return_value=response),patch('sys.stdout',new_callable=io.StringIO):
                with self.assertRaisesRegex(CameraError,'özet kontrolü'):
                    ensure_model(path)
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_adapter_converts_landmarks_to_normalized_face_and_mouth(self):
        detector=FaceLandmarkerDetector.__new__(FaceLandmarkerDetector)
        detector.cv=MagicMock()
        detector.mp=MagicMock()
        detector.landmarker=MagicMock()
        detector.lip_indices=[1,2,3]
        points=[SimpleNamespace(x=-.1,y=.1),SimpleNamespace(x=.4,y=.6),
                SimpleNamespace(x=.6,y=.6),SimpleNamespace(x=.5,y=.7),SimpleNamespace(x=1.1,y=.9)]
        detector.landmarker.detect_for_video.return_value=SimpleNamespace(face_landmarks=[points])
        detection=detector.detect(np.zeros((80,100,3),dtype=np.uint8),42)[0]
        self.assertEqual(detection.box,(0.,.1,1.,.9))
        self.assertEqual(detection.mouth,((.4,.6),(.6,.6),(.5,.7)))
        points[0].x=float('nan')
        with self.assertRaisesRegex(CameraError,'sonlu olmayan'):
            detector.detect(np.zeros((80,100,3),dtype=np.uint8),43)
