import io
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

from turkce_altyazi import __main__
from turkce_altyazi.camera_diagnostics import CameraDiagnostics,scalars
from turkce_altyazi.face_tracking import FaceTracker
from test_face_tracking import face
from test_person_identity import feature


class DiagnosticsTests(unittest.TestCase):
    def test_only_allowlisted_scalar_measurements_are_printable(self):
        data=dict(reason='sharpness_low',sharpness=12.5,sharpness_min=60,
                  feature=np.ones(128),image=np.zeros((10,10,3)),token='private-test-token')
        output=scalars(data)
        text=json.dumps(output)
        self.assertEqual(output,dict(reason='sharpness_low',sharpness=12.5,sharpness_min=60))
        self.assertNotIn('private-test-token',text)
        self.assertEqual(scalars(dict(reason='private-test-token'))['reason'],'unavailable')

    def test_console_rate_limit_counters_and_final_flush(self):
        now=[0.]
        diagnostics=CameraDiagnostics(clock=lambda:now[0])
        with patch('sys.stdout',new_callable=io.StringIO) as output:
            for i in range(3):
                now[0]=i*.2
                diagnostics.observe([dict(reason='sharpness_low',sharpness=12,sharpness_min=60)],
                                    [dict(reason='appearance_missing')],width=640,height=480,visible=1,
                                    frame_gap_ms=200,read_ms=1,landmark_ms=2,appearance_ms=3,tracking_ms=1)
            self.assertEqual(len(output.getvalue().splitlines()),1)
            diagnostics.close()
        records=[json.loads(line.split('] ',1)[1]) for line in output.getvalue().splitlines()]
        self.assertEqual([r['frames'] for r in records],[1,2])
        self.assertEqual(records[-1]['reasons']['appearance:sharpness_low'],2)
        self.assertIsNone(diagnostics.latest)

    def test_slow_processed_frames_explain_confirmation_reset(self):
        tracker=FaceTracker()
        for i in range(5):
            result=tracker.update([face(.3)],1_000_000_000+i*800_000_000,[feature(0)])
        self.assertIsNone(result.faces[0].track_id)
        check=tracker.diagnostics[0]
        self.assertEqual(check['reason'],'enrollment_confirming')
        self.assertEqual(check['reset'],'gap_exceeded')
        self.assertEqual(check['confirmation_gap_ms'],800)
        self.assertEqual(check['max_gap_ms'],750)
        self.assertEqual(check['hits'],1)

    def test_feature_instability_is_distinct_from_quality_rejection(self):
        tracker=FaceTracker()
        for i in range(5):
            tracker.update([face(.3)],1_000_000_000+i*150_000_000,[feature(i%2)])
        check=tracker.diagnostics[0]
        self.assertEqual(check['reset'],'feature_changed')
        self.assertEqual(check['stability'],0)
        self.assertEqual(check['stability_min'],.75)

    def test_success_reports_satisfied_multi_observation_conditions(self):
        tracker=FaceTracker()
        for i in range(3):
            result=tracker.update([face(.3)],1_000_000_000+i*150_000_000,[feature(0)])
        self.assertEqual(result.faces[0].track_id,1)
        check=tracker.diagnostics[0]
        self.assertEqual(check['reason'],'enrolled')
        self.assertEqual((check['hits'],check['span_ms']),(3,300))

    def test_camera_diagnostics_flag_is_passed_to_camera_command(self):
        with patch.object(sys,'argv',['app','camera-check','--diagnostics']), \
                patch('turkce_altyazi.camera.camera_check') as camera:
            __main__.main()
        camera.assert_called_once_with(0,diagnostics=True)
