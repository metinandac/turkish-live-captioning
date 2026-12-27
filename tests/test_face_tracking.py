import unittest

from turkce_altyazi.face_tracking import FaceDetection, _MotionTracker


def face(x,y=.5,size=.14):
    return FaceDetection((x-size/2,y-size/2,x+size/2,y+size/2),
                         ((x-.02,y+.02),(x+.02,y+.02),(x,y+.04)))


class MotionTrackingTests(unittest.TestCase):
    def test_detection_order_is_not_identity_and_motion_crosses_positions(self):
        tracker=_MotionTracker()
        for index,(left,right) in enumerate(((.2,.7),(.3,.6),(.4,.5),(.5,.4),(.6,.3))):
            # Input order changes, then the people cross horizontal positions.
            detections=[face(left),face(right)]
            if index%2:
                detections.reverse()
            result=tracker.update(detections,1_000_000_000+index*100_000_000)
            by_x={round((f.detection.box[0]+f.detection.box[2])/2,2):f.track_id for f in result.faces}
            self.assertEqual(by_x[left],1)
            self.assertEqual(by_x[right],2)
            self.assertFalse(result.missing_ids)

    def test_short_loss_retains_id_and_long_loss_gets_new_id(self):
        tracker=_MotionTracker()
        first=tracker.update([face(.3)],1_000_000_000)
        self.assertEqual(first.faces[0].track_id,1)
        lost=tracker.update([],1_200_000_000)
        self.assertEqual(lost.missing_ids,(1,))
        returned=tracker.update([face(.31)],1_600_000_000)
        self.assertEqual((returned.faces[0].track_id,returned.faces[0].state),(1,'reacquired'))
        expired=tracker.update([face(.31)],2_600_000_000)
        self.assertEqual(expired.expired_ids,(1,))
        self.assertEqual(expired.faces[0].track_id,2)

    def test_ambiguous_match_has_no_forced_id_or_new_identity(self):
        tracker=_MotionTracker()
        tracker.update([face(.3,size=.3),face(.7,size=.3)],1_000_000_000)
        uncertain=tracker.update([face(.5,size=.3)],1_100_000_000)
        self.assertIsNone(uncertain.faces[0].track_id)
        self.assertEqual(uncertain.faces[0].state,'ambiguous')
        self.assertEqual(uncertain.missing_ids,(1,2))
        restored=tracker.update([face(.7,size=.3),face(.3,size=.3)],1_200_000_000)
        self.assertEqual([f.track_id for f in restored.faces],[2,1])

    def test_head_motion_and_size_change_keep_id(self):
        tracker=_MotionTracker()
        tracker.update([face(.3)],1_000_000_000)
        result=tracker.update([face(.32,.52,size=.16)],1_100_000_000)
        self.assertEqual(result.faces[0].track_id,1)

    def test_monotonic_clock_and_bounded_missing_tracks(self):
        tracker=_MotionTracker()
        tracker.update([],100)
        with self.assertRaises(ValueError):tracker.update([],100)
        with self.assertRaises(ValueError):tracker.update([],99)
        with self.assertRaises(ValueError):tracker.update([face(.5)]*5,101)
        for i in range(50):
            tracker.update([face(.05+.018*i,size=.01)],1_000_000_000+i*10_000_000)
        self.assertLessEqual(len(tracker.tracks),16)

    def test_invalid_landmark_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            FaceDetection((0,0,1,float('nan')),((0,0),(1,0),(1,1)))
