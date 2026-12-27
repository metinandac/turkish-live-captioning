import unittest
from unittest.mock import patch

import numpy as np

from turkce_altyazi.face_tracking import FaceTracker
from test_face_tracking import face


def feature(index):
    vector=np.zeros(128,dtype=np.float32)
    vector[index]=1
    return vector


class PersonIdentityTests(unittest.TestCase):
    def enroll(self,tracker,features,now=1_000_000_000,positions=None):
        positions=positions or [.3+.4*i for i in range(len(features))]
        for offset in (0,150_000_000,300_000_000):
            result=tracker.update([face(x) for x in positions],now+offset,features)
        return result

    def test_multiple_observations_required_and_visible_count_is_not_id_count(self):
        tracker=FaceTracker()
        pending=tracker.update([face(.3)],1_000_000_000,[feature(0)])
        self.assertIsNone(pending.faces[0].track_id)
        self.assertEqual(pending.visible_count,1)
        result=self.enroll(tracker,[feature(0)],1_100_000_000)
        self.assertEqual(result.faces[0].track_id,1)
        self.assertEqual(result.visible_count,1)

    def test_head_turn_and_short_missing_do_not_enroll_more_people(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0)])
        turned=tracker.update([face(.31,size=.08)],1_450_000_000,[None])
        self.assertIsNone(turned.faces[0].track_id)
        self.assertEqual((turned.faces[0].candidate_id,turned.faces[0].state),(1,'coasting'))
        lost=tracker.update([],1_600_000_000,[])
        self.assertEqual(lost.missing_ids,(1,))
        # No quality feature after a gap: retain identity in memory, do not guess.
        uncertain=tracker.update([face(.3)],1_750_000_000,[None])
        self.assertIsNone(uncertain.faces[0].track_id)
        returned=self.enroll(tracker,[feature(0)],1_900_000_000)
        self.assertEqual(returned.faces[0].track_id,1)
        self.assertEqual(len(tracker.people),1)

    def test_repeated_long_exits_return_to_one_session_identity(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0)])
        for cycle in range(6):
            now=(4+cycle*4)*1_000_000_000
            missing=tracker.update([],now,[])
            self.assertEqual(missing.dormant_ids,(1,))
            returned=self.enroll(tracker,[feature(0)],now+100_000_000,positions=[.6])
            self.assertEqual(returned.faces[0].track_id,1)
            self.assertEqual(returned.visible_count,1)
        self.assertEqual(tracker.next_id,2)

    def test_different_person_at_same_position_does_not_inherit_identity(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0)])
        changed=tracker.update([face(.3)],1_450_000_000,[feature(1)])
        self.assertIsNone(changed.faces[0].track_id)
        result=self.enroll(tracker,[feature(1)],1_600_000_000)
        self.assertEqual(result.faces[0].track_id,2)
        self.assertEqual(result.visible_count,1)
        returned=self.enroll(tracker,[feature(0)],4_000_000_000)
        self.assertEqual(returned.faces[0].track_id,1)

    def test_low_quality_replacement_never_inherits_confirmed_identity(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0)])
        uncertain=tracker.update([face(.3)],1_450_000_000,[None])
        self.assertIsNone(uncertain.faces[0].track_id)
        result=self.enroll(tracker,[feature(1)],1_600_000_000)
        self.assertEqual(result.faces[0].track_id,2)

    def test_two_people_swap_positions_and_detection_order(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0),feature(1)])
        for index,(a,b) in enumerate(((.4,.6),(.5,.5),(.6,.4),(.7,.3))):
            detections=[face(a),face(b)]
            features=[feature(0),feature(1)]
            if index%2:
                detections.reverse();features.reverse()
            result=tracker.update(detections,1_450_000_000+index*150_000_000,features)
            # Exact geometric overlap may remain unassigned; never swap known IDs.
            for detected,vector in zip(result.faces,features):
                if detected.track_id is not None:
                    self.assertEqual(detected.track_id,1 if vector[0] else 2)
        confirmed=self.enroll(tracker,[feature(0),feature(1)],2_200_000_000,positions=[.7,.3])
        self.assertEqual([f.track_id for f in confirmed.faces],[1,2])

    def test_similar_candidates_and_in_between_features_stay_unknown(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0),feature(1)])
        ambiguous=(feature(0)+feature(1))/np.sqrt(2)
        result=tracker.update([face(.3)],1_450_000_000,[ambiguous])
        self.assertIsNone(result.faces[0].track_id)
        self.assertEqual(len(tracker.people),2)

    def test_single_false_return_match_does_not_reidentify(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0)])
        result=tracker.update([face(.6)],5_000_000_000,[feature(0)])
        self.assertIsNone(result.faces[0].track_id)
        tracker.update([face(.6)],5_150_000_000,[None])
        result=tracker.update([face(.6)],5_300_000_000,[feature(0)])
        self.assertIsNone(result.faces[0].track_id)

    def test_in_between_similarity_neither_reuses_nor_creates_identity(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0)])
        uncertain=.5*feature(0)+np.sqrt(.75)*feature(1)
        for index in range(6):
            result=tracker.update([face(.3)],2_000_000_000+index*150_000_000,[uncertain])
            self.assertIsNone(result.faces[0].track_id)
        self.assertEqual(len(tracker.people),1)
        self.assertEqual(tracker.next_id,2)

    def test_absent_features_never_create_a_person_and_capacity_is_bounded(self):
        tracker=FaceTracker()
        for i in range(10):
            result=tracker.update([face(.3)],1_000_000_000+i*150_000_000,[None])
        self.assertEqual(len(tracker.people),0)
        self.assertEqual(result.visible_count,1)
        self.enroll(tracker,[feature(0)],3_000_000_000)
        with patch.object(tracker,'MAX_PEOPLE',1):
            result=self.enroll(tracker,[feature(1)],5_000_000_000)
        self.assertIsNone(result.faces[0].track_id)
        self.assertEqual(len(tracker.people),1)

    def test_clear_erases_gallery_pending_vectors_and_bindings(self):
        tracker=FaceTracker()
        self.enroll(tracker,[feature(0)])
        tracker.update([face(.3)],1_450_000_000,[feature(1)])
        samples=[v for p in tracker.people.values() for v in p.templates]
        samples += [v for p in tracker.pending.values() for v in p.samples]
        tracker.clear()
        self.assertTrue(all(not np.count_nonzero(v) for v in samples))
        self.assertFalse(tracker.people or tracker.pending or tracker.bindings or tracker.motion.tracks)
        self.assertIsNone(tracker.last_ns)
