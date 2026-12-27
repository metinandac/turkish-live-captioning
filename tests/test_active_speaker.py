import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from turkce_altyazi.active_speaker import classify,audio_state,contiguous_tracks,summarize,validate_report,review_result,file_digest,analyze
from turkce_altyazi.active_speaker_media import nearest_frames,crop_parameters,talknet_crop,MediaInfo
from turkce_altyazi.talknet_backend import ActiveSpeakerError,WEIGHTS_SHA256,SOURCE_COMMIT


def observation(id,state='unknown',reason='test'):
    return dict(id=id,state=state,reason=reason)


class ActiveSpeakerTests(unittest.TestCase):
    def test_silence_missing_audio_and_uncalibrated_margin_are_unknown(self):
        self.assertEqual(classify(9,True,-60),('unknown','audio_quiet'))
        self.assertEqual(classify(9,False,-10),('unknown','audio_missing'))
        self.assertEqual(classify(.1,True,-10),('unknown','score_margin'))
        self.assertEqual(classify(float('nan'),True,-10),('unknown','score_unavailable'))
        self.assertEqual(classify(.5,True,-10)[0],'speaking')
        self.assertEqual(classify(-.5,True,-10)[0],'not_speaking')

    def test_audio_gate_uses_sample_time_and_coverage(self):
        pcm=np.full(16000,3276,dtype=np.int16);coverage=np.ones(16000,dtype=bool)
        available,level=audio_state(pcm,coverage,8000)
        self.assertTrue(available);self.assertAlmostEqual(level,-20,places=2)
        coverage[6400:9600]=False
        self.assertFalse(audio_state(pcm,coverage,8000)[0])

    def test_identity_gaps_split_face_clips_without_filling_missing_faces(self):
        frames=[dict(faces=[observation(1)]),dict(faces=[]),dict(faces=[observation(1)])]
        tracks=contiguous_tracks(frames)
        self.assertEqual([t['indices'] for t in tracks],[[0],[2]])

    def test_independent_speaker_states_do_not_force_a_winner(self):
        frames=[dict(time=0,faces=[observation(1,'speaking'),observation(2,'speaking')]),
                dict(time=.04,faces=[]),dict(time=.08,faces=[observation(2,'not_speaking')])]
        intervals=summarize(frames,0,.12)
        first=[i for i in intervals if i['start']==0 and i['state']=='speaking']
        self.assertEqual({i['id'] for i in first},{1,2})
        self.assertTrue(any(i['id']==1 and i['state']=='unknown' and i['start']==.04 for i in intervals))
        self.assertTrue(any(i['id'] is None and i['start']==.04 for i in intervals))

    def test_no_reliable_face_still_produces_unknown_interval(self):
        result=summarize([dict(time=1,faces=[]),dict(time=1.04,faces=[])],1,1.08)
        self.assertEqual(len(result),1)
        self.assertEqual((result[0]['id'],result[0]['state'],result[0]['end']),(None,'unknown',1.08))

    def test_report_cannot_overwrite_input_or_unrelated_user_file(self):
        with tempfile.TemporaryDirectory() as directory:
            video=Path(directory)/'input.mp4';video.write_bytes(b'private video')
            with self.assertRaises(ActiveSpeakerError):validate_report(video,video)
            unrelated=Path(directory)/'config.json';unrelated.write_text('{}')
            with self.assertRaises(ActiveSpeakerError):validate_report(unrelated,video)
            self.assertEqual(video.read_bytes(),b'private video')
            self.assertEqual(unrelated.read_text(),'{}')
            own=Path(directory)/'asd.json'
            own.write_text(json.dumps(dict(kind='turkce-altyazi.active-speaker.v1')))
            validate_report(own,video)

    def test_nearest_pts_sampling_and_large_gap_are_explicit(self):
        rows=list(nearest_frames([(0,'a'),(.05,'b'),(.10,'c'),(.15,'d')],[0,.04,.08,.12]))
        self.assertEqual([value for t,value in rows],['a','b','c','c'])
        self.assertIsNone(list(nearest_frames([(0,'a'),(1,'b')],[.5]))[0][1])
        self.assertEqual(list(nearest_frames([(0,'a'),(.08,'b')],[.04]))[0][1],'a')

    def test_official_crop_geometry_and_median_do_not_shrink_short_tracks(self):
        params=crop_parameters([[.2,.2,.8,.8]]*3,200,200)
        np.testing.assert_allclose(params,[[100,100,60]]*3)
        image=np.full((200,200,3),120,dtype=np.uint8)
        crop=talknet_crop(image,params[0])
        self.assertEqual(crop.shape,(112,112));self.assertEqual(crop.dtype,np.uint8)
        self.assertEqual(int(crop.mean()),120)

    def review_fixture(self,directory):
        source=Path(directory)/'source.mp4';source.write_bytes(b'example video bytes')
        report=Path(directory)/'asd.json'
        face=dict(id=1,box=[.1,.1,.8,.8],state='speaking',reason='talknet_positive',raw_score=2,score=2,
                  feature=[999]*128)
        data=dict(kind='turkce-altyazi.active-speaker.v1',input_sha256=file_digest(source),
                  weights_sha256=WEIGHTS_SHA256,source_commit=SOURCE_COMMIT,start=0,end=.08,
                  frames=[dict(time=0,faces=[face]),dict(time=.04,faces=[face])],timings={},audio_alignment={})
        report.write_text(json.dumps(data),encoding='utf-8')
        return source,report

    def test_review_preserves_pts_without_model_and_omits_unknown_face_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            source,report=self.review_fixture(directory)
            pcm=np.ones(1280,dtype=np.int16)
            with patch('turkce_altyazi.active_speaker.media_info',return_value=MediaInfo(1,0,0,0,20,1)), \
                    patch('turkce_altyazi.active_speaker.decode_audio',return_value=(pcm,np.ones(1280,dtype=bool))), \
                    patch('turkce_altyazi.active_speaker.TalkNetCPU') as model:
                result=review_result(source,report)
            self.assertEqual([f['time'] for f in result.frames],[0,.04])
            self.assertNotIn('feature',result.frames[0]['faces'][0])
            model.assert_not_called()
            result.close();self.assertFalse(pcm.any())

    def test_review_rejects_changed_source_video(self):
        with tempfile.TemporaryDirectory() as directory:
            source,report=self.review_fixture(directory)
            source.write_bytes(b'changed video')
            with self.assertRaisesRegex(ActiveSpeakerError,'eşleşmiyor'):review_result(source,report)

    def test_interrupt_closes_decoder_models_and_clears_audio(self):
        from unittest.mock import MagicMock
        class Reader:
            def __init__(self):self.closed=False
            def __iter__(self):return iter([(0,np.zeros((120,200,3),dtype=np.uint8))])
            def close(self):self.closed=True
        reader=Reader();model=MagicMock();detector=MagicMock();tracker=MagicMock()
        detector.detect.side_effect=KeyboardInterrupt
        pcm=np.ones(16000,dtype=np.int16);coverage=np.ones(16000,dtype=bool)
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'source.mp4';source.write_bytes(b'example')
            with patch('turkce_altyazi.active_speaker.TalkNetCPU',return_value=model), \
                    patch('turkce_altyazi.active_speaker.FaceLandmarkerDetector',return_value=detector), \
                    patch('turkce_altyazi.active_speaker.FaceTracker',return_value=tracker), \
                    patch('turkce_altyazi.active_speaker.media_info',return_value=MediaInfo(1,0,0,0,20,1)), \
                    patch('turkce_altyazi.active_speaker.decode_audio',return_value=(pcm,coverage)), \
                    patch('turkce_altyazi.active_speaker.video_frames',return_value=reader):
                with self.assertRaises(KeyboardInterrupt):analyze(source)
        model.close.assert_called_once();detector.close.assert_called_once();tracker.clear.assert_called_once()
        self.assertTrue(reader.closed)
        self.assertFalse(pcm.any() or coverage.any())
