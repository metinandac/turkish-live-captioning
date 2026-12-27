from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from turkce_altyazi.active_speaker_media import decode_audio,MediaInfo
from turkce_altyazi.talknet_backend import ActiveSpeakerError


def frame(pts,count=100):
    return SimpleNamespace(pts=pts,time_base=Fraction(1,16000),
                           to_ndarray=lambda:np.arange(1,count+1,dtype=np.int16).reshape(1,-1))


class AudioTimelineTests(unittest.TestCase):
    def decode(self,frames):
        class Container:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def decode(self,**kwargs):return iter(frames)
        class Resampler:
            def __init__(self,**kwargs):pass
            def resample(self,value):return [] if value is None else [value]
        stats={}
        info=MediaInfo(1,0,.25,0,20,1)
        with patch('av.open',return_value=Container()),patch('av.AudioResampler',Resampler):
            pcm,coverage=decode_audio('unused',info,0,1,stats)
        return pcm,coverage,stats

    def test_audio_start_offset_is_not_removed(self):
        pcm,coverage,_=self.decode([frame(4000)])
        self.assertFalse(coverage[:4000].any())
        np.testing.assert_array_equal(pcm[4000:4100],np.arange(1,101))

    def test_small_pts_jitter_preserves_all_pcm_and_reports_adjustment(self):
        pcm,coverage,stats=self.decode([frame(0),frame(99)])
        np.testing.assert_array_equal(pcm[:200],np.tile(np.arange(1,101),2))
        self.assertTrue(coverage[:200].all())
        self.assertEqual(stats['jitter_adjustments'],1)
        self.assertEqual(stats['max_jitter_samples'],1)

    def test_real_gap_stays_uncovered_and_large_overlap_is_rejected(self):
        pcm,coverage,_=self.decode([frame(0),frame(160)])
        self.assertFalse(coverage[100:160].any())
        self.assertFalse(pcm[100:160].any())
        with self.assertRaises(ActiveSpeakerError):self.decode([frame(0),frame(50)])
