import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from turkce_altyazi import __main__
from turkce_altyazi.live import RATE, LiveError, WindowProcessor
from turkce_altyazi.live_speakers import LiveSpeakerError


class SchedulingTests(unittest.TestCase):
    def test_optimized_windows_cover_every_sample_and_keep_two_second_overlap(self):
        seen, timings = [], []
        class Model:
            def transcribe(self, audio, **options):
                seen.append((round(float(audio[0])*RATE),len(audio)))
                return iter([]), None
        processor = WindowProcessor(Model(), lambda *args: None, step_seconds=4,
                                    overlap_seconds=2, on_timing=timings.append)
        audio = np.arange(int(18.5*RATE), dtype=np.float32)/RATE
        for block in np.array_split(audio,185):
            processor.feed(block)
        processor.finish()
        self.assertEqual(seen, [(0,2*RATE),(0,6*RATE),(4*RATE,6*RATE),
                                (8*RATE,6*RATE),(12*RATE,6*RATE),(16*RATE,int(2.5*RATE))])
        covered = np.zeros(len(audio),dtype=bool)
        for start,length in seen:
            covered[start:start+length] = True
        self.assertTrue(covered.all(), 'No old audio may be skipped to catch up')
        self.assertEqual([t['advance_s'] for t in timings], [2,4,4,4,4,.5])

    def test_finish_without_new_audio_does_not_decode_again_or_repeat_final_words(self):
        calls, events = [], []
        class Model:
            def transcribe(self, audio, **options):
                calls.append(len(audio))
                return iter([SimpleNamespace(words=[SimpleNamespace(start=1,end=1.8,word='Merhaba')])]),None
        processor = WindowProcessor(Model(),lambda *event:events.append(event),step_seconds=4,overlap_seconds=2)
        processor.feed(np.full(2*RATE,.1,dtype=np.float32))
        processor.finish()
        processor.finish()
        self.assertEqual(calls,[2*RATE])
        self.assertEqual([w.text for kind,words,_ in events if kind=='final' for w in words],['Merhaba'])

    def test_queue_failure_is_not_reported_as_microphone_open_failure(self):
        for options,error in (([],LiveError),(['--diarize'],LiveSpeakerError)):
            with self.subTest(options=options), patch.object(sys,'argv',['app','live',*options]), \
                    patch('turkce_altyazi.live.live',side_effect=error('Whisper ses kuyruğu doldu')), \
                    contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as caught:
                    __main__.main()
            self.assertEqual(caught.exception.code,1)
            self.assertIn('Whisper ses kuyruğu doldu',stderr.getvalue())
            self.assertNotIn('Mikrofon açılamadı',stderr.getvalue())

    def test_cpu_thread_limits_are_explicit_and_default_model_is_unchanged(self):
        with patch.object(sys,'argv',['app','live','--diarize']), patch('turkce_altyazi.live.live') as live:
            __main__.main()
        live.assert_called_once_with('small',None,None,diarize=True,cpu_threads=4,diart_threads=2)
