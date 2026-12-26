"""Model gerektirmeden zaman eşleştirme ve güvenli hata kontrolleri."""

import io
import logging
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from turkce_altyazi.diarization import (
    DiarizationError, Turn, UNKNOWN, align_segments, load_pipeline,
    match_speaker, speaker_labels, transcribe_diarized,
)
from turkce_altyazi.transcription import transcribe


def segment(start, end, text, words=None):
    return SimpleNamespace(start=start, end=end, text=text, words=words)


def word(start, end, text):
    return SimpleNamespace(start=start, end=end, word=text)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        # Model kimlikleri sayısal sırayla gelmek zorunda değildir.
        self.turns = [Turn(4, 6, "raw-B"), Turn(2, 4, "raw-A"), Turn(0, 2, "raw-B")]

    def test_first_appearance_and_returning_speaker(self):
        captions = list(align_segments([
            segment(0, 1, "Merhaba"), segment(2, 3, "Hazırım"), segment(4, 5, "Başlayalım"),
        ], self.turns, 6))
        self.assertEqual([c.speaker for c in captions], ["Kişi 1", "Kişi 2", "Kişi 1"])

    def test_switch_inside_one_asr_segment_uses_words(self):
        captions = list(align_segments([segment(1, 3, "Merhaba evet", [
            word(1, 1.8, " Merhaba"), word(2.2, 3, " evet"),
        ])], self.turns, 6))
        self.assertEqual([(c.speaker, c.text) for c in captions], [("Kişi 1", "Merhaba"), ("Kişi 2", "evet")])

    def test_word_crossing_change_is_unknown(self):
        captions = list(align_segments([segment(1.8, 2.2, "sınır", [word(1.8, 2.2, "sınır")])], self.turns, 6))
        self.assertEqual(captions[0].speaker, UNKNOWN)

    def test_no_words_does_not_force_mixed_segment_to_one_speaker(self):
        captions = list(align_segments([segment(1.9, 3.9, "Karışık bölüm")], self.turns, 6))
        self.assertEqual(captions[0].speaker, UNKNOWN)

    def test_overlap_gap_and_zero_duration_are_unknown(self):
        turns = [Turn(0, 2, "A"), Turn(0.5, 1.5, "B")]
        labels = speaker_labels(turns)
        for start, end in [(0.5, 1.5), (2, 3), (1, 1)]:
            with self.subTest(start=start, end=end):
                self.assertEqual(match_speaker(start, end, turns, labels), UNKNOWN)

    def test_duplicate_same_speaker_intervals_do_not_inflate_coverage(self):
        turns = [Turn(0, 0.5, "A"), Turn(0, 0.5, "A")]
        self.assertEqual(match_speaker(0, 1, turns, speaker_labels(turns)), UNKNOWN)

    def test_clips_to_recording_duration_and_preserves_unknown_text(self):
        captions = list(align_segments([segment(-0.1, 6.2, "Tüm metin")], [], 6))
        self.assertEqual((captions[0].start, captions[0].end, captions[0].text), (0, 6, "Tüm metin"))
        self.assertEqual(captions[0].speaker, UNKNOWN)

    def test_missing_word_timestamp_falls_back_without_losing_text(self):
        captions = list(align_segments([segment(1, 3, "eksik zaman", [word(None, None, "eksik")])], self.turns, 6))
        self.assertEqual(captions[0].text, "eksik zaman")
        self.assertEqual(captions[0].speaker, UNKNOWN)

    def test_invalid_times_are_rejected(self):
        for start, end in [(2, 1), (0, float("nan"))]:
            with self.subTest(start=start, end=end), self.assertRaises(DiarizationError):
                list(align_segments([segment(start, end, "metin")], [], 6))


class PipelineTests(unittest.TestCase):
    def test_adapter_uses_same_audio_and_regular_overlapping_annotation(self):
        audio = np.zeros(4 * 16000, dtype=np.float32)
        annotation = SimpleNamespace(itertracks=lambda **kw: iter([
            (SimpleNamespace(start=0, end=4), None, "A"),
            (SimpleNamespace(start=1, end=2), None, "B"),
        ]))
        pipeline = MagicMock(return_value=SimpleNamespace(speaker_diarization=annotation))
        model = MagicMock()
        model.transcribe.return_value = (iter([segment(0, 4, "Bir iki üç", [
            word(0.1, 0.8, "Bir"), word(1.1, 1.8, "iki"), word(3, 3.5, "üç"),
        ])]), None)
        tensor = MagicMock()
        torch = SimpleNamespace(from_numpy=MagicMock(return_value=tensor))
        with patch.dict("sys.modules", {"torch": torch}), \
                patch("turkce_altyazi.diarization.load_pipeline", return_value=pipeline), \
                patch("faster_whisper.audio.decode_audio", return_value=audio), \
                patch("turkce_altyazi.transcription.load_model", return_value=model):
            captions = list(transcribe_diarized("test.wav"))
        self.assertEqual([c.speaker for c in captions], ["Kişi 1", UNKNOWN, "Kişi 1"])
        self.assertIs(torch.from_numpy.call_args.args[0], audio)
        self.assertIs(model.transcribe.call_args.args[0], audio)
        self.assertEqual(pipeline.call_args.kwargs, {"num_speakers": 2})
        self.assertEqual(pipeline.call_args.args[0]["sample_rate"], 16000)

    def test_missing_token_has_actionable_error(self):
        with patch.dict(os.environ, {"HF_TOKEN": ""}), self.assertRaisesRegex(DiarizationError, "HF_TOKEN"):
            load_pipeline()

    def test_access_error_does_not_expose_token_in_exception_or_logs(self):
        token = "test-only-not-a-credential"
        def fail(*args, **kwargs):
            print(token)
            logging.error(token)
            raise RuntimeError(token)
        pipeline = SimpleNamespace(from_pretrained=fail)
        torch = SimpleNamespace(device=lambda name: name)
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {"HF_TOKEN": token}), patch.dict("sys.modules", {
            "torch": torch, "pyannote.audio": SimpleNamespace(Pipeline=pipeline),
        }), patch("sys.stdout", stdout), patch("sys.stderr", stderr):
            with self.assertRaises(DiarizationError) as caught:
                load_pipeline()
        self.assertNotIn(token, str(caught.exception) + stdout.getvalue() + stderr.getvalue())
        self.assertIsNone(caught.exception.__cause__)

    def test_pipeline_runs_on_cpu_and_receives_token_only_as_argument(self):
        pipeline = MagicMock()
        factory = MagicMock(return_value=pipeline)
        with patch.dict(os.environ, {"HF_TOKEN": "test-only"}), patch.dict("sys.modules", {
            "torch": SimpleNamespace(device=lambda value: value),
            "pyannote.audio": SimpleNamespace(Pipeline=SimpleNamespace(from_pretrained=factory)),
        }):
            self.assertIs(load_pipeline(), pipeline)
        pipeline.to.assert_called_once_with("cpu")
        self.assertEqual(factory.call_args.kwargs, {"token": "test-only"})

    def test_reuses_turkish_transcription_options(self):
        model = MagicMock()
        model.transcribe.return_value = (iter([]), None)
        list(transcribe(model, "test.wav", word_timestamps=True))
        self.assertEqual(model.transcribe.call_args.kwargs, {
            "language": "tr", "task": "transcribe", "beam_size": 5, "word_timestamps": True,
        })


if __name__ == "__main__":
    unittest.main()
