"""Diart kurulumu veya model erişimi olmadan akış penceresi kontrolleri."""

import unittest
import io
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from turkce_altyazi.diart_probe import (
    RATE, run, stream_windows, summarize_turns, local_channel_count, validate_cluster_capacity,
)


class ProbeWindowTests(unittest.TestCase):
    def test_capacity_rejects_two_globals_for_three_local_channels(self):
        with self.assertRaises(ValueError):
            validate_cluster_capacity(3, 2)
        validate_cluster_capacity(3, 3)
        validate_cluster_capacity(3, 20)
        specs = SimpleNamespace(classes=["local0", "local1", "local2"])
        wrapper = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(specifications=specs)))
        self.assertEqual(local_channel_count(wrapper), 3)

    def test_repeated_fragments_of_one_cluster_remain_one_and_fail_return_check(self):
        result = summarize_turns([(0, 1, "speaker0"), (0.5, 1.5, "speaker0"), (3, 4, "speaker0")])
        self.assertEqual(result["speaker_count"], 1)
        self.assertFalse(result["returning_cluster_observed"])
        self.assertEqual(result["legacy_speaker_count"], 1)

    def test_first_cluster_return_is_detected_without_renaming_ids(self):
        result = summarize_turns([(4, 5, "raw-Z"), (0, 1, "raw-Z"), (2, 3, "raw-X")])
        self.assertEqual(result["speaker_count"], 2)
        self.assertEqual(result["exclusive_sequence"], ["raw-Z", "raw-X", "raw-Z"])
        self.assertTrue(result["returning_cluster_observed"])

    def test_overlapping_fragment_order_does_not_fake_a_return(self):
        result = summarize_turns([(0, 2, "A"), (1, 2, "B"), (2, 4, "A")])
        self.assertTrue(result["legacy_returning_cluster_observed"])
        self.assertFalse(result["returning_cluster_observed"])
        self.assertEqual(result["speaker_count"], 2)

    def test_returning_later_cluster_is_not_first_speaker_return(self):
        result = summarize_turns([(0, 1, "A"), (2, 3, "B"), (4, 5, "C"), (6, 7, "B")])
        self.assertFalse(result["returning_cluster_observed"])
        self.assertEqual(result["speaker_count"], 3)

    def test_empty_output_does_not_invent_clusters(self):
        result = summarize_turns([])
        self.assertEqual(result["speaker_count"], 0)
        self.assertFalse(result["returning_cluster_observed"])

    def test_denied_model_access_stops_before_loading_or_streaming_without_secret_output(self):
        class Denied(Exception):
            response = SimpleNamespace(status_code=403)
        model = MagicMock()
        api = SimpleNamespace(whoami=lambda: {"name": "private-account-test-only"})
        hub = SimpleNamespace(HfApi=MagicMock(return_value=api),
                              hf_hub_url=MagicMock(return_value="private-url-test-only"),
                              get_hf_file_metadata=MagicMock(side_effect=Denied("private-token-test-only")))
        with patch.dict("sys.modules", {
            "diart": SimpleNamespace(), "diart.models": SimpleNamespace(SegmentationModel=model, EmbeddingModel=model),
            "torch": SimpleNamespace(), "torchaudio": SimpleNamespace(),
            "pyannote.core": SimpleNamespace(SlidingWindowFeature=object), "huggingface_hub": hub,
        }), patch("importlib.metadata.version", return_value="test-version"), \
                patch("turkce_altyazi.diart_probe.get_hf_token", return_value="private-token-test-only"), \
                patch("turkce_altyazi.diart_probe.run_stream") as stream, \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(run("test.wav"), 1)
        text = output.getvalue()
        self.assertEqual(text.count("HTTP=403"), 2)
        self.assertIn("WAV streaming simulation: SKIP", text)
        for secret in ("private-token-test-only", "private-account-test-only", "private-url-test-only"):
            self.assertNotIn(secret, text)
        stream.assert_not_called()
        model.from_pretrained.assert_not_called()

    def test_initial_and_final_audio_are_included_on_session_timeline(self):
        audio = np.arange(RATE + 123, dtype=np.float32).reshape(-1, 1)
        windows = list(stream_windows(audio))
        self.assertEqual(windows[0][0], -4.5)
        for start, chunk in windows:
            self.assertEqual(chunk.shape, (5 * RATE, 1))
            offset = round(start * RATE)
            left, right = max(0, offset), min(len(audio), offset + len(chunk))
            if right > left:
                np.testing.assert_array_equal(chunk[left-offset:right-offset], audio[left:right])
        last_frame = len(audio) - 1
        self.assertTrue(any(round(start*RATE) <= last_frame < round(start*RATE)+len(chunk)
                            for start, chunk in windows))
        self.assertTrue(all(round((b[0]-a[0])*RATE) == RATE//2 for a,b in zip(windows, windows[1:])))


if __name__ == "__main__":
    unittest.main()
