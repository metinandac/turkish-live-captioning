"""Tanılama çıktısında gizli bilgi olmadan aşama ve hata türü ayrımı."""

import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from turkce_altyazi.diagnostics import diagnose
from turkce_altyazi.diarization import safe_error_details


class HttpFailure(Exception):
    def __init__(self, status):
        super().__init__("test-private-token URL headers body")
        self.response = SimpleNamespace(status_code=status)


class DiagnosticsTests(unittest.TestCase):
    def test_error_chain_contains_status_but_no_message_or_response_body(self):
        original = HttpFailure(403)
        wrapper = RuntimeError("test-private-token")
        wrapper.__cause__ = original
        summary = safe_error_details(wrapper)
        self.assertIn("RuntimeError <- HttpFailure", summary)
        self.assertIn("HTTP=403", summary)
        for secret in ("test-private-token", "headers", "body", "URL"):
            self.assertNotIn(secret, summary)

    def test_auth_success_and_access_denied_are_distinct(self):
        api = MagicMock()
        hub = SimpleNamespace(
            HfApi=MagicMock(return_value=api),
            get_hf_file_metadata=MagicMock(side_effect=HttpFailure(403)),
            hf_hub_url=MagicMock(return_value="not-printed-private-url"),
            snapshot_download=MagicMock(side_effect=FileNotFoundError("private-path")),
        )
        with patch.dict(os.environ, {"HF_TOKEN": "test-private-token"}), \
                patch.dict("sys.modules", {"huggingface_hub": hub}), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(diagnose(), 1)
        text = output.getvalue()
        self.assertIn("1 kimlik doğrulama: OK", text)
        self.assertIn("2 Community-1 config erişimi: FAIL", text)
        self.assertIn("HTTP=403", text)
        self.assertIn("3 model indirme: SKIP", text)
        self.assertNotIn("test-private-token", text)
        hub.snapshot_download.assert_called_once_with(
            "pyannote/speaker-diarization-community-1", local_files_only=True, token=False,
        )

    def test_download_and_local_load_have_separate_results(self):
        def download(*args, **kwargs):
            print("test-private-token")
            return "not-printed-snapshot-path"
        hub = SimpleNamespace(
            HfApi=MagicMock(),
            get_hf_file_metadata=MagicMock(return_value=SimpleNamespace(commit_hash="revision")),
            hf_hub_url=MagicMock(return_value="not-printed-url"),
            snapshot_download=MagicMock(side_effect=download),
        )
        with patch.dict(os.environ, {"HF_TOKEN": "test-private-token"}), \
                patch.dict("sys.modules", {"huggingface_hub": hub}), \
                patch("turkce_altyazi.diagnostics.load_local", side_effect=TypeError("test-private-token")), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(diagnose(), 1)
        text = output.getvalue()
        self.assertIn("3 model indirme: OK", text)
        self.assertIn("4 yerel CPU model yükleme (ağ yok): FAIL", text)
        self.assertIn("tür=TypeError; HTTP=yok", text)
        self.assertNotIn("test-private-token", text)
        self.assertNotIn("not-printed", text)

    def test_missing_agent_token_is_not_reported_as_invalid_user_token(self):
        hub = SimpleNamespace(
            HfApi=MagicMock(), get_hf_file_metadata=MagicMock(), hf_hub_url=MagicMock(),
            snapshot_download=MagicMock(side_effect=FileNotFoundError()),
        )
        with patch.dict(os.environ, {"HF_TOKEN": ""}), \
                patch.dict("sys.modules", {"huggingface_hub": hub}), \
                patch("sys.stdout", new_callable=io.StringIO) as output:
            self.assertEqual(diagnose(), 1)
        hub.HfApi.assert_not_called()
        hub.get_hf_file_metadata.assert_not_called()
        self.assertIn("yapılandırmada token yok", output.getvalue())


if __name__ == "__main__":
    unittest.main()
