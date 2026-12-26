"""Ortam önceliği, proje kökü ve ortak token yapılandırması."""

import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from turkce_altyazi.config import ConfigurationError, get_hf_token
from turkce_altyazi.diagnostics import diagnose
from turkce_altyazi.diarization import load_pipeline


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.root_patch = patch("turkce_altyazi.config.PROJECT_ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)
        self.environment = patch.dict(os.environ, {}, clear=True)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def write_env(self, content):
        (self.root / ".env").write_text(content, encoding="utf-8")

    def test_missing_or_empty_file_returns_no_token(self):
        self.assertEqual(get_hf_token(), "")
        self.write_env("HF_TOKEN=\n")
        self.assertEqual(get_hf_token(), "")

    def test_environment_including_empty_value_wins_without_reading_file(self):
        self.write_env('HF_TOKEN="unterminated-test-only\n')
        for value in ("environment-test-only", ""):
            with self.subTest(value=bool(value)):
                os.environ["HF_TOKEN"] = value
                self.assertEqual(get_hf_token(), value)

    def test_reads_only_project_root_without_mutating_environment(self):
        self.write_env("OTHER_SECRET=not-loaded\nHF_TOKEN=file-test-only\n")
        with patch("pathlib.Path.cwd", side_effect=AssertionError("CWD must not be used")):
            self.assertEqual(get_hf_token(), "file-test-only")
        self.assertNotIn("HF_TOKEN", os.environ)
        self.assertNotIn("OTHER_SECRET", os.environ)

    def test_bom_quotes_export_and_comment(self):
        for content in (
            "\ufeffHF_TOKEN=file-test-only # comment\n",
            "export HF_TOKEN='file-test-only' # comment\n",
            'HF_TOKEN = "file-test-only"\n',
        ):
            with self.subTest(content_type=content[:1]):
                self.write_env(content)
                self.assertEqual(get_hf_token(), "file-test-only")

    def test_invalid_quotes_do_not_expose_value(self):
        self.write_env('HF_TOKEN="private-test-only\n')
        with self.assertRaises(ConfigurationError) as caught:
            get_hf_token()
        self.assertNotIn("private-test-only", str(caught.exception))

    def test_diarization_and_diagnostics_share_file_token_without_output(self):
        self.write_env("HF_TOKEN=file-test-only\n")
        pipeline = MagicMock()
        factory = MagicMock(return_value=pipeline)
        api = MagicMock()
        hub = SimpleNamespace(
            HfApi=MagicMock(return_value=api),
            get_hf_file_metadata=MagicMock(side_effect=RuntimeError("file-test-only")),
            hf_hub_url=MagicMock(return_value="not-printed-url"),
            snapshot_download=MagicMock(side_effect=FileNotFoundError()),
        )
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict("sys.modules", {
            "torch": SimpleNamespace(device=lambda value: value),
            "pyannote.audio": SimpleNamespace(Pipeline=SimpleNamespace(from_pretrained=factory)),
            "huggingface_hub": hub,
        }), patch("sys.stdout", stdout), patch("sys.stderr", stderr):
            self.assertIs(load_pipeline(), pipeline)
            self.assertEqual(diagnose(), 1)
        self.assertEqual(factory.call_args.kwargs["token"], "file-test-only")
        hub.HfApi.assert_called_once_with(token="file-test-only")
        self.assertEqual(hub.get_hf_file_metadata.call_args.kwargs["token"], "file-test-only")
        self.assertNotIn("file-test-only", stdout.getvalue() + stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
