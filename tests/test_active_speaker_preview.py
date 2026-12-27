from pathlib import Path
from types import SimpleNamespace
import io
import unittest
from unittest.mock import MagicMock,patch

import numpy as np

from turkce_altyazi.active_speaker_preview import FileAudioPlayer,preview
from turkce_altyazi.talknet_backend import ActiveSpeakerError


class CallbackStop(Exception):pass


class PreviewTests(unittest.TestCase):
    def test_file_audio_uses_dac_time_and_does_not_open_microphone(self):
        backend=MagicMock();backend.CallbackStop=CallbackStop
        backend.OutputStream.return_value.time=10.4
        player=FileAudioPlayer(np.full(1600,16384,dtype=np.int16),backend)
        player.start()
        output=np.zeros((800,1),dtype=np.float32)
        flags=SimpleNamespace(output_underflow=False,output_overflow=False,priming_output=True)
        player.callback(output,800,SimpleNamespace(outputBufferDacTime=10),flags)
        np.testing.assert_allclose(output,.5)
        self.assertAlmostEqual(player.elapsed(),.4)
        with self.assertRaises(CallbackStop):player.callback(output,800,SimpleNamespace(outputBufferDacTime=10.05),flags)
        player.close()
        self.assertFalse(player.samples.any())
        backend.InputStream.assert_not_called()
        backend.OutputStream.return_value.abort.assert_called_once()
        backend.OutputStream.return_value.close.assert_called_once()

    def test_output_underflow_is_visible(self):
        backend=MagicMock();backend.CallbackStop=CallbackStop
        player=FileAudioPlayer(np.zeros(3200,dtype=np.int16),backend);player.start()
        player.callback(np.zeros((100,1),dtype=np.float32),100,SimpleNamespace(outputBufferDacTime=0),
                        SimpleNamespace(output_underflow=True,output_overflow=False))
        with self.assertRaises(ActiveSpeakerError):player.elapsed()
        player.close()

    def result(self):
        return SimpleNamespace(path=Path('unused.mp4'),info=None,start=0,end=.08,
                               audio=np.zeros(1280,dtype=np.int16),frames=[{},{}])

    def run_preview(self,mode):
        cv=MagicMock();cv.error=RuntimeError
        cv.waitKey.side_effect=([ord('q')] if mode=='q' else [-1,-1,-1,-1])
        cv.getWindowProperty.return_value=0 if mode=='closed' else 1
        player=MagicMock();player.elapsed.return_value=100 if mode=='lag' else 0
        frame=np.zeros((120,200,3),dtype=np.uint8)
        rows=[(0,frame),(.04,frame)]
        if mode=='interrupt':cv.waitKey.side_effect=KeyboardInterrupt
        with patch('turkce_altyazi.active_speaker_preview.CameraOverlay'), \
                patch('turkce_altyazi.active_speaker_preview.video_frames',return_value=iter(rows)), \
                patch('turkce_altyazi.active_speaker_preview.draw',return_value=frame), \
                patch('sys.stdout',new_callable=io.StringIO) as output:
            if mode=='interrupt':
                with self.assertRaises(KeyboardInterrupt):preview(self.result(),play_audio=True,cv_backend=cv,player_factory=lambda *a:player)
            else:
                preview(self.result(),play_audio=True,cv_backend=cv,player_factory=lambda *a:player)
        player.close.assert_called_once();cv.destroyAllWindows.assert_called_once()
        return output.getvalue(),cv

    def test_q_window_close_and_ctrl_c_clean_up_file_audio_and_window(self):
        for mode in ('q','closed','interrupt'):
            with self.subTest(mode=mode):self.run_preview(mode)

    def test_preview_lag_is_reported_without_changing_asd_results(self):
        output,cv=self.run_preview('lag')
        self.assertIn('2 görüntü karesi gösterilmedi',output)
        cv.imshow.assert_not_called()
