import io
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from turkce_altyazi.live_speakers import LiveSpeakerError, live_speakers
from turkce_altyazi.diart_client import DiartClientError
from turkce_altyazi.speaker_terminal import SpeakerTerminal
from turkce_altyazi.speaker_subtitles import CaptionLedger
from turkce_altyazi.live import Word


class LiveSpeakerTests(unittest.TestCase):
    def setup_session(self):
        state=dict(reads=0,closed=False,blocks=[],finished=False,child_closed=False,advanced=False)
        class Stream:
            def __enter__(self): return self
            def __exit__(self,*args): state['closed']=True
            def read(self,count):
                time.sleep(.002); state['reads']+=1
                return np.full((count,1),.1,dtype=np.float32),False
        class Client:
            samples=0
            watermark=0
            outbox=queue.Queue(300)
            def start(self): pass
            def begin(self,origin): pass
            def ensure_healthy(self): pass
            def submit(self,block,start):
                state['blocks'].append((start,block.copy())); self.samples+=len(block); self.watermark=self.samples/16000
            def poll(self): return []
            def finish(self): state['finished']=True
            def close(self): state['child_closed']=True
        class Model:
            def transcribe(self,audio,**kwargs):
                before=state['reads']; time.sleep(.04)
                state['advanced'] |= state['reads']>before
                return iter([]),None
        backend=SimpleNamespace(check_input_settings=lambda **kw:None,InputStream=MagicMock(side_effect=lambda **kw:Stream()))
        return state,Client(),Model(),backend

    def test_single_microphone_continues_while_asr_runs_and_feeds_same_samples(self):
        state,client,model,backend=self.setup_session()
        with patch.dict('sys.modules',{'sounddevice':backend}), \
                patch('turkce_altyazi.live_speakers.load_model',return_value=model), \
                patch('sys.stdout',new_callable=io.StringIO):
            live_speakers('small',None,3,client_factory=lambda:client)
        backend.InputStream.assert_called_once()
        self.assertTrue(state['advanced'])
        self.assertEqual([start for start,_ in state['blocks']],list(range(0,48000,1600)))
        np.testing.assert_array_equal(np.concatenate([b for _,b in state['blocks']]),np.full(48000,.1,dtype=np.float32))
        self.assertTrue(state['closed'] and state['child_closed'] and state['finished'])

    def test_ctrl_c_preserves_pending_as_pending_and_closes_both_resources(self):
        state,client,model,backend=self.setup_session()
        calls=[0]
        def transcribe(*args,**kwargs):
            calls[0]+=1
            if calls[0]==2: raise KeyboardInterrupt
            return iter([SimpleNamespace(words=[SimpleNamespace(start=.1,end=.5,word='Merhaba')])]),None
        model.transcribe=transcribe
        with patch.dict('sys.modules',{'sounddevice':backend}), \
                patch('turkce_altyazi.live_speakers.load_model',return_value=model), \
                patch('sys.stdout',new_callable=io.StringIO) as output:
            live_speakers('small',None,5,client_factory=lambda:client)
        self.assertIn('1 geçici kelime',output.getvalue())
        self.assertNotIn('"event": "final"',output.getvalue())
        self.assertTrue(state['closed'] and state['child_closed'])
        self.assertFalse(state['finished'])
        self.assertFalse(any(t.name=='microphone-capture' for t in threading.enumerate()))

    def test_foreign_model_error_message_is_not_logged(self):
        state,client,model,backend=self.setup_session()
        with patch.dict('sys.modules',{'sounddevice':backend}), \
                patch('turkce_altyazi.live_speakers.load_model',side_effect=RuntimeError('private-test-token')), \
                patch('sys.stdout',new_callable=io.StringIO) as output:
            with self.assertRaises(LiveSpeakerError) as caught:
                live_speakers('small',None,1,client_factory=lambda:client)
        self.assertNotIn('private-test-token',str(caught.exception)+output.getvalue())
        self.assertTrue(state['child_closed'])

    def test_child_failure_during_capture_releases_microphone_and_process(self):
        state,client,model,backend=self.setup_session()
        def fail(*args): raise DiartClientError('Diart bağlantısı koptu')
        client.submit=fail
        with patch.dict('sys.modules',{'sounddevice':backend}), \
                patch('turkce_altyazi.live_speakers.load_model',return_value=model), \
                patch('sys.stdout',new_callable=io.StringIO):
            with self.assertRaisesRegex(LiveSpeakerError,'Diart'):
                live_speakers('small',None,3,client_factory=lambda:client)
        self.assertTrue(state['closed'] and state['child_closed'])
        self.assertFalse(state['finished'])

    def test_redirected_output_label_update_does_not_repeat_text(self):
        with patch('sys.stdout',new_callable=io.StringIO) as output:
            terminal=SpeakerTerminal()
            ledger=CaptionLedger(terminal.notify); terminal.ledger=ledger
            ledger('final',[Word(0,1,'Merhaba',1.5)],2)
            ledger.update(dict(turns=[[0,1,0]],covered_until=1,ready_at=3))
        self.assertEqual(output.getvalue().count('Merhaba'),1)
        self.assertIn('"event": "label_update"',output.getvalue())
