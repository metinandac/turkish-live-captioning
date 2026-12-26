import io
import queue
import sys
import time
import unittest

import numpy as np

from turkce_altyazi.diart_client import DiartClient, DiartClientError
from turkce_altyazi.diart_protocol import (
    MAX_LINE, ProtocolError, audio_message, decode_audio, read_message, validate_result, write_message,
)

FAKE_WORKER = r'''
import sys, time
from turkce_altyazi.diart_protocol import read_message, write_message, decode_audio
out=sys.stdout.buffer
write_message(out,dict(kind='ready',version=1,sample_rate=16000))
if sys.argv[1]=='error':
    sys.stderr.write('private-test-token')
    write_message(out,dict(kind='error',code='inference',message='private-test-token'))
    raise SystemExit(1)
if sys.argv[1]=='invalid':
    out.write(b'private-test-token\n'); out.flush(); raise SystemExit(1)
seq=start=0
while True:
    msg=read_message(sys.stdin.buffer)
    if msg['kind']=='finish':
        write_message(out,dict(kind='done',end_sample=start)); break
    raw=decode_audio(msg,seq,start)
    left=start/16000; start+=len(raw)//4; seq+=1
    write_message(out,dict(kind='turns',covered_until=start/16000,turns=[[left,start/16000,0]]))
'''


class ProtocolTests(unittest.TestCase):
    def test_pcm_round_trip_and_sequence_validation(self):
        data = np.arange(1600, dtype='<f4').tobytes()
        message = audio_message(0, 0, data)
        stream = io.BytesIO()
        write_message(stream, message)
        stream.seek(0)
        self.assertEqual(decode_audio(read_message(stream), 0, 0), data)
        with self.assertRaises(ProtocolError):
            decode_audio(message, 1, 0)
        with self.assertRaises(ProtocolError):
            decode_audio(message, 0, 1600)

    def test_malformed_oversized_and_nonfinite_outputs_are_rejected(self):
        for payload in (b'not-json\n', b'x'*(MAX_LINE+1), b'[]\n'):
            with self.assertRaises(ProtocolError):
                read_message(io.BytesIO(payload))
        for event in (dict(covered_until=float('nan'),turns=[]),
                      dict(covered_until=1,turns=[[0,1,'private-test-token']]),
                      dict(covered_until=.5,turns=[])):
            with self.assertRaises(ProtocolError):
                validate_result(event, 2, .8)


class ClientTests(unittest.TestCase):
    def client(self, mode='normal', **kwargs):
        client = DiartClient(command=[sys.executable,'-u','-c',FAKE_WORKER,mode], startup_timeout=5, **kwargs)
        self.addCleanup(client.close)
        return client

    def test_real_pipes_finish_and_repeated_restart_cleanup(self):
        for _ in range(2):
            client = self.client()
            client.start(); client.begin(time.monotonic())
            client.submit(np.zeros(1600,dtype=np.float32),0)
            client.finish(timeout=5)
            events = client.poll()
            self.assertEqual(events[0]['turns'], [[0,.1,0]])
            self.assertGreaterEqual(events[0]['ready_at'], 0)
            client.close()
            self.assertIsNotNone(client.process.poll())
            self.assertFalse(any(t.is_alive() for t in client.threads))

    def test_child_crash_and_invalid_stdout_never_echo_secret(self):
        for mode in ('error','invalid'):
            client = self.client(mode)
            with self.assertRaises(DiartClientError) as caught:
                client.start(); client.begin(time.monotonic())
                deadline=time.monotonic()+5
                while time.monotonic()<deadline:
                    client.ensure_healthy(); time.sleep(.01)
                self.fail('Child failure not detected')
            self.assertNotIn('private-test-token',str(caught.exception))
            client.close()

    def test_queue_capacity_and_sample_gaps_are_visible(self):
        client=DiartClient(capacity=1)
        client.ready.set()
        client.submit(np.zeros(1600,dtype=np.float32),0)
        with self.assertRaises(DiartClientError):
            client.submit(np.zeros(1600,dtype=np.float32),1600)
        other=DiartClient()
        other.ready.set()
        with self.assertRaises(DiartClientError):
            other.submit(np.zeros(1600,dtype=np.float32),1)
