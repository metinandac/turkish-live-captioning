"""Pace a local WAV through the production live path; never open a microphone.

Run from the project root: python scripts/benchmark_live.py --help
Reports contain timings and local transcript text, never credentials or audio.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from turkce_altyazi.diart_client import DiartClient
from turkce_altyazi.diarization import safe_error_details
from turkce_altyazi.live import RATE, WindowProcessor
from turkce_altyazi.live_speakers import LiveSpeakerError, live_speakers
from turkce_altyazi.speaker_terminal import SpeakerTerminal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wav', type=Path, default=Path('iki_kisi.wav'))
    parser.add_argument('--model', default='small')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--diart-threads', type=int, default=2)
    parser.add_argument('--legacy-schedule', action='store_true', help='Control: old 6s/2s schedule')
    args = parser.parse_args()
    if args.repeats < 1 or not args.wav.is_file():
        parser.error('A local WAV and positive repeat count are required.')
    from faster_whisper.audio import decode_audio
    audio = np.tile(decode_audio(str(args.wav), sampling_rate=RATE), args.repeats)
    state = dict(captured=0, processed=0, windows=[], backlog=[], final=[], opened=0, closed=False)
    origin = [None]
    done = threading.Event()
    original_process = WindowProcessor.process
    original_init = WindowProcessor.__init__
    original_feed = WindowProcessor.feed

    def feed(processor, block):
        state['processed'] = processor.total + len(block)
        original_feed(processor, block)

    def init(processor, *values, **options):
        if args.legacy_schedule:
            options.update(step_seconds=2, overlap_seconds=None)
        original_init(processor, *values, **options)

    class Stream:
        def __enter__(self):
            state['opened'] += 1
            origin[0] = time.monotonic()
            return self

        def __exit__(self, *unused):
            state['closed'] = True

        def read(self, count):
            start = state['captured']
            end = min(len(audio), start + count)
            time.sleep(max(0, origin[0] + end/RATE - time.monotonic()))
            state['captured'] = end
            return audio[start:end, None].copy(), False

    class Screen(SpeakerTerminal):
        def __init__(self):
            super().__init__()
            state['screen'] = self

        def notify(self, kind, row):
            if kind == 'final':
                state['final'].append(dict(id=row.id, text=row.text, **row.metrics()))

    def process(processor, end, final=False):
        state['processed'] = processor.total
        started = time.monotonic()
        advance = (end-processor.last_end)/RATE
        start = max(0, end-6*RATE) if processor.overlap is None else max(0,processor.last_end-2*RATE)
        original_process(processor, end, final)
        state['windows'].append(dict(end_s=end/RATE, audio_s=(end-start)/RATE,
                                     advance_s=advance, inference_s=time.monotonic()-started,
                                     lag_s=time.monotonic()-processor.origin-end/RATE, final=final))

    def monitor():
        while not done.wait(.2):
            if origin[0] is not None:
                state['backlog'].append(dict(at_s=time.monotonic()-origin[0],
                                             queued_s=max(0,(state['captured']-state['processed'])/RATE)))

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    error = None
    client = DiartClient(cpu_threads=args.diart_threads)
    backend = SimpleNamespace(check_input_settings=lambda **kw: None, InputStream=lambda **kw: Stream())
    try:
        with patch.dict(sys.modules, {'sounddevice': backend}), \
                patch('turkce_altyazi.live_speakers.SpeakerTerminal', Screen), \
                patch.object(WindowProcessor, 'process', process), \
                patch.object(WindowProcessor, '__init__', init), \
                patch.object(WindowProcessor, 'feed', feed), \
                contextlib.redirect_stdout(io.StringIO()):
            live_speakers(args.model, None, len(audio)/RATE, client_factory=lambda: client,
                          cpu_threads=args.cpu_threads, diart_threads=args.diart_threads)
    except Exception as exc:
        error = str(exc) if isinstance(exc, LiveSpeakerError) else safe_error_details(exc)
    finally:
        done.set()
        watcher.join()
    windows = state['windows']
    summary = dict(model=args.model, cpu_threads=args.cpu_threads, diart_threads=args.diart_threads,
                   schedule='legacy' if args.legacy_schedule else '4s_step_2s_overlap',
                   duration_s=len(audio)/RATE, captured_s=state['captured']/RATE,
                   error=error, opened=state['opened'], closed=state['closed'],
                   child_closed=client.process is None or client.process.poll() is not None,
                   windows=len(windows), final_rows=len(state['final']),
                   inference_mean_s=sum(w['inference_s'] for w in windows)/max(1,len(windows)),
                   inference_max_s=max((w['inference_s'] for w in windows),default=0),
                   peak_queue_s=max((b['queued_s'] for b in state['backlog']),default=0),
                   final_window_lag_s=windows[-1]['lag_s'] if windows else None)
    summary['queue_30s'] = []
    for start in range(0, int(state['captured']/RATE), 30):
        values = [b['queued_s'] for b in state['backlog'] if start <= b['at_s'] < min(start+30,state['captured']/RATE)]
        if values:
            summary['queue_30s'].append(dict(from_s=start,mean_s=sum(values)/len(values),max_s=max(values)))
    report = dict(summary=summary, windows=windows, backlog=state['backlog'], captions=state['final'])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=True), flush=True)
    return 1 if error else 0


if __name__ == '__main__':
    raise SystemExit(main())
