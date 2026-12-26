"""Diart alt süreci: mikrofon açmaz, yalnızca stdin PCM işler."""

import sys
import time

from .diart_protocol import RATE, ProtocolError, decode_audio, read_message, write_message
from .diarization import quiet_model_output


class StreamingDiart:
    def __init__(self, pipeline):
        import numpy as np
        self.pipeline = pipeline
        self.size = round(pipeline.config.duration * RATE)
        self.hop = round(pipeline.config.step * RATE)
        self.delay = pipeline.config.latency - pipeline.config.step
        self.buffer = np.zeros((self.size-self.hop, 1), dtype=np.float32)
        self.window_end = self.hop

    def feed(self, audio, real_end):
        import numpy as np
        from pyannote.core import SlidingWindow, SlidingWindowFeature
        self.buffer = np.concatenate((self.buffer, audio))
        results = []
        while len(self.buffer) >= self.size:
            end = self.window_end / RATE
            window = SlidingWindowFeature(self.buffer[:self.size].copy(),
                                          SlidingWindow(start=end-self.size/RATE, step=1/RATE, duration=1/RATE))
            started = time.monotonic()
            with quiet_model_output():
                annotation, _ = self.pipeline([window])[0]
            turns = []
            for interval, _, cluster in annotation.itertracks(yield_label=True):
                left, right = max(0.0, interval.start), min(real_end, interval.end)
                if right > left:
                    # Diart Binarize üretimi: speaker0 ... speaker19.
                    if not cluster.startswith("speaker") or not cluster[7:].isdigit():
                        raise ProtocolError("Diart küme biçimi beklenenden farklı")
                    turns.append([left, right, int(cluster[7:])])
            results.append(dict(kind="turns", covered_until=min(real_end, max(0.0, end-self.delay)),
                                turns=turns, inference_s=time.monotonic()-started))
            self.buffer = self.buffer[self.hop:]
            self.window_end += self.hop
        return results


def serve(pipeline, source, output):
    import numpy as np
    engine = StreamingDiart(pipeline)
    write_message(output, dict(kind="ready", version=1, sample_rate=RATE))
    seq, samples = 0, 0
    while True:
        message = read_message(source)
        if message is None:
            raise ProtocolError("Oturum finish olmadan kapandı")
        if message.get("kind") == "finish":
            if message.get("end_sample") != samples:
                raise ProtocolError("Bitiş örnek sayısı uyuşmuyor")
            for result in engine.feed(np.zeros((engine.size, 1), dtype=np.float32), samples/RATE):
                write_message(output, result)
            write_message(output, dict(kind="done", end_sample=samples))
            return
        pcm = decode_audio(message, seq, samples)
        audio = np.frombuffer(pcm, dtype="<f4").copy().reshape(-1, 1)
        if not np.isfinite(audio).all():
            raise ProtocolError("Sonlu olmayan ses örneği")
        samples += len(audio)
        seq += 1
        for result in engine.feed(audio, samples/RATE):
            write_message(output, result)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-threads", type=int, choices=range(1, 65), default=2)
    args = parser.parse_args()
    output = sys.stdout.buffer
    stage = "model_load"
    try:
        with quiet_model_output():
            import torch
            torch.set_num_threads(args.cpu_threads)
            torch.set_num_interop_threads(1)
        from .diart_backend import load_pipeline
        pipeline = load_pipeline()
        stage = "inference"
        serve(pipeline, sys.stdin.buffer, output)
        return 0
    except Exception as exc:
        # Ham istisna, token, URL veya traceback protokole yazılmaz.
        try:
            write_message(output, dict(kind="error", code="protocol" if isinstance(exc, ProtocolError) else stage))
        except (OSError, ValueError):
            pass
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
