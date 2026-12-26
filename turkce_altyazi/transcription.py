"""WAV ve konuşmacı etiketli çıktı için ortak Türkçe ASR hattı."""


def load_model(name="small", *, cpu_threads=None):
    from faster_whisper import WhisperModel

    options = {} if cpu_threads is None else dict(cpu_threads=cpu_threads, num_workers=1)
    return WhisperModel(name, device="cpu", compute_type="int8", **options)


def transcribe(model, audio, *, word_timestamps=False):
    segments, _ = model.transcribe(
        audio, language="tr", task="transcribe", beam_size=5,
        word_timestamps=word_timestamps,
    )
    return segments
