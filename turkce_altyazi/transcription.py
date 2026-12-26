"""WAV ve konuşmacı etiketli çıktı için ortak Türkçe ASR hattı."""


def load_model(name="small"):
    from faster_whisper import WhisperModel

    return WhisperModel(name, device="cpu", compute_type="int8")


def transcribe(model, audio, *, word_timestamps=False):
    segments, _ = model.transcribe(
        audio, language="tr", task="transcribe", beam_size=5,
        word_timestamps=word_timestamps,
    )
    return segments
