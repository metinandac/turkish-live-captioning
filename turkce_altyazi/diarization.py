"""Kayıt üzerinde CPU konuşmacı ayrıştırma ve temkinli zaman eşleştirmesi."""

from collections import defaultdict
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import logging
import math
import os

from .config import ConfigurationError, get_hf_token

MODEL_ID = "pyannote/speaker-diarization-community-1"
UNKNOWN = "Konuşmacı belirsiz"


class DiarizationError(RuntimeError):
    """Gizli bilgi içermeyen, kullanıcıya gösterilebilen hata."""


def safe_error_details(error):
    """İstisna mesajı, URL, header veya response gövdesini asla kullanma."""
    names, statuses, seen = [], [], set()
    current = error
    while current is not None and id(current) not in seen and len(names) < 6:
        seen.add(id(current))
        name = type(current).__name__
        if name not in names:
            names.append(name)
        response = getattr(current, "response", None)
        status = getattr(response, "status_code", None)
        if type(status) is int and 100 <= status <= 599 and status not in statuses:
            statuses.append(status)
        current = current.__cause__ or current.__context__
    details = "tür=" + " <- ".join(names)
    details += "; HTTP=" + (",".join(map(str, statuses)) if statuses else "yok")
    # Kaynak satırı gösterilir; stack değişkenleri ve kaynak kodu gösterilmez.
    tb = error.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    if tb is not None:
        module = tb.tb_frame.f_globals.get("__name__", "unknown")
        details += f"; konum={module}:{tb.tb_lineno}"
    return details


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class Caption:
    start: float
    end: float
    speaker: str
    text: str


def speaker_labels(turns):
    labels = {}
    for turn in sorted(turns, key=lambda t: (t.start, t.end, t.speaker)):
        labels.setdefault(turn.speaker, f"Kişi {len(labels) + 1}")
    return labels


def match_speaker(start, end, turns, labels, *, whole_segment=False):
    """Örtüşme oranı geometrik bir kuraldır, model güven puanı değildir."""
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        return UNKNOWN
    relevant = [t for t in turns if t.start < end and t.end > start]
    boundaries = sorted({start, end} | {
        max(start, min(end, edge)) for t in relevant for edge in (t.start, t.end)
    })
    exclusive = defaultdict(float)
    competing = 0.0
    speakers = {t.speaker for t in relevant}
    if whole_segment and len(speakers) != 1:
        return UNKNOWN
    for left, right in zip(boundaries, boundaries[1:]):
        active = {t.speaker for t in relevant if t.start < right and t.end > left}
        if len(active) == 1:
            exclusive[next(iter(active))] += right - left
        elif len(active) > 1:
            competing += right - left
    duration = end - start
    candidates = sorted(exclusive, key=exclusive.get, reverse=True)
    if not candidates:
        return UNKNOWN
    winner = candidates[0]
    other = sum(value for key, value in exclusive.items() if key != winner)
    if (exclusive[winner] / duration < 0.8 - 1e-9 or
            other / duration > 0.1 + 1e-9 or competing / duration > 0.1 + 1e-9):
        return UNKNOWN
    return labels[winner]


def align_segments(segments, turns, duration):
    """Kelime sınırlarında konuşmacı değişimini ayır; eksik zamanları zorlamaz."""
    labels = speaker_labels(turns)
    for segment in segments:
        words = getattr(segment, "words", None)
        if words and all(getattr(w, "word", "").strip() == "" or
                         (w.start is not None and w.end is not None) for w in words):
            units = [(w.start, w.end, w.word, False) for w in words if w.word.strip()]
        else:
            units = [(segment.start, segment.end, segment.text, True)]
        pending = None
        for start, end, text, whole in units:
            if not text.strip():
                continue
            if not math.isfinite(start) or not math.isfinite(end):
                raise DiarizationError("Transkripsiyon geçersiz zaman damgası üretti.")
            if end < start:
                raise DiarizationError("Transkripsiyon ters zaman aralığı üretti.")
            start, end = max(0.0, min(duration, start)), max(0.0, min(duration, end))
            speaker = match_speaker(start, end, turns, labels, whole_segment=whole)
            # Sıfır süreli kelimeyi silmek yerine belirsiz olarak koru.
            caption = Caption(start, end, speaker, text.strip())
            if pending and pending.speaker == speaker and 0 <= start - pending.end <= 0.5:
                pending = Caption(pending.start, end, speaker, pending.text + " " + text.strip())
            else:
                if pending:
                    yield pending
                pending = caption
        if pending:
            yield pending


@contextmanager
def quiet_model_output():
    """Üçüncü taraf yükleme hatalarındaki token/istek ayrıntılarını yazdırma."""
    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            yield
    finally:
        logging.disable(previous)


def load_pipeline():
    try:
        token = get_hf_token()
    except ConfigurationError as exc:
        raise DiarizationError(str(exc)) from None
    if not token:
        raise DiarizationError(
            "HF_TOKEN tanımlı değil. Community-1 model koşullarını Hugging Face'de "
            "kabul edin ve okuma yetkili token'ı ortama veya proje kökündeki .env dosyasına ekleyin. README'ye bakın."
        )
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    try:
        with quiet_model_output():
            import torch
            from pyannote.audio import Pipeline
    except Exception as exc:
        raise DiarizationError(
            'Konuşmacı ayrıştırma bağımlılıkları yüklenemedi. '
            'Kurulum: python -m pip install -e ".[diarization]". '
            'Python/PyTorch uyumluluğu için README’ye bakın. ' + safe_error_details(exc)
        ) from None
    try:
        with quiet_model_output():
            pipeline = Pipeline.from_pretrained(MODEL_ID, token=token)
            if pipeline is None:
                raise RuntimeError("pipeline unavailable")
            pipeline.to(torch.device("cpu"))
        return pipeline
    except Exception as exc:
        raise DiarizationError(
            "Community-1 yüklenemedi. HF_TOKEN okuma iznini, model koşullarının "
            "aynı hesapta kabul edildiğini, interneti ve model önbelleğini kontrol edin. "
            + safe_error_details(exc) + ". Adımları ayırmak için: "
            "python -m turkce_altyazi.diagnostics"
        ) from None


def transcribe_diarized(path, model_name="small"):
    pipeline = load_pipeline()
    try:
        import torch
        from faster_whisper.audio import decode_audio
        from .transcription import load_model, transcribe

        audio = decode_audio(str(path), sampling_rate=16000)
        if not len(audio):
            raise ValueError("empty audio")
        duration = len(audio) / 16000
    except Exception:
        raise DiarizationError("WAV okunamadı veya boş. Dosyayı ve ses biçimini kontrol edin.") from None
    try:
        with quiet_model_output():
            # Aynı mono 16 kHz dizi iki hatta da verilir; TorchCodec dosya I/O kullanılmaz.
            output = pipeline({"waveform": torch.from_numpy(audio).unsqueeze(0),
                               "sample_rate": 16000}, num_speakers=2)
        turns = []
        for interval, _, speaker in output.speaker_diarization.itertracks(yield_label=True):
            start, end = float(interval.start), float(interval.end)
            if not math.isfinite(start) or not math.isfinite(end):
                raise ValueError("invalid diarization time")
            start, end = max(0.0, start), min(duration, end)
            if end > start:
                turns.append(Turn(start, end, str(speaker)))
    except Exception:
        raise DiarizationError("CPU konuşmacı ayrıştırma işlemi tamamlanamadı. Model ve ortam kurulumunu kontrol edin.") from None
    try:
        with quiet_model_output():
            model = load_model(model_name)
            segments = list(transcribe(model, audio, word_timestamps=True))
    except Exception:
        raise DiarizationError("Türkçe transkripsiyon tamamlanamadı. Whisper model erişimini ve CPU belleğini kontrol edin.") from None
    yield from align_segments(segments, turns, duration)
