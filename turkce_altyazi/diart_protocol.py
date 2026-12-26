"""IPC v1: sınırlı JSON satırları, little-endian float32 PCM/base64."""

import base64
import json
import math

RATE = 16000
MAX_LINE = 131072
MAX_FRAMES = 1600


class ProtocolError(ValueError):
    pass


def read_message(stream):
    line = stream.readline(MAX_LINE + 1)
    if not line:
        return None
    if len(line) > MAX_LINE or not line.endswith(b"\n"):
        raise ProtocolError("IPC satır sınırı veya eksik satır")
    try:
        message = json.loads(line)
    except (ValueError, UnicodeError):
        raise ProtocolError("Geçersiz IPC JSON") from None
    if not isinstance(message, dict):
        raise ProtocolError("IPC nesnesi bekleniyor")
    return message


def write_message(stream, message):
    data = (json.dumps(message, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
    if len(data) > MAX_LINE:
        raise ProtocolError("IPC çıktı sınırı aşıldı")
    remaining = memoryview(data)
    while remaining:
        written = stream.write(remaining)
        if not written:
            raise BrokenPipeError("IPC kapandı")
        remaining = remaining[written:]
    stream.flush()


def audio_message(seq, start, pcm):
    return dict(kind="audio", seq=seq, start_sample=start, frames=len(pcm)//4,
                pcm=base64.b64encode(pcm).decode("ascii"))


def decode_audio(message, seq, start):
    frames = message.get("frames")
    if (message.get("kind") != "audio" or type(message.get("seq")) is not int or
            message["seq"] != seq or type(message.get("start_sample")) is not int or
            message["start_sample"] != start or type(frames) is not int or not 0 < frames <= MAX_FRAMES):
        raise ProtocolError("Ses sıra/zaman/uzunluk hatası; veri kaybı olabilir")
    try:
        pcm = base64.b64decode(message["pcm"], validate=True)
    except (KeyError, ValueError, TypeError):
        raise ProtocolError("Geçersiz PCM") from None
    if len(pcm) != frames * 4:
        raise ProtocolError("PCM örnek sayısı uyuşmuyor")
    return pcm


def validate_result(message, submitted_seconds, previous_watermark):
    watermark = message.get("covered_until")
    turns = message.get("turns")
    if (type(watermark) not in (int, float) or not math.isfinite(watermark) or
            not previous_watermark <= watermark <= submitted_seconds + 0.02 or
            not isinstance(turns, list) or len(turns) > 512):
        raise ProtocolError("Geçersiz Diart kapsamı")
    for turn in turns:
        if not isinstance(turn, list) or len(turn) != 3:
            raise ProtocolError("Geçersiz konuşmacı aralığı")
        start, end, cluster = turn
        if (type(start) not in (int, float) or type(end) not in (int, float) or
                not math.isfinite(start) or not math.isfinite(end) or
                not 0 <= start < end <= submitted_seconds + 0.02 or
                not isinstance(cluster, int) or isinstance(cluster, bool) or not 0 <= cluster < 20):
            raise ProtocolError("Geçersiz konuşmacı zamanı/kimliği")
    return watermark
