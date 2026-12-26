"""Tek mikrofon, ayrı Diart süreci, mevcut Whisper pencere işlemcisi."""

import queue
import threading
import time

from .diart_client import DiartClient, DiartClientError
from .diarization import DiarizationError, quiet_model_output, safe_error_details
from .live import RATE, LiveError, WindowProcessor
from .speaker_subtitles import CaptionLedger
from .speaker_terminal import SpeakerTerminal
from .transcription import load_model


class LiveSpeakerError(LiveError):
    """Safe application-owned live audio error."""


def live_speakers(model_name, device, seconds, *, client_factory=None,
                  cpu_threads=4, diart_threads=2):
    import sounddevice as sd

    client = DiartClient(cpu_threads=diart_threads) if client_factory is None else client_factory()
    stop = threading.Event()
    errors = queue.SimpleQueue()
    blocks = queue.Queue(maxsize=300)
    capture_thread = None
    terminal = SpeakerTerminal()
    ledger = CaptionLedger(terminal.notify)
    terminal.ledger = ledger
    try:
        if isinstance(device, int) and device < 0:
            raise LiveSpeakerError("Cihaz numarası negatif olamaz.")
        sd.check_input_settings(device=device, channels=1, dtype="float32", samplerate=RATE)
        print(f"Whisper {model_name} CPU/int8 ({cpu_threads} iş parçacığı) ve ayrı Diart CPU "
              f"({diart_threads} iş parçacığı) hazırlanıyor; mikrofon henüz açılmadı.", flush=True)
        with quiet_model_output():
            model = load_model(model_name, cpu_threads=cpu_threads)
        client.start()
        origin = time.monotonic()
        client.begin(origin)
        timing = {}
        processor = WindowProcessor(model, ledger, origin=origin, step_seconds=4,
                                    overlap_seconds=2, on_timing=timing.update)

        def capture():
            captured = 0
            target = None if seconds is None else max(1, round(seconds*RATE))
            try:
                with sd.InputStream(device=device, samplerate=RATE, channels=1, dtype="float32") as stream:
                    while not stop.is_set() and (target is None or captured < target):
                        client.ensure_healthy()
                        count = 1600 if target is None else min(1600, target-captured)
                        audio, overflow = stream.read(count)
                        if overflow:
                            raise LiveSpeakerError("Mikrofon tamponu taştı; ses kaybı nedeniyle oturum durduruldu.")
                        block = audio[:, 0].copy()
                        try:
                            blocks.put_nowait(block)
                        except queue.Full:
                            raise LiveSpeakerError("Whisper CPU çıkarımı yetişemedi: ses kuyruğu doldu (30 saniye); "
                                                   "oturum durduruldu. --model base ile karşılaştırın.") from None
                        client.submit(block, captured)
                        captured += len(block)
            except Exception as exc:
                errors.put(exc)
            finally:
                stop.set()

        capture_thread = threading.Thread(target=capture, name="microphone-capture")
        capture_thread.start()
        last_status = -10.0
        while not stop.is_set() or not blocks.empty():
            client.ensure_healthy()
            if not errors.empty():
                raise errors.get()
            for result in client.poll():
                ledger.update(result)
            now = time.monotonic() - origin
            backlog = client.samples/RATE - client.watermark
            asr_backlog = blocks.qsize() * 0.1
            if now-last_status >= 1:
                inference = (f"Whisper {timing['processing_s']:.2f}s / {timing['advance_s']:.2f}s yeni ses; "
                             f"pencere {timing['window_s']:.2f}s; " if timing else "Whisper ilk pencereyi bekliyor; ")
                state = "İşlem geride! " if max(backlog, asr_backlog) > 5 else ""
                terminal.set_status(state + inference + f"Whisper bekleyen ~{asr_backlog:.1f}s; "
                                    f"Diart {backlog:.1f}s, kuyruk {client.outbox.qsize()}/300. Ctrl+C: durdur.")
                last_status = now
            try:
                block = blocks.get(timeout=0.05)
            except queue.Empty:
                continue
            processor.feed(block)
        if not errors.empty():
            raise errors.get()
        # Süreli normal bitiş: önce mevcut ASR davranışı, sonra Diart'ın kalan sonuçları.
        processor.finish()
        terminal.set_status("Mikrofon kapandı; kalan Diart etiketleri bekleniyor (en fazla 20s).")
        client.finish()
        for result in client.poll():
            ledger.update(result)
        terminal.set_status("Süre doldu; mikrofon ve Diart oturumu tamamlandı.")
    except KeyboardInterrupt:
        count = len(ledger.pending.words) if ledger.pending else 0
        terminal.set_status(f"Ctrl+C: {count} geçici kelime kesinleştirilmeden bırakıldı; kapanıyor.")
    except Exception as exc:
        # Kendi RuntimeError mesajlarımız güvenlidir; üçüncü taraf mesajları yazılmaz.
        if isinstance(exc, (LiveSpeakerError, DiartClientError, DiarizationError)):
            raise LiveSpeakerError(str(exc)) from None
        raise LiveSpeakerError("Canlı konuşmacı hattı durdu. " + safe_error_details(exc)) from None
    finally:
        stop.set()
        if capture_thread is not None:
            capture_thread.join(timeout=2)
        client.close()
        if capture_thread is not None and capture_thread.is_alive():
            raise LiveSpeakerError("Mikrofon okuma iş parçacığı kapanamadı.")
        print("Mikrofon ve Diart alt süreci serbest bırakıldı.", flush=True)
