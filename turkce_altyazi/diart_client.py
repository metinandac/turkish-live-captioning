"""Sınırlı IPC kuyruklarıyla ayrı Python/Diart sürecinin yaşam döngüsü."""

from pathlib import Path
import queue
import subprocess
import threading
import time

from .config import PROJECT_ROOT
from .diart_protocol import RATE, audio_message, read_message, validate_result, write_message


class DiartClientError(RuntimeError):
    """Safe application-owned IPC error."""


class DiartClient:
    def __init__(self, *, command=None, capacity=300, startup_timeout=180, cpu_threads=2):
        if type(cpu_threads) is not int or not 1 <= cpu_threads <= 64:
            raise ValueError("Diart CPU iş parçacığı sayısı 1–64 olmalıdır.")
        python = PROJECT_ROOT / ".venv-diart" / "Scripts" / "python.exe"
        self.command = command or [str(python), "-u", "-m", "turkce_altyazi.diart_worker",
                                   "--cpu-threads", str(cpu_threads)]
        self.capacity = capacity
        self.startup_timeout = startup_timeout
        self.outbox = queue.Queue(capacity)
        self.results = queue.Queue(capacity)
        self.ready = threading.Event()
        self.done = threading.Event()
        self.closing = threading.Event()
        self.failure = None
        self.process = None
        self.threads = []
        self.samples = 0
        self.seq = 0
        self.watermark = 0.0
        self.origin = None

    def fail(self, message):
        if self.failure is None:
            self.failure = DiartClientError(message)

    def ensure_healthy(self):
        if self.failure:
            raise self.failure

    def start(self):
        try:
            self.process = subprocess.Popen(
                self.command, cwd=str(PROJECT_ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, bufsize=0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.threads = [threading.Thread(target=self._read, name="diart-reader", daemon=True),
                            threading.Thread(target=self._write, name="diart-writer", daemon=True)]
            for thread in self.threads:
                thread.start()
            deadline = time.monotonic() + self.startup_timeout
            while not self.ready.wait(0.05):
                self.ensure_healthy()
                if time.monotonic() >= deadline:
                    raise DiartClientError("Diart başlangıcı zaman aşımına uğradı; modelleri diart_probe ile kontrol edin.")
            self.ensure_healthy()
        except FileNotFoundError:
            self.close()
            raise DiartClientError(".venv-diart Python bulunamadı; README'deki ayrı ortam kurulumunu yapın.") from None
        except BaseException:
            self.close()
            raise

    def begin(self, origin):
        self.origin = origin

    def submit(self, block, start_sample):
        self.ensure_healthy()
        if not self.ready.is_set() or block.ndim != 1 or not 0 < len(block) <= 1600:
            raise DiartClientError("Diart hazır değil veya ses blok biçimi geçersiz.")
        if start_sample != self.samples:
            raise DiartClientError("Diart ses zaman çizelgesinde boşluk/tekrar var.")
        pcm = block.astype("<f4", copy=False).tobytes()
        message = audio_message(self.seq, start_sample, pcm)
        self.samples += len(block)
        self.seq += 1
        try:
            self.outbox.put_nowait(message)
        except queue.Full:
            self.fail("Diart ses kuyruğu doldu (30 saniye); ses kaybını gizlememek için oturum durduruldu.")
            self.ensure_healthy()

    def _write(self):
        try:
            while not self.closing.is_set():
                try:
                    message = self.outbox.get(timeout=0.05)
                except queue.Empty:
                    continue
                write_message(self.process.stdin, message)
                if message["kind"] == "finish":
                    return
        except (OSError, ValueError, TypeError):
            if not self.closing.is_set():
                self.fail("Diart ses bağlantısı koptu; oturum durduruldu.")

    def _read(self):
        try:
            while not self.closing.is_set():
                message = read_message(self.process.stdout)
                received = time.monotonic()
                if message is None:
                    if not self.done.is_set():
                        self.fail("Diart alt süreci beklenmedik biçimde kapandı; diart_probe ile kontrol edin.")
                    return
                kind = message.get("kind")
                if kind == "ready":
                    if self.ready.is_set() or message.get("version") != 1 or message.get("sample_rate") != RATE:
                        raise ValueError("IPC ready")
                    self.ready.set()
                elif kind == "error":
                    reasons = {"model_load": "Diart CPU modeli yüklenemedi; HF_TOKEN ve diart_probe sonucunu kontrol edin.",
                               "protocol": "Diart ses protokolü/sıra kontrolü başarısız; veri kaybı olabilir.",
                               "inference": "Diart çıkarımı başarısız; ayrı ortamı ve diart_probe sonucunu kontrol edin."}
                    self.fail(reasons.get(message.get("code"), "Diart alt süreç hatası."))
                    return
                elif kind == "turns":
                    if not self.ready.is_set():
                        raise ValueError("IPC order")
                    self.watermark = validate_result(message, self.samples/RATE, self.watermark)
                    # Yalnızca izin verilen alanlar tüketilir; ham alt süreç çıktısı loglanmaz.
                    result = dict(turns=message["turns"], covered_until=self.watermark, received_at=received)
                    try:
                        self.results.put_nowait(result)
                    except queue.Full:
                        self.fail("Diart sonuç kuyruğu doldu; etiket kaybını gizlememek için oturum durduruldu.")
                        return
                elif kind == "done":
                    if message.get("end_sample") != self.samples:
                        raise ValueError("IPC end")
                    self.done.set()
                    return
                else:
                    raise ValueError("IPC kind")
        except Exception:
            if not self.closing.is_set():
                self.fail("Diart geçersiz veya aşırı büyük IPC çıktısı üretti; oturum durduruldu.")

    def poll(self):
        self.ensure_healthy()
        output = []
        while True:
            try:
                result = self.results.get_nowait()
            except queue.Empty:
                return output
            result["ready_at"] = result.pop("received_at") - self.origin
            output.append(result)

    def finish(self, timeout=20):
        self.ensure_healthy()
        try:
            self.outbox.put_nowait(dict(kind="finish", end_sample=self.samples))
        except queue.Full:
            raise DiartClientError("Diart kuyruğu bitişte dolu; kalan etiketler tamamlanamadı.") from None
        deadline = time.monotonic() + timeout
        while not self.done.wait(0.05):
            self.ensure_healthy()
            if time.monotonic() >= deadline:
                raise DiartClientError("Diart bitişi zaman aşımına uğradı; kalan etiketler tamamlanamadı.")
        self.ensure_healthy()

    def close(self):
        self.closing.set()
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=3)
            for pipe in (self.process.stdin, self.process.stdout):
                if pipe:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        for thread in self.threads:
            thread.join(timeout=2)
