"""Komut satırı giriş noktası."""

import argparse
import math
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m turkce_altyazi",
        description="Türkçe altyazı araçları.",
    )
    commands = parser.add_subparsers(dest="command")
    active = commands.add_parser("active-speaker-check",help="Sesli videoda TalkNet ile konuşan yüzü kontrol et")
    active.add_argument("video",type=Path)
    active.add_argument("--start",type=float,default=0,help="Dosya zamanında başlangıç saniyesi")
    active.add_argument("--seconds",type=float,help="İşlenecek kısa bölüm süresi (en fazla 300s)")
    active.add_argument("--no-preview",action="store_true",help="Pencere açmadan özet üret")
    active.add_argument("--play-audio",action="store_true",help="Önizlemede dosyanın sesini de çal")
    active.add_argument("--report",type=Path,help="İsteğe bağlı zaman/skor JSON raporu; data/ altında tutun")
    active.add_argument("--review",type=Path,help="Bu videoya ait önceki JSON skor raporunu yeniden çıkarım yapmadan incele")
    camera = commands.add_parser("camera-check", help="Kamerada yüz ve ağız bölgelerini takip et")
    camera.add_argument("--camera", type=int, default=0, help="Kamera numarası (varsayılan: 0)")
    camera.add_argument("--diagnostics", action="store_true", help="Görüntü/vektör olmadan kimlik bekleme koşullarını göster")
    transcribe = commands.add_parser("transcribe", help="WAV dosyasını Türkçe metne dönüştür")
    transcribe.add_argument("wav", type=Path, help="Türkçe konuşma içeren WAV dosyası")
    transcribe.add_argument("--model", default="small", help="Çok dilli Whisper modeli (varsayılan: small)")
    transcribe.add_argument("--diarize", action="store_true", help="Kayıtta iki konuşmacıyı CPU ile etiketle")
    mic = commands.add_parser("mic-check", help="Mikrofon süresini ve ses seviyesini göster")
    mic.add_argument("--seconds", type=float, default=5, help="Yakalama süresi (saniye, varsayılan: 5)")
    mic.add_argument("--device", help="Giriş cihazının numarası veya adı; varsayılan: sistem mikrofonu")
    streaming = commands.add_parser("live", help="Mikrofondan canlı Türkçe altyazı")
    streaming.add_argument("--model", default="small", help="Çok dilli model (varsayılan: small)")
    streaming.add_argument("--device", help="Mikrofon numarası veya adı")
    streaming.add_argument("--seconds", type=float, help="İsteğe bağlı oturum süresi")
    streaming.add_argument("--diarize", action="store_true", help="Ayrı Diart süreciyle canlı konuşmacı etiketleri")
    streaming.add_argument("--cpu-threads", type=int, default=4, help="Whisper CPU iş parçacıkları (varsayılan: 4)")
    streaming.add_argument("--diart-threads", type=int, default=2, help="Diart CPU iş parçacıkları (varsayılan: 2)")
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    if args.command=="active-speaker-check":
        if args.no_preview and args.play_audio:parser.error("--play-audio için önizleme açık olmalıdır.")
        from .talknet_backend import ActiveSpeakerError
        from .camera import CameraError
        from .diarization import safe_error_details
        try:
            from .active_speaker import run
            run(args.video,start=args.start,seconds=args.seconds,no_preview=args.no_preview,
                play_audio=args.play_audio,report=args.report,review=args.review)
        except KeyboardInterrupt:
            parser.exit(130,"\nDurduruldu; dosya/model/önizleme kaynakları kapatıldı.\n")
        except (ActiveSpeakerError,CameraError) as exc:
            parser.exit(1,f"Hata: {exc}\n")
        except ImportError:
            parser.exit(1,'Hata: Kurulum için python -m pip install -e ".[camera,active-speaker]"\n')
        except Exception as exc:
            parser.exit(1,"Hata: Aktif konuşmacı kontrolü tamamlanamadı. "+safe_error_details(exc)+"\n")
        return
    if args.command == "camera-check":
        if args.camera < 0:
            parser.error("--camera sıfır veya pozitif bir tam sayı olmalıdır.")
        from .camera import CameraError, camera_check
        try:
            camera_check(args.camera,diagnostics=args.diagnostics)
        except CameraError as exc:
            parser.exit(1,f"Hata: {exc}\n")
        return
    if args.command in ("mic-check", "live"):
        if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
            parser.error("--seconds sonlu ve sıfırdan büyük olmalıdır.")
        if args.command == "live" and not (1 <= args.cpu_threads <= 64 and 1 <= args.diart_threads <= 64):
            parser.error("CPU iş parçacığı sayıları 1–64 olmalıdır.")
        from .microphone import mic_check

        device = args.device
        if device is not None:
            try:
                device = int(device)
            except ValueError:
                pass
        try:
            if args.command == "live":
                from .live import live
                live(args.model, device, args.seconds, diarize=args.diarize,
                     cpu_threads=args.cpu_threads, diart_threads=args.diart_threads)
            else:
                mic_check(args.seconds, device)
        except KeyboardInterrupt:
            print("\nDurduruldu; mikrofon serbest bırakıldı.")
        except Exception as exc:
            if args.command == "live":
                from .live import LiveError
                if isinstance(exc, LiveError):
                    parser.exit(1, f"Hata: {exc}\n")
            parser.exit(1, f"Hata: Mikrofon açılamadı veya ses alınamadı: {exc}\n"
                        "Cihazı, Windows mikrofon izinlerini ve kurulumu kontrol edin.\n"
                        "Cihaz listesi: python -m sounddevice\n")
        return
    if not args.wav.is_file():
        parser.error(f"WAV dosyası bulunamadı: {args.wav}")
    if args.wav.suffix.lower() != ".wav":
        parser.error("Lütfen .wav uzantılı bir ses dosyası seçin.")
    if args.diarize:
        from .diarization import DiarizationError, transcribe_diarized
        try:
            print("CPU: konuşmacı ayrıştırma ve Türkçe transkripsiyon başlatılıyor.", file=sys.stderr)
            for caption in transcribe_diarized(args.wav, args.model):
                print(f"[{caption.start:.3f} --> {caption.end:.3f}] {caption.speaker}: {caption.text}", flush=True)
        except DiarizationError as exc:
            parser.exit(1, f"Hata: {exc}\n")
        except KeyboardInterrupt:
            parser.exit(130, "\nİşlem durduruldu.\n")
        return
    try:
        from .transcription import load_model, transcribe
        print(f"Model yükleniyor: {args.model} (CPU, int8). İlk kullanımda indirilir.", file=sys.stderr)
        model = load_model(args.model)
        segments = transcribe(model, str(args.wav))
        for segment in segments:
            print(f"[{segment.start:.3f} --> {segment.end:.3f}] {segment.text.strip()}", flush=True)
    except ImportError:
        parser.exit(1, "Hata: faster-whisper yüklenemedi. Kurulum için: python -m pip install -e .\n")
    except Exception as exc:
        parser.exit(1, f"Hata: Transkripsiyon tamamlanamadı: {exc}\n")


if __name__ == "__main__":
    main()
