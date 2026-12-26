"""Ayrı Diart ortamında güvenli model ve WAV akış ön testi.

Proje kökünde .venv-diart/Scripts/python.exe -m turkce_altyazi.diart_probe
ile çalıştırılır; ana uygulamanın bağımlılıklarını bu ortama kurmaz.
"""

import argparse
from itertools import groupby
import math
from pathlib import Path
import time


def summarize_turns(turns):
    """Ham kimlikleri say; geri dönüşü yalnızca tek konuşmacılı zamanlarda ara."""
    legacy = [key for key, _ in groupby(t[2] for t in sorted(turns))]
    labels = sorted({speaker for _, _, speaker in turns})
    merged = []
    for speaker in labels:
        for start, end, _ in sorted(t for t in turns if t[2] == speaker):
            if merged and merged[-1][2] == speaker and start <= merged[-1][1] + 1e-6:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]), speaker)
            else:
                merged.append((start, end, speaker))
    merged.sort()
    boundaries = sorted({edge for start, end, _ in merged for edge in (start, end)})
    exclusive = []
    for left, right in zip(boundaries, boundaries[1:]):
        active = {speaker for start, end, speaker in merged if start < right and end > left}
        if len(active) == 1:
            exclusive.append(next(iter(active)))
    sequence = [key for key, _ in groupby(exclusive)]
    first = sequence[0] if sequence else None
    returning = bool(first and any(sequence[i] == first and any(s != first for s in sequence[1:i])
                                  for i in range(2, len(sequence))))
    return {
        "speaker_count": len(labels), "returning_cluster_observed": returning,
        "cluster_ids": labels, "exclusive_sequence": sequence,
        "merged_turns": merged, "turn_count": len(turns),
        "legacy_speaker_count": len(set(legacy)),
        "legacy_returning_cluster_observed": any(legacy[i] == legacy[i+2] != legacy[i+1]
                                                  for i in range(len(legacy)-2)),
    }

from .config import ConfigurationError, get_hf_token
from .diagnostics import check
from .diarization import safe_error_details

MODELS = ("pyannote/segmentation-3.0", "pyannote/embedding")
RATE = 16000


def local_channel_count(wrapper):
    model = wrapper.model
    specs = getattr(model, "specifications", None)
    if specs is None:
        specs = model.model.specifications  # Diart PowersetAdapter
    return len(specs.classes)


def validate_cluster_capacity(local_channels, max_speakers):
    if max_speakers < local_channels:
        raise ValueError(
            "Diart 0.9.2 requires max_speakers >= segmentation local channels; "
            "a smaller rectangular assignment matrix can lose local speaker IDs"
        )


def stream_windows(audio, duration=5.0, step=0.5):
    """İlk sesi ve son kuyruğu koruyan, ortak zamanda örtüşen pencereler."""
    import numpy as np

    size, hop = round(duration * RATE), round(step * RATE)
    left = size - hop
    padded = np.concatenate((np.zeros((left, 1), dtype=np.float32), audio,
                             np.zeros((size, 1), dtype=np.float32)))
    for offset in range(0, len(padded) - size + 1, hop):
        yield (offset - left) / RATE, padded[offset:offset + size].copy()


def run_stream(pipeline, path, *, trace=False):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from pyannote.core import SlidingWindow, SlidingWindowFeature

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    input_info = {"original_rate": rate, "original_channels": audio.shape[1],
                  "channel_rms": np.sqrt(np.mean(audio**2, axis=0)).tolist(),
                  "channel_peak": np.max(np.abs(audio), axis=0).tolist()}
    audio = np.mean(audio, axis=1, keepdims=True)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor).astype(np.float32)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("WAV contains no usable samples")
    duration = len(audio) / RATE
    input_info.update({"model_rate": RATE, "model_channels": audio.shape[1],
                       "dtype": str(audio.dtype), "rms": float(np.sqrt(np.mean(audio**2))),
                       "peak": float(np.max(np.abs(audio))),
                       "clipped_fraction": float(np.mean(np.abs(audio) >= 1))})
    turns = []
    trace_rows = []
    clustering = pipeline.clustering
    original_identify = clustering.identify
    current_start = [0.0]
    def identify(segmentation, embeddings):
        from pyannote.core.utils.distance import cdist
        rows = []
        values = embeddings.detach().cpu().numpy()
        centers = sorted(clustering.active_centers)
        for local in range(len(values)):
            activation = segmentation.data[:, local]
            if np.max(activation) < clustering.tau_active or not np.isfinite(values[local]).all():
                continue
            nearest = None
            if centers:
                nearest = float(cdist(values[local:local+1], clustering.centers[centers], metric="cosine").min())
            rows.append({"window_start": current_start[0], "local": local,
                         "speech_fraction": float(np.mean(activation)), "nearest_distance": nearest,
                         "eligible_for_new": bool(np.mean(activation) >= clustering.rho_update)})
        before = clustering.num_known_speakers
        result = original_identify(segmentation, embeddings)
        for row in rows:
            row["clusters_before"] = before
            row["clusters_after"] = clustering.num_known_speakers
        trace_rows.extend(rows)
        return result
    if trace:
        clustering.identify = identify
    started = time.monotonic()
    windows = 0
    for start, chunk in stream_windows(audio):
        current_start[0] = start
        feature = SlidingWindowFeature(chunk, SlidingWindow(start=start, duration=1/RATE, step=1/RATE))
        annotation, _ = pipeline([feature])[0]
        windows += 1
        for interval, _, speaker in annotation.itertracks(yield_label=True):
            if not math.isfinite(interval.start) or not math.isfinite(interval.end):
                raise ValueError("Invalid speaker timestamps")
            left, right = max(0.0, interval.start), min(duration, interval.end)
            if right > left:
                if not (math.isfinite(left) and math.isfinite(right)):
                    raise ValueError("Invalid speaker timestamps")
                turns.append((left, right, str(speaker)))
    elapsed = time.monotonic() - started
    clustering.identify = original_identify
    return {
        "duration_s": round(duration, 3), "windows": windows,
        **summarize_turns(turns), "audio_input": input_info,
        "internal_cluster_count": clustering.num_known_speakers, "clustering_trace": trace_rows,
        "processing_s": round(elapsed, 3), "rtf": round(elapsed / duration, 3),
    }


def run(path, *, delta_new=1.0, tau_active=0.6, rho_update=0.3, show_turns=False,
        trace=False, report=None, max_speakers=20):
    def imports():
        import diart
        import torch
        import torchaudio
        from diart.models import SegmentationModel, EmbeddingModel
        from pyannote.core import SlidingWindowFeature
        return diart, torch, SegmentationModel, EmbeddingModel

    ok, modules = check("Diart/PyTorch/pyannote imports", imports)
    if not ok:
        return 1
    diart, torch, segmentation_class, embedding_class = modules
    import importlib.metadata as metadata
    print("Versions: " + ", ".join(f"{name}={metadata.version(name)}" for name in
                                    ("diart", "numpy", "pyannote.audio", "torch", "torchaudio")))
    try:
        token = get_hf_token()
    except ConfigurationError as exc:
        print(f"Configuration: FAIL | {exc}")
        return 1
    if not token:
        print("Model loading: SKIP | HF_TOKEN missing in environment/project .env")
        return 1
    from huggingface_hub import HfApi, hf_hub_url, get_hf_file_metadata
    auth, _ = check("HF identity", lambda: HfApi(token=token).whoami())
    if not auth:
        return 1
    wrappers = []
    for model_id, model_class in zip(MODELS, (segmentation_class, embedding_class)):
        accessible, _ = check(model_id + " weights access", lambda model_id=model_id:
                              get_hf_file_metadata(hf_hub_url(model_id, "pytorch_model.bin"), token=token))
        if not accessible:
            wrappers.append(None)
            continue
        def load(model_id=model_id, model_class=model_class):
            wrapper = model_class.from_pretrained(model_id, use_hf_token=token)
            wrapper.load()
            wrapper.to(torch.device("cpu"))
            return wrapper
        loaded, wrapper = check(model_id + " actual CPU model loading", load)
        wrappers.append(wrapper if loaded else None)
    if any(wrapper is None for wrapper in wrappers):
        print("WAV streaming simulation: SKIP | required real models are not loaded")
        return 1
    local_channels = local_channel_count(wrappers[0])
    capacity_ok, _ = check("Diart local/global channel capacity",
                           lambda: validate_cluster_capacity(local_channels, max_speakers))
    print(f"Segmentation local channels: {local_channels}; global upper bound: {max_speakers}")
    if not capacity_ok:
        print("Use --max-speakers at least as large as local channels (official default: 20).")
        return 1
    def build_pipeline():
        from .diart_backend import build_pipeline as build
        return build(wrappers[0], wrappers[1], max_speakers=max_speakers,
                     delta_new=delta_new, tau_active=tau_active, rho_update=rho_update)
    ok, pipeline = check("Diart pipeline construction", build_pipeline)
    if not ok:
        return 1
    ok, result = check("Real WAV streaming simulation", lambda: run_stream(pipeline, path, trace=trace))
    if not ok:
        return 1
    import json
    result["config"] = {"segmentation": MODELS[0], "embedding": MODELS[1],
                        "duration": 5, "step": 0.5, "latency": 1.5, "max_speakers": max_speakers,
                        "delta_new": delta_new, "tau_active": tau_active, "rho_update": rho_update}
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("merged_turns", "clustering_trace")}))
    if show_turns:
        for start, end, speaker in result["merged_turns"]:
            print(f"[{start:.3f} --> {end:.3f}] cluster={speaker}")
    if result["speaker_count"] != 2 or not result["returning_cluster_observed"]:
        print("Two-speaker/returning-cluster check: FAIL | inspect model output before integration")
        return 1
    print("Two-speaker/returning-cluster check: OK | requires human speaker-identity review")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Isolated Diart real-model preflight; no audio files are written")
    parser.add_argument("--wav", type=Path, default=Path("iki_kisi.wav"))
    parser.add_argument("--delta-new", type=float, default=1.0, help="Cosine distance threshold for a new cluster")
    parser.add_argument("--tau-active", type=float, default=0.6)
    parser.add_argument("--rho-update", type=float, default=0.3)
    parser.add_argument("--max-speakers", type=int, default=20, help="Upper bound, never a forced speaker count; official default: 20")
    parser.add_argument("--show-turns", action="store_true")
    parser.add_argument("--trace-clustering", action="store_true")
    parser.add_argument("--report", type=Path, help="Write only safe timing/cluster diagnostics to JSON")
    args = parser.parse_args()
    if not args.wav.is_file():
        parser.error("Test WAV file not found")
    if not math.isfinite(args.delta_new) or not 0 < args.delta_new <= 2:
        parser.error("--delta-new must be finite and within (0, 2]")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (args.tau_active, args.rho_update)):
        parser.error("--tau-active and --rho-update must be finite and within [0, 1]")
    if args.max_speakers < 1:
        parser.error("--max-speakers must be positive")
    try:
        return run(args.wav, delta_new=args.delta_new, tau_active=args.tau_active,
                   rho_update=args.rho_update, show_turns=args.show_turns,
                   trace=args.trace_clustering, report=args.report, max_speakers=args.max_speakers)
    except KeyboardInterrupt:
        print("\nPreflight stopped; no microphone was opened.")
        return 130
    except Exception as exc:
        print("Preflight: FAIL | " + safe_error_details(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
