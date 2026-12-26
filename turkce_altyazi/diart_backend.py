"""Doğrulanan CPU Diart ayarları; yalnızca .venv-diart içinde çağrılır."""

from .config import get_hf_token
from .diarization import quiet_model_output, safe_error_details

MODELS = ("pyannote/segmentation-3.0", "pyannote/embedding")
SETTINGS = dict(duration=5.0, step=0.5, latency=1.5, max_speakers=20,
                delta_new=1.0, tau_active=0.6, rho_update=0.3)


def build_pipeline(segmentation, embedding, **overrides):
    import diart
    import torch
    from .diart_probe import local_channel_count, validate_cluster_capacity

    settings = SETTINGS | overrides
    validate_cluster_capacity(local_channel_count(segmentation), settings["max_speakers"])
    return diart.SpeakerDiarization(diart.SpeakerDiarizationConfig(
        segmentation=segmentation, embedding=embedding, device=torch.device("cpu"), **settings,
    ))


def load_pipeline():
    token = get_hf_token()
    if not token:
        raise RuntimeError("HF_TOKEN ortamda veya proje .env dosyasında bulunamadı.")
    try:
        with quiet_model_output():
            from diart.models import SegmentationModel, EmbeddingModel
            segmentation = SegmentationModel.from_pretrained(MODELS[0], use_hf_token=token)
            embedding = EmbeddingModel.from_pretrained(MODELS[1], use_hf_token=token)
            segmentation.load()
            embedding.load()
            return build_pipeline(segmentation, embedding)
    except Exception as exc:
        raise RuntimeError("Diart CPU modelleri yüklenemedi; ön testi ve model erişimlerini kontrol edin. "
                           + safe_error_details(exc)) from None
