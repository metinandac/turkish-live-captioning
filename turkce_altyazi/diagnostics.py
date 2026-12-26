"""Token'ı göstermeden HF erişimi, indirme ve yerel yüklemeyi ayır."""

import argparse
import os

from .config import ConfigurationError, get_hf_token
from .diarization import MODEL_ID, quiet_model_output, safe_error_details


def check(label, operation):
    try:
        with quiet_model_output():
            result = operation()
        print(f"{label}: OK", flush=True)
        return True, result
    except Exception as exc:
        print(f"{label}: FAIL | {safe_error_details(exc)}", flush=True)
        return False, None


def load_local(snapshot):
    """İndirilmiş dizini yükle; eksik alt model için ağ isteği yapma."""
    import torch
    from pyannote.audio import Pipeline

    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    # Hub zaten import edilmiş olabileceğinden istemci sabitini de geçici ayarla.
    from huggingface_hub import constants
    previous_constant = constants.HF_HUB_OFFLINE
    constants.HF_HUB_OFFLINE = True
    try:
        pipeline = Pipeline.from_pretrained(snapshot, token=False)
        if pipeline is None:
            raise RuntimeError("Local pipeline unavailable")
        pipeline.to(torch.device("cpu"))
        return pipeline
    finally:
        constants.HF_HUB_OFFLINE = previous_constant
        if previous is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = previous


def diagnose(local_only=False):
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    try:
        from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, snapshot_download
    except Exception as exc:
        print("Hub import: FAIL | " + safe_error_details(exc))
        return 1
    try:
        token = get_hf_token()
    except ConfigurationError as exc:
        print(f"Yapılandırma: FAIL | {exc}")
        return 1
    print("HF_TOKEN (ortam/.env): " + ("tanımlı" if token else "tanımlı değil"), flush=True)
    snapshot = None
    results = []
    if local_only or not token:
        print("1 kimlik doğrulama: SKIP | " + ("yerel kontrol" if local_only else "yapılandırmada token yok"))
        print("2 Community-1 erişimi: SKIP")
        print("3 model indirme: SKIP")
    else:
        auth, _ = check("1 kimlik doğrulama", lambda: HfApi(token=token).whoami())
        results.append(auth)
        access, metadata = check("2 Community-1 config erişimi", lambda: get_hf_file_metadata(
            hf_hub_url(MODEL_ID, "config.yaml"), token=token,
        ))
        results.append(access)
        if access:
            # HEAD ile doğrulanan revizyonu indir; yeniden indirmeyi zorlamaz.
            downloaded, snapshot = check("3 model indirme", lambda: snapshot_download(
                MODEL_ID, revision=metadata.commit_hash, token=token,
                max_workers=2,
            ))
            results.append(downloaded)
        else:
            print("3 model indirme: SKIP | config erişimi başarısız")
    if snapshot is None:
        cached, snapshot = check("yerel snapshot bulma (ağ yok)", lambda: snapshot_download(
            MODEL_ID, local_files_only=True, token=False,
        ))
        if not cached:
            print("4 yerel CPU model yükleme: SKIP | bu işlemin önbelleğinde snapshot bulunamadı")
            return 1
    loaded, _ = check("4 yerel CPU model yükleme (ağ yok)", lambda: load_local(snapshot))
    return 0 if loaded and all(results) else 1


def main():
    parser = argparse.ArgumentParser(description="Gizli bilgi göstermeyen Community-1 tanılaması")
    parser.add_argument("--local-only", action="store_true", help="Ağa bağlanmadan yalnızca mevcut önbelleği dene")
    args = parser.parse_args()
    try:
        return diagnose(args.local_only)
    except KeyboardInterrupt:
        print("\nTanılama durduruldu.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
