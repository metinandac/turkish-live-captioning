"""Token yapılandırması: işlem ortamı önce, proje kökündeki .env sonra."""

import os
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigurationError(RuntimeError):
    """Yapılandırma değerlerini içermeyen kullanıcı hatası."""


def get_hf_token():
    # Boş bir ortam değişkeni de dosyadaki değeri bilinçli olarak geçersiz kılar.
    if "HF_TOKEN" in os.environ:
        return os.environ["HF_TOKEN"].strip()
    try:
        lines = (PROJECT_ROOT / ".env").read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError):
        raise ConfigurationError("Proje kökündeki .env dosyası UTF-8 olarak okunamadı.") from None
    token = ""
    for line in lines:
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        if not separator or key.strip() != "HF_TOKEN":
            continue
        value = value.strip()
        if value.startswith(("'", '"')):
            closing = value.find(value[0], 1)
            tail = value[closing + 1:].strip() if closing >= 0 else ""
            if closing < 0 or (tail and not tail.startswith("#")):
                raise ConfigurationError(".env dosyasındaki HF_TOKEN satırının tırnaklarını kontrol edin.")
            token = value[1:closing].strip()
        else:
            token = re.split(r"\s+#", value, maxsplit=1)[0].strip()
    return token
