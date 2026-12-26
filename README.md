# Türkçe Canlı Altyazı Sistemi

Ses ve görüntü destekli, konuşmacı ayrıştırmalı Türkçe canlı altyazı
üreten yerel bir masaüstü uygulaması geliştirmeyi amaçlayan bitirme projesi.

**Aşama 01**, faster-whisper ile WAV dosyasından Türkçe transkripsiyon ekler.
İşlem CPU üzerinde int8 ile çalışır. **Aşama 02**, bağımsız mikrofon kontrolü
ekler. Kamera ve arayüz henüz eklenmemiştir.

**Aşama 03**, mikrofon sesinden terminalde geçici ve kesin Türkçe altyazı üretir.

PyAV bağımlılığı `av<19` ile sınırlandırılır: faster-whisper 1.2.1'in kullandığı
`metadata_errors` argümanı PyAV 19'da kaldırılmıştır. Kurulum komutu uyumlu
PyAV sürümünü de seçer.

## Windows PowerShell ile çalıştırma

Python 3.10 veya üzeri gerekir. PowerShell'i repo kökünde açın:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m turkce_altyazi --help
.\.venv\Scripts\python.exe -m turkce_altyazi transcribe "ornek.wav"
```

Bu yol sanal ortamı etkinleştirmeyi veya PowerShell yürütme politikasını
değiştirmeyi gerektirmez. Yardım metni görüntülenmeli ve komut başarıyla
sonlanmalıdır. Repo kökünde doğrudan da çalıştırabilirsiniz:

```powershell
python -m turkce_altyazi --help
```

`python` komutu bulunamıyorsa ve Windows Python başlatıcısı kuruluysa
ilk komutta `python` yerine `py -3` kullanabilirsiniz.

## WAV transkripsiyonu

Kurulumdan sonra sanal ortamı etkinleştirerek çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\Activate.ps1
python -m turkce_altyazi transcribe "ornek.wav"
```

Etkinleştirme betiği engellenirse yukarıdaki doğrudan Python yolunu kullanın.
Varsayılan çok dilli model `small`dır. İlk çalıştırmada Hugging Face'den
indirilir; internet bağlantısı ve önbellek için disk alanı gerekir. Sonraki
çalıştırmalar aynı model önbelleğini kullanır. Model kullanıcı önbelleğinde
tutulur ve Git'e eklenmez. CUDA gerekmez. PyAV, FFmpeg kütüphanelerini
beraberinde getirir; ayrıca FFmpeg kurmanız gerekmez.
Kaynak: [faster-whisper belgeleri](https://github.com/SYSTRAN/faster-whisper).

Daha küçük bir çok dilli model için:

```powershell
python -m turkce_altyazi transcribe "ornek.wav" --model tiny
```

Dil `tr`, görev `transcribe` olarak sabittir. Her satır
`[başlangıç --> bitiş] metin` biçimindedir; zamanlar dosya başlangıcına göre
saniye cinsindendir. Otomatik tanıma hataları olabilir. Var olmayan dosya,
model erişimi veya ses çözümleme hatası başarısız çıkış koduyla bildirilir.
WAV dosyalarını, özel kayıtları, model ağırlıklarını ve sanal ortamı Git'e
eklemeyin; ilgili yollar `.gitignore` ile dışlanır.

## Mikrofon kontrolü (Aşama 02)

Repo kökünde PowerShell ile kurulumu güncelleyin ve varsayılan mikrofonu deneyin:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m turkce_altyazi mic-check --seconds 5
```

Komut yaklaşık 100 ms'lik mono ses bloklarının toplam süresini, RMS seviyesini
ve dBFS değerini gösterir. Sessizlikte `-inf` görülebilir; konuşurken RMS'nin
artması ve dBFS'nin sıfıra yaklaşması beklenir. Bu değerler kalibre edilmiş
ortam ses basıncı ölçümü değildir. Ses bellekte ölçülüp bırakılır; diske
kaydedilmez ve Whisper'a gönderilmez.

Cihaz listesindeki giriş kanalı olan bir cihazın numarasını veya adını seçin:

```powershell
.\.venv\Scripts\python.exe -m sounddevice
.\.venv\Scripts\python.exe -m turkce_altyazi mic-check --seconds 5 --device 1
```

Numara örnektir; kendi listenize göre değiştirin. Windows Ayarlar > Gizlilik
ve güvenlik > Mikrofon bölümünden mikrofon erişimini ve masaüstü uygulama
erişimini açın. Geçersiz cihaz veya erişim sorunu anlaşılır hata ve başarısız
çıkış kodu üretir. Süre dolunca veya Ctrl+C ile akış kapanır. Kontrol için
komutu yeniden başlatıp mikrofonun tekrar açıldığını doğrulayın; ayrıca uzun
bir `--seconds 30` denemesini Ctrl+C ile durdurun.

Windows pip kurulumu PortAudio'yu beraberinde getirir:
[sounddevice kurulum belgeleri](https://github.com/spatialaudio/python-sounddevice/blob/master/doc/installation.rst).

## Canlı Türkçe altyazı (Aşama 03)

Repo kökünde Windows PowerShell / VS Code terminalinde:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi live --model small
```

Varsayılan mikrofon kullanılır. `--device` ile cihaz numarası veya adı seçilebilir.
Süreli bir deneme için:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi live --model small --seconds 20
```

İlk model yüklemesi mikrofon açılmadan yapılır. Akış 16 kHz mono ses alır;
cihaz bu biçimi desteklemiyorsa anlaşılır hata verilir. Mikrofon ayrı iş
parçacığında yaklaşık 100 ms'lik blokları okur; CPU/int8 transkripsiyonu ses
alımını bekletmez. Ses yalnızca bellekte tutulur; dosyaya yazılmaz.

İki saniyede bir, en fazla altı saniyelik pencere çözülür (tam pencerelerde
dört saniye örtüşme). `Geçici:` satırı aynı terminal satırında yenilenir.
Son iki saniyedeki kelimeler geçicidir; daha eski kelimeler kesin satıra
alınır. Kesinleşmiş zaman aralıkları ve aynı zamandaki eşleşen sınır kelimeleri
yeniden yazılmaz; daha sonra gerçekten tekrarlanan sözler korunur. Bu,
zaman tabanlı prototip bir kesinleştirme kuralıdır; tanıma hataları veya büyük
kelime zaman kaymaları olabilir. Çok düşük seviyeli pencereler atlanır;
diğerlerinde VAD sessizliği süzer. Gürültüde yanlış metin üretilebilir.

Kesin satırlar sesin oturum içindeki başlangıç/bitiş zamanını ve şu değerleri
gösterir (saniye):

- `ilk`: satırdaki bütün kelimelerin ilk hipotezlerinin görüldüğü zamanların en büyüğü.
- `kesin`: satırın kesin olarak yazıldığı zaman.
- `ilk_gecikme` ve `kesin_gecikme`: bu zamanların satırın ses bitişine farkı.

Her kelime için ilk hipotez zamanı bellekte korunur. Ses zamanları örnek
sayısıyla, görünme/kesinleşme zamanları monoton saatle aynı oturum başlangıcına
göre tutulur. Donanımın giriş gecikmesi ayrıca kalibre edilmez. Değişen bir
kelimenin ilk zamanı yeni hipotezle başlar. İlk görünüm bazen doğrudan kesin
satır olabilir. Bunlar kelime hata oranı veya doğruluk ölçümü değildir.

İşlem yetişemezse en fazla 30 saniyelik ses kuyruklanır. Kuyruk veya cihaz
tamponu taşarsa ses kaybını gizlemek yerine hata verilip oturum kapatılır;
daha küçük çok dilli `--model base` veya `--model tiny` denenebilir.
Süreli oturum sonunda kalan ses işlenir; bu yüzden son çıktı belirtilen
süreden sonra gelebilir. Ctrl+C mikrofonu kapatır; kalan geçici metin zorla
kesinleştirilmez. Modelin yürüyen CPU çağrısının kesintiyi işlemesi gecikebilir.

Yerel kabul denemesi: birkaç saniye sessiz kalın, Türkçe bir cümle söyleyin,
kısa bir aradan sonra aynı cümleyi yeniden söyleyin. Geçici metnin değişmesini,
her sözün yalnızca bir kez kesinleşmesini ve gerçek tekrarın korunmasını
kontrol edin. Ctrl+C'den sonra komutu yeniden başlatıp cihazın açıldığını doğrulayın.

Otomatik kontroller:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
```

Model API kaynağı: [faster-whisper transkripsiyon kodu](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py).

## Kayıtta konuşmacı ayrıştırma (Aşama 04)

`transcribe --diarize`, iki kişinin sırayla konuştuğu bir WAV kaydına oturum
içi `Kişi 1`, `Kişi 2` etiketleri ekler. İlk konuşan model kümesi `Kişi 1`
olur; aynı model kimliği tekrar geldiğinde etiketi korunur. Kişilerin gerçek
kimlikleri tanınmaz ve etiketler farklı kayıtlar arasında kalıcı değildir.
Bu seçenek kayıt üzerinde çalışır; `mic-check` ve `live` komutlarına konuşmacı
ayrıştırma eklemez. Normal `transcribe` ek model veya token gerektirmez.

### Windows kurulumu ve uyumluluk

Mevcut Python 3.14 ortamı korunur. Konuşmacı ayrıştırma ek kurulumu Python
3.11 veya üzerini gerektirir. Temel komutların Python 3.10 gereksinimi
değişmez. Ağır bağımlılıklar isteğe bağlı `diarization` grubundadır:
`pyannote.audio==4.2.0`, `torch==2.11.0`, `torchaudio==2.11.0`,
`torchcodec==1.0.0`. `av<19` kısıtı korunur.

Repo kökünde PowerShell ile CPU paketlerini ve ek grubu kurun:

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.11.0" "torchaudio==2.11.0" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[diarization]"
.\.venv\Scripts\python.exe -m pip check
```

Ses mevcut faster-whisper/PyAV hattıyla bir kez mono 16 kHz olarak çözülür;
aynı bellek dizisi Whisper'a ve pyannote'a verilir. Böylece bu komutta
TorchCodec dosya çözümleme yolu kullanılmaz. Pyannote'un dosyayı doğrudan
açan genel örnekleri ayrıca Windows shared FFmpeg kitaplıkları gerektirebilir.
Bu uygulamanın önceden çözülmüş waveform yolu resmî olarak desteklenir.
Bağımlılık import uyarıları ile model erişim hatalarının ham içeriği token
sızmasını önlemek için gösterilmez; kullanıcıya düzeltme adımı verilir.

### Model erişimi ve token

Yerel CPU modeli
[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
kullanılır. Bu model CC-BY-4.0 lisanslıdır; model sayfasındaki erişim formunu
ve hesap bilgisi paylaşım koşullarını kendi hesabınızda inceleyip kabul edin.
Ardından [Hugging Face token sayfasından](https://huggingface.co/settings/tokens)
modeli okuma yetkisi olan bir token oluşturun. Fine-grained token kullanıyorsanız
erişiminiz olan gated modelleri okuma iznini de etkinleştirin.
Koşulları kabul etme işlemini uygulama sizin adınıza yapmaz.

Token'ı komut satırına açık yazmadan, yalnızca mevcut PowerShell oturumuna alın:

```powershell
$hfSecureToken = Read-Host "Hugging Face read token" -AsSecureString
$env:HF_TOKEN = [System.Net.NetworkCredential]::new('', $hfSecureToken).Password
Remove-Variable hfSecureToken
.\.venv\Scripts\python.exe -m turkce_altyazi transcribe "iki_kisi.wav" --diarize
```

İşiniz bitince ortam değişkenini temizleyebilirsiniz:

```powershell
Remove-Item Env:HF_TOKEN
```

Alternatif olarak proje kökünde `.env.example` dosyasını `.env` olarak
kopyalayın ve `HF_TOKEN=` satırına kendi token'ınızı yerel olarak ekleyin:

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m turkce_altyazi.diagnostics
.\.venv\Scripts\python.exe -m turkce_altyazi transcribe "iki_kisi.wav" --diarize
```

Kopyalama komutunu yalnızca `.env` henüz yoksa çalıştırın. Ortamda `HF_TOKEN`
zaten varsa (boş olsa bile) öncelik ondadır. Dosyadaki değeri kullanmak için
mevcut PowerShell oturumundaki değişkeni `Remove-Item Env:HF_TOKEN` ile kaldırın.
Her iki komut aynı yapılandırmayı kullanır: önce ortam, sonra paket kodunun
bulunduğu proje kökündeki `.env`; farklı çalışma dizinlerindeki `.env` dosyaları
aranmaz. UTF-8 dosyada yalnızca `HF_TOKEN` okunur; düz, tek veya çift tırnaklı
değer desteklenir, değişken genişletme yapılmaz. Token terminale veya loga
yazılmaz ve dosyadan işlem ortamına kopyalanmaz. Gerçek `.env` Git tarafından
dışlanır; sürümlenebilir `.env.example` yalnızca boş `HF_TOKEN=` yer tutucusudur.
İlk çalıştırmada model dosyaları
Hugging Face kullanıcı önbelleğine indirilir; internet ve yeterli disk alanı
gerekir. Kayıt uzak bir transkripsiyon hizmetine gönderilmez. Bu komut pyannote
telemetrisini kapatır. Ses kayıtları, model ağırlıkları, `.env` ve `.venv`
Git dışında kalmalıdır.

### Eşleştirme ve sınırlar

Whisper CPU/int8 ile Türkçe (`tr`, `transcribe`) çalışır ve kelime zamanlarını
üretir. Pyannote CPU ile tüm kaydı işler; bu aşamadaki iki kişilik kayıt
varsayımı nedeniyle `num_speakers=2` kullanılır. Üç veya daha fazla kişi ya da
tek kişi için bu varsayım uygun değildir.

Kelime aralığı, pyannote'un normal konuşmacı aralıklarıyla karşılaştırılır.
Bir kelimenin süresinin en az %80'i tek bir konuşmacıya özel olmalı; başka
kişiye ayrılan veya eşzamanlı konuşma içeren süre ayrı ayrı %10'u aşmamalıdır.
Bu oranlar zaman örtüşmesine dayalı uygulama kurallarıdır, model güven
puanları değildir. Eksik örtüşme, konuşmacı sınırını ortalayan kelime,
eşzamanlı konuşma ve sıfır süreli kelime `Konuşmacı belirsiz` olabilir.
Kelime zamanları yoksa karışık segment tek bir kişiye zorla atanmaz.
Örtüşmeyi gizleyebilen `exclusive_speaker_diarization` kullanılmaz.

Aynı etikete ait komşu kelimeler bir satırda birleştirilir; segment içindeki
konuşmacı değişimi ayrı satırlara bölünür. Zamanlar kayıt başlangıcına göre
saniyedir ve kayıt süresiyle sınırlandırılır. Whisper zamanlama hataları ve
pyannote kümeleme hataları etiketleri bozabilir; geometrik eşleşme konuşmacının
doğru tanındığını garanti etmez. Üst üste konuşan kişilerin ayrı metinleri
çıkarılmaz. Tüm kayıt bellekte tutulur; uzun kayıtlarda CPU süresi ve bellek
kullanımı artar.

### Kabul kontrolü

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m turkce_altyazi transcribe "ornek.wav"
.\.venv\Scripts\python.exe -m turkce_altyazi transcribe "iki_kisi.wav" --diarize
.\.venv\Scripts\python.exe -m pip check
```

`iki_kisi.wav` kullanıcı tarafından sağlanan yerel test kaydıdır (37,54 saniye).
Kayıt ve içeriği repoya eklenmez. Kayıtla gerçek konuşmacı etiketleme kontrolü
model erişimi sağlandıktan sonra yapılmalıdır: ilk kişi tekrar konuştuğunda
etiketinin değişmediğini, değişimlerin doğru yerde olduğunu ve satırların
`0 <= başlangıç <= bitiş <= 37.54` sınırında kaldığını kontrol edin.
Otomatik testler kontrollü aralıklar kullanır; gerçek model doğrulamasının
yerini tutmaz. Bu geliştirme oturumunda `HF_TOKEN` bulunmadığından gerçek
pyannote modeliyle etiketleme doğrulanmamıştır.

Yerel kontrollerde Python 3.14, pyannote.audio 4.2.0, PyTorch/torchaudio
2.11.0+cpu ve TorchCodec 1.0.0 kurulumu; pyannote importu, bellekten waveform
süresi ve çıktı arayüzü doğrulandı. 23 otomatik test ve `pip check` geçti.
`ornek.wav` normal transkripsiyonu ile `iki_kisi.wav` normal transkripsiyonunun
dört sıralı segmenti (son bitiş: 37,00 saniye) de kontrol edildi. Bu sonuçlar
gerçek modelin konuşmacı etiketlerini doğrulamaz.

### Community-1 yükleme sorununun güvenli tanılaması

Token'ı ortamda tanımladığınız **aynı PowerShell terminalinde** veya proje
kökündeki `.env` dosyasını hazırladıktan sonra çalıştırın:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi.diagnostics
```

Bu komut sırayla (1) `whoami` ile kimlik doğrulamasını, (2) gated
`config.yaml` dosyasına HEAD erişimini, (3) doğrulanan revizyonun indirilmesini,
(4) indirilen yerel dizinin CPU'ya yüklenmesini kontrol eder. Üçüncü adım
eksik model dosyalarını mevcut Hugging Face önbelleğine indirebilir; yeniden
indirmeyi zorlamaz. Dördüncü adımda ağ erişimi kapatılır. Yalnızca mevcut
önbelleği, ağa bağlanmadan kontrol etmek için `--local-only` ekleyin.

Yalnızca OK/FAIL/SKIP, istisna sınıfları, varsa sayısal HTTP durum kodları
ve modül/satır konumu yazılır. Token, hesap bilgileri, ham hata metni, URL,
header, yanıt gövdesi veya dosya yolları yazılmaz. Başka bir terminalde token
bulunmaması sizin terminalinizdeki token'ın geçersiz olduğunu göstermez.

Sonuçları aşamalarıyla birlikte yorumlayın: `401` kimlik doğrulamasının kabul
edilmediğini, `403` erişim/koşul/token kapsamı sorununu, `404` dosya veya
revizyonun bulunamadığını (ya da erişimin gizlendiğini) gösterebilir. Kimlik
kontrolü başarılı olsa bile model erişimi ayrıca başarısız olabilir.
İndirme başarılı, yerel yükleme başarısızsa Python/PyTorch/model yükleme
sorununu araştırın; bunu doğrudan token hatası olarak yorumlamayın.
Önbelleği veya sanal ortamı silmeden tanılama çıktısını inceleyin.

Resmî kaynaklar: [pyannote.audio](https://github.com/pyannote/pyannote-audio),
[bellekten ses girişi](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/core/io.py),
[PyTorch kurulumu](https://pytorch.org/get-started/locally/),
[TorchCodec uyumluluğu](https://github.com/pytorch/torchcodec#compatibility-with-torch-versions).
