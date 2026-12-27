# Türkçe Canlı Altyazı Sistemi

Ses ve görüntü destekli, konuşmacı ayrıştırmalı Türkçe canlı altyazı
üreten yerel bir masaüstü uygulaması geliştirmeyi amaçlayan bitirme projesi.

**Aşama 01**, faster-whisper ile WAV dosyasından Türkçe transkripsiyon ekler.
İşlem CPU üzerinde int8 ile çalışır. **Aşama 02**, bağımsız mikrofon kontrolü
ekler.

**Aşama 03**, mikrofon sesinden terminalde geçici ve kesin Türkçe altyazı üretir.
**Aşama 06**, bağımsız OpenCV penceresinde yüz ve ağız bölgelerini gösterip
oturum içi görsel kişi kimliği ve geometrik iz üretir; altyazı-yüz eşleştirmesi yapmaz.
**Aşama 07**, sesli video kaydında TalkNet ile konuşan yüzün skor ve zaman
aralıklarını çıkarır. Canlı mikrofon veya altyazı-yüz bağlantısı içermez.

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

## Aşama 05: ayrı süreçte canlı konuşmacı ayrıştırma

**Durum: Python 3.11.9 ile ayrı Diart ortamı ve gerçek WAV ön testi doğrulandı;
seçilen üç konuşma aralığı kullanıcı tarafından dinlenerek onaylandı.
Kullanıcı fiziksel mikrofonda kişilerin genel olarak doğru ayrıldığını,
bazı bölümlerin belirsiz kaldığını ve Ctrl+C ile kaynakların bırakıldığını
bildirdi. Bu sınırlı gözlem genel doğruluk ölçümü değildir.**
`live --diarize` ayrı `.venv-diart` sürecini kullanır. Mevcut `live`,
`mic-check`, WAV `--diarize` ve `diagnostics` davranışları korunur.

Kontrolün başlangıcı Aşama 04'ü içeren `main` commit'i `15d7769`dur.
Çalışma dalı: `feature/live-speaker-diarization`. Ortam Python 3.14.0,
pyannote.audio 4.2.0, pyannote-core 6.1.0, PyTorch/torchaudio 2.11.0+cpu,
NumPy 2.5.4 ve PyAV 18.1.0 içerir. `av<19` kısıtı korunur.

### Doğrulanan engel

Güncel yayımlanmış Diart 0.9.2 ve resmî ana dal bağımlılıkları
`numpy>=1.20.2,<2.0.0` ister. Kurulu pyannote-core 6.1.0 ise `numpy>=2.0`
ister; iki koşul aynı ortamda sağlanamaz. Pyannote.audio 4.2.0'ın
`pyannote-core>=6.1.0` gereksinimi nedeniyle yalnızca NumPy'ı düşürmek de
Aşama 04 ortamını bozacaktır. Kurulum yapmadan çalıştırılan kontrol:

```powershell
.\.venv\Scripts\python.exe -m pip install --dry-run --only-binary=:all: "diart==0.9.2" "numpy>=2"
```

Sonuç: `ResolutionImpossible`; bu tek-ortam denemesi kurulum yapmadı.
Aşağıdaki ayrı ortam kurulumu ana `.venv` sürümlerini değiştirmez. Gerçek
modellerle WAV akış benzetimi ve kullanıcı tarafından fiziksel mikrofon
denemesi yapıldı. Otomatik ölçümler ile kullanıcı gözlemlerinin kapsamı
aşağıdaki ayrı bölümlerde belirtilir.

Diart ayrı segmentasyon ve embedding modelleriyle artımlı kümeleme yapar.
Community-1 kayıt pipeline'ı doğrudan bu iki model arayüzünün yerine
konulamaz. Resmî desteklenen model listesinde `pyannote/segmentation`,
`pyannote/segmentation-3.0` ve `pyannote/embedding` gibi modeller vardır;
Community-1 için doğrudan kullanım gösterilmez. Varsayılan Diart yükleyicisi
`use_auth_token` kullanırken kurulu pyannote 4.2 API'si `token` parametresini
tanımlar; NumPy engeli çözülse bile yükleyici uyarlaması ayrıca doğrulanmalıdır.
Diart'ın dokümanındaki FFmpeg/PortAudio/libsndfile koşulları da yeni ortam
için ayrıca kontrol edilmelidir. `av<19` bu NumPy/API sorunlarını çözmez.

### Seçilen yol: ayrı ortam ve ayrı süreç

Ana uygulama ve Aşama 04 mevcut `.venv` içinde korunur. Python 3.11.9 x64
ile `.venv-diart` oluşturuldu ve Git tarafından dışlandığı doğrulandı.
Ayrı ortamda Diart 0.9.2, NumPy 1.26.4, pyannote.audio 3.3.2,
pyannote-core 5.0.0, PyTorch/torchaudio 2.5.1+cpu ve torchvision 0.20.1+cpu
importları doğrulandı. Paket çözümlemesi tek başına yeterli olmadı:
pyannote-core 5'in kullandığı `matplotlib.cm.get_cmap` yeni Matplotlib'de
kaldırıldığı için import hatası alındı; Matplotlib 3.8.4 ile düzeltildi.

`requirements-diart.txt`, kurulu 111 paketin tam sürümlerini ve resmî CPU
indeksini içerir. Kurulum, import, pip check, iki gerçek modelin CPU'ya
yüklenmesi ve `iki_kisi.wav` akış benzetimi doğrulandı. Bu, farklı kayıtlar
için genel doğruluk kanıtı değildir. Bu dosyayı ana `.venv`
içine kurmayın; proje için `pip install -e .[diarization]` komutunu da Diart
ortamında çalıştırmayın. Python 3.11.9 kurulu bir makinede sıfırdan kurulum:

```powershell
py -3.11 -m venv .venv-diart
.\.venv-diart\Scripts\python.exe -m pip install --no-compile -r requirements-diart.txt
.\.venv-diart\Scripts\python.exe -m pip check
```

### Gerçek model erişimi ve yeniden çalıştırılabilir ön test

Bu ön test için seçilen ek modeller:
[pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
ve [pyannote/embedding](https://huggingface.co/pyannote/embedding).
Her ikisinin model koşullarını aynı Hugging Face hesabında inceleyip kabul
edin. Fine-grained token kullanılıyorsa bu gated modellere okuma kapsamını
da etkinleştirin. Community-1 erişimi bu izinleri otomatik sağlamaz.
Mevcut ortak yapılandırma kullanılır: önce ortam `HF_TOKEN`, yoksa proje
kökündeki `.env`. Token ve hesap bilgileri yazdırılmaz.

Proje kökünde gerçek model ve WAV ön testini çalıştırın:

```powershell
.\.venv-diart\Scripts\python.exe -m turkce_altyazi.diart_probe --wav iki_kisi.wav --show-turns
```

İlk erişim kontrolünde iki model için de HTTP 403 alınmıştı. Model erişimi
sağlandıktan sonra kimlik doğrulaması, her iki gerçek modelin yüklenmesi ve
WAV akış benzetimi başarılı oldu. Token veya hesap bilgisi yazdırılmadı.

Araç iki gerçek modeli CPU'ya yükler;
WAV'ı bellekte mono 16 kHz'e çevirip beş saniyelik, yarım saniye kaydırılan
pencerelerle tek bir Diart pipeline'ında işleyecektir. Ses dosyası yazılmaz
ve sunucuya yüklenmez. Başlangıç ve son sesin kaybolmaması için sıfır dolgu
ve kayıt başlangıcına göre pencere zamanları kullanılır. Model ağırlıkları
Hugging Face önbelleğine indirilir. İki küme, geri dönen küme ve zaman sınırları
kontrol edilir; küme kimliğinin gerçek kişiyle eşleşmesi insan incelemesi
gerektirir. Yazılacak `processing_s` ve `rtf` değerleri dosya benzetiminin
işlem süresidir; canlı etiket gecikmesi veya ASR gecikmesi değildir.

### Tek küme sorununun teşhisi ve önce/sonra kontrolü

Ham Diart kimlikleri sayıldığında başlangıçtaki `speaker_count=1` doğruydu;
Diart'ın iç küme sayısı da 1'di. Sorun `max_speakers=2` ayarıyla ortaya çıktı:
segmentation-3.0 üç yerel kanal üretir. Diart 0.9.2 eşleyicisi dikdörtgen
3x2 atama matrisinde SciPy'nin döndürdüğü satır kimliklerini korumaz.
Örneğin yalnızca yerel kanal 2'nin global 0'a atanması gereken gerçek Diart
eşleyici testi 3x2'de `{}`, 3x3 ve 3x20'de `{2: 0}` döndürdü. Böylece
etiketlerin kaybolması kabul testi veya çıktı sayımından bağımsız üretildi.

Düzeltme: `max_speakers` resmî varsayılan 20 oldu. Model yüklendikten sonra
üst sınırın yerel kanal sayısından küçük olması erken hatayla reddedilir.
Bu bir üst sınırdır; iki küme oluşturulmasını zorlamaz. `delta_new=1.0`,
`tau_active=0.6`, `rho_update=0.3`, beş saniyelik pencere, 0.5 saniyelik
kaydırma ve 1.5 saniyelik yapılandırılmış gecikme korunur. Modeller değişmedi.

| delta_new | global üst sınır | Çıktı kümesi | Sonuç |
| --- | --- | --- | --- |
| 1.0 | 2 | 1 | Önce: geri dönüş yok; uyumsuz kanal kapasitesi |
| 0.5 | 2 | 2 | Güvenilmez: uyumsuz kapasite ve kısa geri dönüş parçası |
| 0.5 | 20 | 5 | Fazla küme; reddedildi |
| 0.7 | 20 | 3 | Fazla küme; reddedildi |
| 1.0 | 20 | 2 | Sonra: speaker0 → speaker1 → speaker0 görüldü |

Son satır varsayılan komutla da tekrarlandı. Kabul koşulu hâlâ tam iki
gerçek çıktı kümesi ve ilk kümenin geri dönüşüdür. Ek olarak örtüşen
aralıkların liste sırasından doğabilecek sahte A-B-A dizileri artık geri
dönüş sayılmaz; yalnızca tek konuşmacılı zaman parçaları değerlendirilir.
Ham kimlikler yeniden adlandırılmaz veya birleştirilmez.

Ses kontrolü: kaynak 48 kHz stereo, model girişi 16 kHz mono `float32`.
Mono RMS 0.11792, tepe 0.99269, kırpılan örnek oranı 0'dır. İki kaynak kanal
arasındaki en büyük fark yaklaşık 0.0000305'tir; ortalama kanal dönüşümünde
anlamlı faz iptali gözlenmedi. Kayıt süresi 37.54 saniye ve 85 pencere işlendi.

Kullanıcının dinleyerek doğruladığı seçili aralıklar:

- A: 5.20–7.80 saniye, `speaker0`.
- B: 9.70–10.65 saniye, `speaker1`.
- C: 11.20–12.45 saniye, `speaker0`.

Kullanıcı A ile C'nin aynı kişi, B'nin farklı kişi olduğunu onayladı.
Bu sınırlı kontrol bütün kaydın kusursuz etiketlendiğini veya farklı
kayıtlardaki genel doğruluğu kanıtlamaz. Kısa yanlış etiketler ve örtüşmeler
kalabilir; DER veya ayrı test kümesi ölçümü yapılmadı.

Güvenli ayrıntılı tanılama:

```powershell
.\.venv-diart\Scripts\python.exe -m turkce_altyazi.diart_probe --wav iki_kisi.wav --show-turns --trace-clustering --report data/diart-fixed.json
```

`data/` JSON raporları yalnızca ses ölçeği, zamanlar, ham küme kimlikleri,
geometrik uzaklıklar ve ayarları içerir; embedding vektörleri, token veya
konuşma metni içermez. `data/` ve kısa dinleme kopyalarının bulunduğu
`recordings/` Git dışındadır. Geometrik uzaklıklar güven puanı değildir.
Son benzetim 5.515 saniyede tamamlandı (RTF 0.147); bu dosya işlem süresidir,
canlı etiket gecikmesi değildir. `latency=1.5` ölçülmüş değil, yapılandırılmış
Diart gecikmesidir.

### Canlı kullanım ve süreç sınırı

Kurulumdan ve model erişimi ön testinden sonra proje kökünde:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi live --model small --diarize
```

İsteğe bağlı `--device 1` veya `--seconds 30` kullanılabilir. `--cpu-threads 4`
Whisper'ı, `--diart-threads 2` ayrı Diart sürecini sınırlar; bu değerler
başlangıçta açıkça gösterilir. Diart inter-op iş parçacığı sayısı 1'dir.
Bu ayarlar yalnızca canlı çalışma içindir; WAV/Community-1 ortamı değişmez.
Ana uygulama
mevcut `.venv` içindeki Whisper CPU/int8 hattını yeniden kullanır. Diart,
`.venv-diart\Scripts\python.exe` ile CPU üzerinde ayrı alt süreçte çalışır;
Community-1 yerine yukarıda doğrulanan segmentation/embedding modellerini
ve aynı yapılandırmayı kullanır. `max_speakers=20` kapasite sınırıdır;
20 kişinin bulunduğu veya iki kişinin garanti algılanacağı anlamına gelmez.
Ana ortamın bağımlılıkları değiştirilmez. İki süreç de ortak `get_hf_token`
yapılandırmasını kullanır: ortam değişkeni önceliklidir, yoksa proje kökündeki
`.env` okunur. Token iletişim mesajlarına veya loglara eklenmez.

Modeller hazır olduktan sonra ana süreç mikrofonu **bir kez** açar. 16 kHz,
mono, float32 ve en fazla 100 ms'lik aynı ses blokları Whisper kuyruğuna ve
Diart sürecine gönderilir. Alt süreç mikrofon açmaz. Ses dosyası yazılmaz.
Ses örneği 0 ortak oturum başlangıcıdır; bütün model zamanları örnek sayısı /
16000 ile hesaplanır. Konuşmacı kümeleri tek Diart pipeline'ında tutulur,
ilk gözlenme sırasıyla `Kişi 1`, `Kişi 2` olarak adlandırılır; her pencerede
yeniden başlatılmaz. Bunlar kimlik tanıma veya model güven puanı değildir.

### IPC v1: küçük ve sınırlı iletişim biçimi

stdin/stdout üzerinden her satır bir JSON mesajıdır (en fazla 128 KiB).
Ses örnekleri little-endian float32 PCM olarak base64 taşınır; ses için
sıkıştırma veya geçici dosya kullanılmaz. Temsili mesajlar:

```json
{"kind":"ready","version":1,"sample_rate":16000}
{"kind":"audio","seq":0,"start_sample":0,"frames":1600,"pcm":"<base64 PCM>"}
{"kind":"turns","covered_until":1.5,"turns":[[1.0,1.5,0]],"inference_s":0.08}
{"kind":"finish","end_sample":480000}
{"kind":"done","end_sample":480000}
{"kind":"error","code":"inference"}
```

`audio`/`finish` ana süreçten, diğer mesajlar Diart'tan gelir. Sıra numarası,
başlangıç örneği, blok boyutu, sonlu zamanlar ve kapsanan zamanın geriye
gitmemesi denetlenir. `covered_until`, işlenen çıktı zaman sınırıdır;
konuşma veya güven garantisi değildir. Model hataları yalnızca izin verilen
`model_load`, `protocol`, `inference` kodlarıyla taşınır; ham hata/traceback
ve alt süreç stderr'i terminale aktarılmaz. Ayrıntılı model teşhisi için
güvenli `diart_probe` ön testini kullanın.

Whisper ses kuyruğu ve Diart gönderim kuyruğu ayrı ayrı 300 blokla (30 saniye),
Diart sonuç kuyruğu 300 mesajla sınırlıdır. Tampon taşması, kuyruk dolması,
bozuk IPC veya alt süreç çökmesinde oturum görünür hatayla durur; ses kaybı
sessizce gizlenmez. Whisper kuyruğunda beş saniyeden fazla ses birikmesi
veya Diart'ın beş saniyeden fazla geride kalması terminalde bildirilir.
Etiket güncelleme geçmişi son 100 kesin satır
ve 120 saniyeyle sınırlıdır; zaman çizelgesinde 10.000 aralık sınırı vardır.
Bu sınırın aşılması da hatadır. Güncelleme süresi dolan belirsiz etiket
belirsiz kalır ve görünür bildirim üretilir.

### Geçici metin, etiket güncellemesi ve gecikme ölçümü

Konuşmacılı canlı akış ilk çıkarımı 2 saniyede, sonraki çıkarımları her
4 saniyelik yeni seste yapar. Pencereler en fazla 6 saniye, örtüşme 2
saniyedir; son iki saniyeyi geçici tutan metin mantığı korunur. Kalan kısa
son pencere yalnızca gerekli örtüşmeyi içerir. Bitişte yeni ses yoksa aynı
pencere yeniden çözülmez. Ses atlayarak son pencereye sıçrama yapılmaz.
Konuşmacısız `live` komutunun mevcut 2 saniyelik çıkarım aralığı korunur.
Kelime zamanları Diart aralıklarıyla
eşleştirilir; yeterli tek-konuşmacı örtüşmesi yoksa `Konuşmacı belirsiz`
gösterilir. Etiket sonradan gelirse aynı `#id` güncellenir, metin yeni kesin
satır olarak eklenmez. VT destekleyen VS Code terminalinde son sekiz satır
yerinde çizilir. Çıktı yönlendirilirse veya VT kullanılamazsa kimlikli JSON
olayları yazılır: `final` bir kez, `label_update` aynı kimlik için metni
tekrarlamadan yalnızca etiket ve ölçümleri taşır.

Üç ölçüm ayrı tutulur ve aynı oturum saatine dayanır:

- `Δilk`: satırdaki bütün mevcut kelimelerin ilk görüldüğü anların en geç
  olanı eksi son kelimenin ses bitişi. Tam satır hipotezinin hazır olmasını
  ölçer; ilk kelimenin tek başına görünmesiyle aynı ölçüm değildir.
- `Δkesin`: satırın metin olarak kesinleşme anı eksi son kelimenin bitişi.
- `Δkonuşmacı`: satırdaki bütün kelimeler güvenilir biçimde eşleştiğinde,
  gereken Diart sonuçlarının ana süreç tarafından alınma anlarının en geç
  olanı eksi son kelimenin bitişi. Henüz eşleşmeyen kelime varsa `bekliyor`.

JSON olayları `first_at`, `finalized_at`, `speaker_ready_at` ham oturum
zamanlarını da içerir. Negatif gecikmeler sıfıra kırpılır. Konuşmacı sonucu
ASR metninden önce hazır olabilir. Bu ölçümler donanım mikrofon gecikmesi
kalibrasyonu veya terminalin fiziksel çizim süresi değildir. Yapılandırılmış
Diart `latency=1.5` bunların yerine ölçülmüş sonuç olarak kullanılamaz.

Ctrl+C sırasında kalan geçici kelime sayısı açıkça bildirilir; bunlar zorla
kesinleştirilmez. Mikrofon ve alt süreç kapatılır. Süreli normal bitişte
Whisper'ın mevcut son pencere davranışı korunur, Diart son ses için sıfır
dolguyla boşaltılır; etiketleri bekleme süresi en fazla 20 saniyedir.

### Otomatik testler ve WAV akış ölçümleri

Ana ortamda 60 testin 59'u geçti; yalnızca Diart ortamına özgü gerçek
eşleyici testi atlandı. Diart ortamında IPC/ön test/eşleyici, altyazı ve
canlı oturum gruplarındaki 27 test geçti. Her iki ortamda `pip check` temiz.
Mevcut `transcribe ornek.wav` komutu gerçek Türkçe çıktı verdi.

İlk entegrasyonda 37.54 saniyelik `iki_kisi.wav`, tek mikrofon kaynağı yerine gerçek zaman
hızında beslenerek gerçek Whisper ve ayrı Diart süreciyle denendi. Kaynak
bir kez açıldı, iki kişi etiketi üretildi, 18 kesin satırın kimlikleri tekildi,
gecikmiş bir etiket güncellemesi görüldü ve kaynak/iş parçacıkları kapandı.
Yeni alt sürecin çıktısı ayrıca kullanıcının dinleyerek doğruladığı
A/B/C aralıklarında `Kişi 1 → Kişi 2 → Kişi 1` verdi; bütün konuşmacı
zamanları 0–37.54 saniye içinde kaldı.
Bu ilk, düzeltme öncesi koşudaki ortalama / en yüksek gecikmeler:

| Ölçüm | Ortalama | En yüksek | Kapsam |
| --- | --- | --- | --- |
| İlk tam satır hipotezi | 13.12 sn | 22.74 sn | 18 satır |
| Metnin kesinleşmesi | 14.98 sn | 22.74 sn | 18 satır |
| Bütün kelimelerin konuşmacısının hazır olması | 4.45 sn | 23.43 sn | 7 tam eşleşen satır |

Diğer 11 satırda en az bir kelime belirsiz kaldığından tam satır konuşmacı
gecikmesi hesaplanmadı; bunlar sıfır veya başarılı eşleşme sayılmadı.
CPU bu koşuda Whisper için gerçek zamana yetişmedi; bu değerler düşük
gecikme garantisi değildir. Daha uzun oturumda 30 saniyelik kuyruk dolarsa
oturum ses kaybını gizlemek yerine duracaktır. Sonuçlar fiziksel mikrofon
ölçümü değil, bu makinedeki dosyadan beslenen akış ölçümüdür.

### CPU darboğazı ve tekrarlanabilir uzun akış ölçümü

Eski planda her 2 saniyede son 6 saniye tekrar çözülüyordu: kararlı akışta
ses yaklaşık üç kez işleniyordu. Gerçek mikrofon testinde Whisper kuyruğu
dolarken Diart kuyruğu boştu. Aynı durum gerçek zaman hızında WAV ile de
üretildi: ortalama pencere işlemi 3.09 saniye, yeni iş aralığı 2 saniye;
82.1 saniyelik seste 30 saniyelik kuyruk doldu. AMD Ryzen AI 7 350 makinede
8 fiziksel / 16 mantıksal çekirdek var. İlk Whisper ayarı 4, PyTorch
intra/inter-op varsayılanları 8/8 idi. Eski pencere planı korunup yalnızca
Diart 2/1'e sınırlandığında, karşılaştırılabilir 6–36 saniye pencerelerinin
ortalama işlemi 3.15'ten 3.05 saniyeye indi. Bu küçük fark kaynak
çekişmesinin başlıca neden olduğunu kanıtlamaz; 2 saniyelik iş bütçesi
hâlâ aşılıyordu. Kuyruk büyütülmedi; yukarıdaki 4 saniyelik plan uygulandı.
Model varsayılanı `small`, `beam_size=5`, Türkçe ve kelime zamanları korunur.

Yeni plan gerçek modellerle, aynı WAV üç kez aralıksız gerçek zaman hızında
beslenerek ve modeller sırayla çalıştırılarak karşılaştırıldı:

| Plan / model | Yakalanan ses | Ortalama pencere işlemi | En büyük bekleyen ses | Sonuç |
| --- | --- | --- | --- | --- |
| Önce: 2 sn adım / small | 82.10 sn | 3.09 sn | 30.1 sn | Kuyruk doldu, durdu |
| Sonra: 4 sn adım / small | 112.62 sn | 3.10 sn | 3.3 sn | Tamamlandı |
| Sonra: 4 sn adım / base | 112.62 sn | 1.21 sn | 3.1 sn | Tamamlandı |

Yeni iki koşu da 29 pencere ve 28 kesin altyazı üretti; kaynak bir kez açılıp
kapandı, alt süreç kapandı. Son pencerenin ses bitişine göre gecikmesi
`small` için 4.30, `base` için 3.12 saniyeydi. Son kısmi pencere de ölçüme
dahildir. Tam kesin satırların ortalama metin gecikmesi sırasıyla 5.36 ve
3.44 saniye oldu; bu, yukarıda tanımlanan tam satır ölçümüdür.

| Ses dilimi | small ortalama bekleyen ses | base ortalama bekleyen ses |
| --- | --- | --- |
| 0–30 sn | 1.07 sn | 0.13 sn |
| 30–60 sn | 1.13 sn | 0.14 sn |
| 60–90 sn | 1.22 sn | 0.27 sn |
| 90–112.62 sn | 1.20 sn | 0.16 sn |

Bu süre boyunca artan kuyruk eğilimi görülmedi; geçici yükselmeler geri indi.
`small` toplam işlenen ses / kaynak ses oranı 1.50 oldu; eski kararlı 6/2
planının yaklaşık 3 kat tekrar yükü azaltıldı. Kuyruk ölçümü 200 ms aralıkla
kaynak tarafından üretilen eksi işlemciye alınan örneklerdir; teslim halindeki
en fazla 100 ms blok da dahil olabilir. Bu yüzden hata koşusunda 30.1 sn
görülmesi, üretim kuyruğunun 300 blok sınırının büyütüldüğü anlamına gelmez.

Terminal artık son Whisper pencere işlem süresini, yeni ses miktarını,
pencere boyutunu, bekleyen sesi ve ayrı Diart gecikme/kuyruğunu gösterir.
Pencere işlem süresi ses ön işleme, VAD ve kelime zamanlarını da içerir;
yalnızca `transcribe()` çağrısı değil, tembel segment iterator'ının tamamen
tüketilmesi ölçülür. Kuyruk dolması Whisper yetişememe hatası olarak
bildirilir; mikrofon açılamadı mesajıyla karıştırılmaz.

Mikrofon açmadan aynı üretim yolunda üç WAV tekrarı (112.62 saniye) için:

```powershell
.\.venv\Scripts\python.exe scripts/benchmark_live.py --model small --repeats 3 --report data/perf-small.json
.\.venv\Scripts\python.exe scripts/benchmark_live.py --model base --repeats 3 --report data/perf-base.json
```

Bu iki komutu eşzamanlı değil, sırayla çalıştırın. Araç tek ses kaynağını
gerçek zaman hızında besler; gerçek Whisper ve Diart süreçlerini çalıştırır.
JSON raporu pencere süreleri, zamanla kuyruk büyüklüğü, 30 saniyelik
dilimlerin ortalama/en yüksek kuyruğu ve yerel transkripsiyon metnini içerir.
`data/` Git dışındadır; raporda token veya ses örnekleri bulunmaz. Model
önbellekte değilse ilk kullanımda indirilir. `--legacy-schedule` eski 6/2
planını, `--cpu-threads` ve `--diart-threads` açık iş parçacığı ayarlarını
karşılaştırmak içindir. Araç üretim varsayılanlarını kalıcı olarak değiştirmez.

`base` daha düşük kapasiteli bir hız alternatifidir; varsayılan otomatik
değiştirilmez. Bu kaydın insan tarafından hazırlanmış tam referans metni
olmadığından WER/doğruluk farkı ölçülmüş sayılmaz. Hızlı olması Türkçe özel
isimleri ve bütün kelimeleri aynı doğrulukla tanıdığını göstermez.
Örneğin aynı başlangıçta `small` “Merhaba nasılsın?”, `base` “Merhaba
hassasın” üretti; iki hipotez eşdeğer değildir. Yerel JSON raporlarındaki
metinler kayıtla dinlenerek karşılaştırılabilir. Bu gözlem tek başına
genel doğruluk puanı değildir. Uzun
tekrarlı dosya testi de yeni konuşmalarla saatlerce kararlılık garantisi
değildir; fiziksel mikrofonla en az 3–5 dakika sürekli konuşma ve kuyruk
eğilimi ayrıca kontrol edilmelidir.

İş parçacığı ayarlarının kaynakları:
[CTranslate2 CPU performans önerileri](https://opennmt.net/CTranslate2/performance.html),
[PyTorch intra-op](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html),
[PyTorch inter-op](https://docs.pytorch.org/docs/stable/generated/torch.set_num_interop_threads.html).

Otomatik testler tek mikrofon alımını, ASR çıkarımı sırasında alımın
devam etmesini, aynı örneklerin aktarılmasını, sınırlı kuyrukları, bozuk IPC
ve süreç hatalarını, gecikmiş etiketin aynı kimliği güncellemesini,
belirsiz/örtüşen konuşmayı ve Ctrl+C/kaynak temizliğini kapsar.

### Fiziksel mikrofon: kullanıcı tarafından bildirilen gözlemler

Bu bölüm otomatik WAV raporu değil, kullanıcının kendi mikrofon denemelerine
ilişkin bildirimidir. Önceki pencere planında bildirilen değerler:

| Kullanıcı bildirimi | Değer / sonuç |
| --- | --- |
| Whisper bekleyen ses | Yaklaşık 28 saniyeye çıktı |
| Diart gecikme göstergesi | 1.5 saniye |
| Diart ses kuyruğu | 0/300 |
| Metin gecikmeleri | 30–41 saniyeye ulaştı |
| Oturumun bitişi | Whisper'ın 30 saniyelik kuyruğu dolunca durdu |

Bu değerler düzeltme öncesi fiziksel mikrofon testine aittir. Diart'ın
1.5 saniyelik göstergesi, ayrı ölçülmüş uçtan uca konuşmacı etiketi gecikmesi
olarak yorumlanmaz. Sonraki 112.62 saniyelik WAV karşılaştırmasının sayıları
bu fiziksel mikrofon ölçümlerinin yerine geçmez.

Son fiziksel mikrofon denemesi için kullanıcı şunları bildirdi:

- Kişiler genel olarak doğru ayrıldı.
- Bazı bölümler `Konuşmacı belirsiz` kaldı.
- Ctrl+C ile mikrofon ve Diart süreci serbest bırakıldı.

Son deneme için model adı, oturum süresi ve yeni sayısal gecikme/kuyruk
değerleri paylaşılmadı. Bu nedenle düzeltme sonrası fiziksel mikrofonda
gecikmenin birikmediği veya belirli bir gecikmeye indiği doğrulanmış sayılmaz.
İlk kişinin dönüşü, sessizlik/kısa duraklama, geciken etiketin aynı satırda
güncellenmesi, Windows terminalinin yerinde çizimi ve Ctrl+C sonrasında
yeniden başlatma için ayrı sonuç bildirilmedi; bunlar gözleme dayanarak
başarılı sayılmadı.

Bu kullanıcı gözlemleri konuşmacı doğruluğu yüzdesi, DER/WER veya farklı
ortamlarda genel başarı iddiası oluşturmaz. Belirsiz kalan bölümler doğru
eşleşme olarak sayılmaz.
Tek WAV'daki başarı genel konuşmacı doğruluğu kanıtı değildir. Gürültü,
çok kısa sözler, eşzamanlı konuşma ve CPU yükü hatalı/belirsiz etiketlere
ve gecikmeye yol açabilir. Oturumlar arasında kişi kimliği korunmaz.

Resmî kaynaklar:
[Diart bağımlılıkları](https://github.com/juanmc2005/diart/blob/main/requirements.txt),
[PyPI Diart 0.9.2](https://pypi.org/project/diart/0.9.2/),
[Diart modelleri ve özel yükleyiciler](https://github.com/juanmc2005/diart#-models),
[Diart yükleyici kodu](https://github.com/juanmc2005/diart/blob/main/src/diart/models.py),
[Diart atama eşleyicisi](https://github.com/juanmc2005/diart/blob/main/src/diart/mapping.py),
[kümeleme eşikleri](https://github.com/juanmc2005/diart/blob/main/src/diart/blocks/clustering.py),
[pyannote.audio 4.2.0 bağımlılıkları](https://github.com/pyannote/pyannote-audio/blob/4.2.0/pyproject.toml).

Python adayı için kaynaklar:
[NumPy 1.26 Python desteği](https://numpy.org/doc/1.26/release/1.26.0-notes.html),
[Windows Python install manager](https://docs.python.org/3/using/windows.html).

Resmî kaynaklar: [pyannote.audio](https://github.com/pyannote/pyannote-audio),
[bellekten ses girişi](https://github.com/pyannote/pyannote-audio/blob/main/src/pyannote/audio/core/io.py),
[PyTorch kurulumu](https://pytorch.org/get-started/locally/),
[TorchCodec uyumluluğu](https://github.com/pytorch/torchcodec#compatibility-with-torch-versions).

## Aşama 06: kamera, yüz ve ağız bölgesi takibi

Başlangıçta çalışma ağacı temizdi. `main`, Aşama 05'in `a95e558` commit'ini
`bb8ae38` birleştirmesiyle içeriyordu. Çalışma dalı:
`feature/camera-face-tracking`. Bu aşama yalnızca bağımsız kamera kontrolüdür.
Aktif konuşmacı, TalkNet, dudaktan kelime tanıma ve altyazıları yüzlerle
eşleştirme uygulanmaz; kamera mikrofon açmaz ve Diart başlatmaz.

### Uyumluluk ve kurulum

MediaPipe'ın güncel Tasks API'si ve `FaceLandmarker` VIDEO modu kullanılır;
eski `mp.solutions.face_mesh` API'sine bağımlılık yoktur. Resmî Python
kurulum belgesi 3.9–3.14 desteği bildirir. Bu makinede aşağıdaki sürümlerle
gerçek import, CPU model yükleme ve bellekte kare çıkarımı doğrulandı:

| Bileşen | Ana `.venv` içinde doğrulanan sürüm |
| --- | --- |
| Python | 3.14.0, Windows x64 |
| MediaPipe | 1.5.0 |
| opencv-contrib-python | 5.1.0.95 (`cv2` 5.1.0, WIN32UI) |
| NumPy | 2.5.4, mevcut sürüm korundu |
| Pillow | 13.0.0, Türkçe etiket çizimi |

Kurulum önce mevcut NumPy sabit tutularak dry-run ile kontrol edildi.
Yalnızca MediaPipe, opencv-contrib-python ve absl-py eklendi; mevcut ses
paketleri değiştirilmedi. MediaPipe zaten opencv-contrib-python ister;
aynı `cv2` alanını paylaşan opencv-python veya headless çeşidini ayrıca
kurmayın. GUI için masaüstü paketi gerekir. `.venv-diart` değiştirilmez;
kamera bağımlılıklarını bu NumPy 1 ortamına kurmayın.

Proje kökünde PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[camera]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m turkce_altyazi camera-check
```

Başka kamera seçmek için:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi camera-check --camera 1
```

`--camera` sıfır veya pozitif tam sayı olmalıdır; varsayılan 0'dır. Kamera
açılamazsa numarayı, Windows **Gizlilik ve güvenlik > Kamera** izinlerini
ve kamerayı kullanan Teams/Zoom gibi uygulamaları kontrol edin. Okuma hatası
ayrı mesajla bildirilir. `q`, pencerenin kapatma düğmesi veya Ctrl+C oturumu
sonlandırır; kamera, Face Landmarker ve OpenCV pencereleri bırakılır.

### Model ve veri

İlk kullanımda resmî Google sunucusundan Face Landmarker float16/v1 modeli
`models/face_landmarker.task` yoluna indirilir (3.758.596 bayt). İlk indirme
internet ve klasöre yazma izni gerektirir; sonraki kullanım yerel modelle
çalışır. HF_TOKEN gerekmez; mevcut ses token yapılandırması değiştirilmez.
Model SHA-256 özeti:

```text
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
```

İndirme boyutu/özeti doğrulanmadan dosya yerleştirilmez. Mevcut dosyanın özeti
uyuşmuyorsa hata verilir ve dosya otomatik değiştirilmez. Model bozuksa,
yalnızca bu dosyayı inceleyip kaldırdıktan sonra komutu yeniden çalıştırarak
resmî kopyayı indirebilirsiniz; sanal ortamları silmek gerekmez.
MediaPipe'ın yerel dosya açması Türkçe Windows yollarında hata verdiği için
model Python üzerinden okunup `model_asset_buffer` ile bellekte yüklenir.

Oturum içinde kadrajdan dönen kişiyi yalnızca kutu konumuyla eşleştirmemek
için OpenCV Zoo'nun YuNet ve SFace modelleri de kullanılır. İlk çalıştırmada
aşağıdaki herkese açık ağırlıklar resmî OpenCV deposundan indirilir; SHA-256
doğrulandıktan sonra `models/` altında tutulur. Mevcut OpenCV paketi yeterlidir;
yeni Python ortamı veya ek paket gerekmez. Türkçe Windows yolları için bu
modeller de bellekteki ONNX tamponuyla yüklenir.

| Model | Boyut | SHA-256 |
| --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | 232.589 bayt | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face_recognition_sface_2021dec.onnx` | 38.696.353 bayt | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

Kareler, kırpılmış yüzler, SFace özellikleri ve koordinat geçmişi diske
yazılmaz veya sunucuya gönderilmez. Yalnızca model indirme ağ erişimi yapar.
Kimlik şablonları yalnızca oturumun RAM belleğinde tutulur; q, pencere kapatma,
Ctrl+C ve hata yollarında galeri/adayı oluşturan vektörler sıfırlanır, izler
ve bağlar temizlenir, model nesneleri bırakılır. Komut yeni oturumda önceki
kişileri hatırlamaz. Herkese açık model ağırlıkları yüz şablonlarından ayrıdır;
`models/`, `*.task`, `*.onnx` ile Git dışındadır. `.env`, ses kayıtları ve
sanal ortam dışlama kuralları korunur.

### Tespit ve takip ayrı işlemlerdir

Face Landmarker CPU üzerinde en fazla dört yüz için işaret noktaları üretir;
dört bir kapasite sınırıdır, her yüzün bulunacağı anlamına gelmez. Yüz kutusu
işaret noktalarının sınırlarından, ağız bölgesi resmî 40 dudak noktasından
elde edilir. Üstte **Görünen yüz: N** o karedeki tespit sayısını gösterir;
bu sayı en son verilen kişi kimliği veya bellekteki kişi sayısı değildir.
Örneğin yalnızca `Takip ID 6` görünüyorsa yüz sayısı yine **1** olur.
Kimlik belirlenince `Takip ID 1`, `Takip ID 2` etiketleri gösterilir; bunlar
gerçek isim veya Diart konuşmacı numaralarıyla bağlantılı değildir. Görüntü
aynalanmaz; koordinatlar ham kareye aittir.

İlk fiziksel denemede kullanıcı tek başına başını çevirip geri baktığında
etiketin `Yüz 6`'ya kadar çıktığını bildirdi. Eski kod bir saniyelik geometrik
izi kişi kimliği gibi gösteriyor ve dönüşte yeni numara üretiyordu. Düzeltme
yalnızca zaman aşımını uzatmaz; iki ayrı yaşam döngüsü kullanır:

| Katman / durum | Kural |
| --- | --- |
| Geometrik iz | Hareket, kutu örtüşmesi ve boyuttan kısa iz oluşturulur. Bir saniyede sona erebilir; numarası kullanıcıya kişi kimliği olarak verilmez. |
| Aktif kişi kimliği | Bu karede görsel eşleşmesi doğrulanan kişi. Aynı kimlik aynı karede iki yüze verilmez. |
| Kısa kayıp kimlik | Son doğrulanmış gözlemden beri iki saniyeden az geçti; kimlik bellekte korunur. |
| Oturumda yeniden eşleştirilebilir kimlik | İki saniye veya daha uzun kayıp; geometriden bağımsız olarak görsel şablonla geri alınabilir. Oturum bitene kadar saklanır. |

Geometrik eşleşmede maliyet `0.65 * normalize merkez uzaklığı + 0.35 *
(1 - IoU)`; alan oranı 0.2–5, uzaklık önceki yüz boyutunun en fazla 1.5
katı, maliyet en fazla 0.9'dur. İki yönde en iyi eşleşme ve ikinci adaydan
en az 0.12 fark aranır. Hareket tahmini en fazla 0.25 saniyeye uzatılır;
baş çevirmenin son hızını uzun süre ileri taşımaz. Bu geometri kişi tanımaz.

### Oturum içi görsel yeniden eşleştirme ve belirsizlik

YuNet beş yüz hizalama noktasını bulur; MediaPipe yüzüyle tekil örtüşmesi
varsa SFace için hizalanmış yüz oluşturulur. YuNet skoru en az 0.9, kutu
kenarı en az 64 piksel olmalı; kırpılmış, aşırı açılı, neredeyse tamamen
siyah/beyaz, kontrastsız veya bulanık örnekler kimlik kanıtı olarak kullanılmaz. Özellikler normalize
edilmiş 128 bileşenli vektörlerdir. En fazla 32 kişi ve kişi başına üç
başlangıç şablonu tutulur; geometrik eşleşme şablonları güncellemez.

- Yeni kimlik ve kayıptan dönüş için en az üç tutarlı kaliteli gözlem ve
  en az 250 ms gözlem aralığı gerekir. Özellikler arasında 750 ms'den uzun
  ara olursa doğrulama yeniden başlar. Kayıptan dönüş doğrulaması kimlik
  adayına bağlıdır; geometrik iz silinse veya konum değişse de ilerleyebilir.
- Eski kimliğe dönüşte iki en yakın şablonun ortalama kosinüs benzerliği en
  az 0.65, sonraki kişi adayından ve aynı kişiye aday diğer yüzden fark en
  az 0.15 olmalıdır. Görsel kanıt açık olduğunda geometrik belirsizliği
  çözebilir. Bu sayılar model olasılığı veya güven yüzdesi değildir.
- Mevcut herkese benzerlik 0.35'in altındaysa yeni kişi doğrulaması yapılır.
  0.35–0.65 arası veya yakın adaylar varsa yeni numara da zorlanmaz;
  `Kimlik belirsiz` / `Kimlik bekliyor` gösterilir. Kapasite dolarsa yeni
  kişi belirsiz kalır; eski şablonlar sessizce silinmez.
- Kesintisiz geometrik devamlılıkta, son görsel doğrulamadan itibaren en
  fazla bir saniye `Kimlik bekliyor (önceki ID N)` ipucu verilebilir.
  **Bu bir atanmış kimlik değildir:** sonuçtaki `track_id=None`, yalnızca
  `candidate_id=N` olur. Tespit kaybından sonra geometriyle eski kimlik
  otomatik verilmez. Farklı veya düşük kaliteli yüz aynı konuma geldiğinde
  önceki kişinin kimliğini sessizce devralmaz.

Baş tamamen çevrildiğinde yüz bulunmayabilir veya özellik kullanılamayabilir;
o karede yüz sayısı 0 ya da kimlik bekliyor olabilir. Bellekteki kimlik
silinmez; yüz tekrar yeterli kalitede görünür ve eşleşirse eski kimliği alır.
Kötü ışık, gözlük, çok küçük yüz, tam profil, benzer yüzler ve fotoğraf/video
ile yanıltma hâlâ yanlış kabul veya belirsizlik üretebilir. Canlılık kontrolü
yoktur. Genel kimlik doğruluğu, her dönüşte aynı numara veya farklı herkesi
kusursuz ayırma garantisi verilmez. OpenCV örneğindeki 0.363 LFW eşiği bu
kameranın kalibre edilmiş eşiği değildir; uygulamanın daha temkinli eşikleri
de ayrı bir doğruluk test kümesiyle kalibre edilmiş sayılmaz.

### Zamanlar ve küçük sonuç yapısı

Her başarılı kamera okumasından hemen sonra `time.monotonic_ns()` alınır.
`FrameTracks` yalnızca son kare için bellekte tutulur:

```text
frame_index: oturum içi artan kare numarası
captured_at_ns: monoton saat üzerinde mutlak kare teslim zamanı
faces: (track_id veya None, detection.box, detection.mouth, state)
missing_ids: kısa süreli kayıp izler
dormant_ids: oturum belleğinde görsel yeniden eşleştirme bekleyen kimlikler
visible_count: len(faces), kişi kimliği sayacı değil
expired_ids: eski sonuç yapısıyla uyumluluk alanı; kişi katmanında boş
```

Kutu `(x1,y1,x2,y2)`, ağız noktaları `(x,y)` ve bütün koordinatlar 0–1
aralığındadır. Durumlar `new`, `tracked`, `reacquired`, `pending`, `ambiguous`,
`coasting`. `candidate_id` yalnızca doğrulanmamış geometrik ipucudur. Sonuç
yapısına yüz özellikleri eklenmez ve komut bitişte sonuç/geçmiş döndürmez.
Önizlemede oturum başlangıcına göre süre de yazılır. MediaPipe için ayrıca
artan tam milisaniye üretilir; iki kare aynı milisaniyeye denk gelirse yalnızca
MediaPipe girdisi 1 artırılır. Asıl nanosaniye damgası sonuçta korunur.
Bu, kamera sensörünün pozlama zamanı değildir; sürücü tamponu/okuma gecikmesi
kalibre edilmedi. Sonraki ses-görüntü çalışması bunu donanım eşzamanlaması
varmış gibi yorumlamamalıdır. Senkron okuma/çıkarım döngüsü ve yalnızca son
kare sonucu kullanılır; sınırsız kare veya takip geçmişi kuyruğu yoktur.

### Doğrulananlar ve fiziksel kamera kabulü

Ana ortamda 102 testin 101'i geçti; yalnızca Diart ortamına özgü test atlandı.
Ayrı Diart ortamındaki 27 ses/IPC regresyon testi geçti. Her iki ortamda
`pip check` temiz; mevcut `transcribe ornek.wav` gerçek Türkçe çıktı verdi.
Kamera CLI yardım ve negatif cihaz numarası kontrolü de doğrulandı.

MediaPipe tespit kontrolünde gerçek CPU modeli boş karede sıfır yüz,
resmî örnek portrede bir yüz ve portrenin iki kopyasında iki yüz üretti.
Bu yalnızca tespit/çizim kontrolüdür; aynı portrenin kopyaları iki farklı
kişi kimliğini doğrulamaz.

Yeni YuNet/SFace/MediaPipe hattı iki farklı resmî örnek portreyle bellekte
denendi: ilk kimlik, beş saniyelik ara sonrası aynı kimliğe dönüş, aynı
konuma farklı kişinin gelişi ve iki portrenin konum değiştirmesi geçti.
İki kişinin ID'leri sırasıyla 1/2 ve yer değiştirince 2/1 oldu. Test sonunda
oturum galerisi temizlendi. Örnek baş ölçekleri testte eşitlendi; resim
yerleştirme/aydınlık değişikliği fiziksel üç boyutlu baş çevirme değildir.
Hiçbir örnek görüntü, kırpım, vektör veya rapor dosyası yazılmadı.

Tekrarlanabilir gerçek model kontrolü (örnek portreleri internetten belleğe alır):

```powershell
.\.venv\Scripts\python.exe scripts/check_camera_identity.py
```

Otomatik testler geometrik iz ile kişi kimliğini ayrı kontrol eder: tespit
sırası değişimi, iki kişinin konum değişimi, baş çevirmede özellik kaybı,
altı uzun çıkış/dönüşte aynı kimliği geri alma, aynı konuma farklı kişinin
gelişi, düşük kaliteli yüze eski kimliğin verilmemesi ve yakın adayların
belirsiz kalması. Yeni kimlik için çoklu gözlem, sınırlı galeri, görünür yüz
sayısının ID'den ayrı olması ve kapanışta vektörlerin sıfırlanması da sınanır.
Sahte kamera/pencere ile kamera açılamaması, okuma/çıkarım hatası, q,
pencereyi kapatma, Ctrl+C ve tekrar oturum açıldığında kaynak temizliği
denetlendi. Model özeti ve hatalı indirme kontrolleri de test edildi.

**Bu düzeltmenin fiziksel baş çevirme ve iki kişi kabulü henüz yapılmadı.**
Önceki fiziksel denemedeki gereksiz ID artışı yukarıda kaydedildi; yazılım
ve örnek portre sonuçları yeni donanım testi yerine geçmez. Kullanıcının komutu:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi camera-check --camera 0
```

1. Tek kişi başını birkaç kez çevirip geri baksın. Özellik yetersizken
   kimlik bekleyebilir; tekrar net görünüşte eski kimlik geri geliyor mu?
   Yalnızca bir yüz tespit ediliyorsa sayaç 1 kalıyor mu?
2. Kısa tespit kaybı ve birkaç saniyelik kadrajdan çıkış/dönüşü deneyin.
   Kaliteli görsel eşleşmede eski kimlik geri geliyor mu; belirsizlikte
   yeni numara veya zorlanmış eşleşme yerine bekleme görülüyor mu?
3. Önceki kişi çıktıktan sonra farklı kişi aynı konuma gelsin. Eski kimlik
   otomatik verilmeden yeni kişi doğrulaması veya belirsizlik görülüyor mu?
4. İki kişi aynı anda hafifçe hareket edip konum değiştirsin; kimlikler
   görsel kanıtla korunuyor mu, kararsız eşleşme belirsiz kalıyor mu?
5. q, pencere kapatma ve Ctrl+C sonrasında kamera tekrar kullanılabiliyor
   mu; yeni oturum önceki kimlik galerisini hatırlamadan başlıyor mu?

### Kimlik beklemesi için görüntüsüz tanılama

Tek yüz/ağız tespiti, kimlik özelliğinin üretildiğini veya çoklu gözlemin
tamamlandığını göstermez. Kimlik bekliyorsa aynı akışta ölçüm yapın:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi camera-check --camera 0 --diagnostics
```

Terminale saniyede en fazla bir `[kamera-tani]` JSON satırı, kapanışta da
kalan özet yazılır. Normal komutun kalite/kimlik eşikleri tanılama açılınca
değişmez. Satırlarda kare/gözlem sayısı, görüntü boyutu, kare aralığı,
okuma/MediaPipe/özellik/kimlik işlem süreleri ve aşağıdaki koşullar bulunur.
Görüntü, koordinat dizileri, hizalanmış yüz veya özellik vektörleri
yazılmaz. Çıktı yalnızca izin verilen koşul adları ve sayısal ölçülerdir;
uygulama dosyaya rapor kaydetmez. Son ölçüm ve sayaçlar kapanışta temizlenir.

| Aşama / neden | İncelenecek alanlar |
| --- | --- |
| `no_yunet_face` | MediaPipe yüz buldu ama YuNet hizalama yüzü bulamadı; `yunet_faces` |
| `association_iou_low` / `association_ambiguous` | `best_iou`, `iou_min`, aday farkı |
| `face_too_small`, `clipped_face`, açı koşulları | `min_side_px`, `eye_width_px`, `eye_tilt`, `nose_ratio`, `mouth_ratio` ve gerekli sınırlar |
| `exposure_clipped` | `black_fraction` / `white_fraction` en az 0.95; piksellerin neredeyse tümü 0–4 veya 251–255 aralığında |
| `contrast_low` | `p95-p05` gri seviye aralığı 8'den az |
| `sharpness_low` | Hizalanmış gri yüzün Laplacian varyansı `sharpness`, gereken `sharpness_min=60` |
| `feature_ready` | Özellik üretildi; bundan sonra kimlik doğrulaması incelenir |
| `enrollment_confirming` / `reid_confirming` | `hits` / `required_hits`, `span_ms` / `required_span_ms` |
| `reset=feature_changed` | Ardışık özelliğin `stability` değeri gereken 0.75'in altında |
| `reset=gap_exceeded` | Gözlemler arası süre `confirmation_gap_ms`, 750 ms sınırını aştı |
| `motion_track_expired` | Geometrik iz sona erdi, yeni kişi doğrulamasının eski geçici gözlemleri atıldı |
| `gallery_uncertain` / `gallery_full` | Aday benzerlik/fark koşulu veya 32 kişilik kapasite |

`reasons` aralıktaki tüm koşul sayımlarını, `faces` son karenin ölçülerini
gösterir. `discarded_confirmations`, `discard_reason` ve `discarded_gap_ms`
önceki gözlemlerin neden sıfırlandığını açıklar. Bir anlık başarılı kare,
aralıktaki tekrar eden retleri veya sıfırlamaları gizlemez.

Kullanıcının düz bakmasına rağmen 20 saniyeden uzun beklediği fiziksel
denemede kök neden tanılamayla belirlendi: 24/24 kare
`brightness_out_of_range` nedeniyle reddedildi. Ortalama parlaklık yaklaşık
30.1 iken eski sabit alt sınır 40'tı. YuNet skoru 0.935, IoU 0.829–0.839,
yüz boyutu yaklaşık 156 piksel, keskinlik 68.4–68.7 ve kare aralığı yaklaşık
46–78 ms idi. Boyut/açı/keskinlik koşulları geçiyordu; galeri boştu ve
özellik kimlik aşamasına hiç ulaşmıyordu. Çoklu gözlem veya CPU yetişememe
bu paylaşılan kayıttaki engel değildi.

Düzeltmede 40 sınırı rastgele düşürülmedi: ortalama parlaklık yalnızca
bilgilendirme ölçüsüdür. Yüz/arka plan içeriğinden etkilenen bu ortalama
yerine doygun piksel oranı ve yüzde 5–95 kontrast aralığı ölçülür. Neredeyse
boş/doygun/kontrastsız görüntü reddedilir; mevcut keskinlik, model güven,
eşleşme ve çoklu gözlem koşulları korunur. SFace girdisine histogram veya
parlaklık dönüşümü uygulanmaz. Ortalama 30 ve yeterli yapısı olan sentetik
gri örnek, siyah/beyaz/düz örneklerin reddi ve gerçek iki portre kimlik
regresyonu geçti. Kullanıcı düzeltme sonrasında fiziksel kamerada
`Takip ID 1` oluştuğunu bildirdi; bu bekleme sorununun giderildiği sınırlı
olarak doğrulandı. Ek tanılama satırı istenmedi. Yeni parlaklık/kontrast
ölçüleri paylaşılmadı; baş çevirme, uzun çıkış/dönüş veya iki kişi kabulü
bu bildirimle doğrulanmış sayılmaz. Bu ölçütler farklı kameralar için genel
doğruluk garantisi değildir.

Donanımda denenmeyen davranışlar başarılı sayılmaz; genel takip doğruluğu
veya ölçülmüş bir doğruluk yüzdesi iddia edilmez.

Resmî kaynaklar:
[MediaPipe Python desteği](https://developers.google.com/edge/mediapipe/solutions/setup_python),
[Face Landmarker Python/VIDEO API](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python),
[resmî model indirme örneği](https://github.com/google-ai-edge/mediapipe-samples/blob/main/examples/face_landmarker/android/app/download_tasks.gradle),
[OpenCV kamera okuma ve kapatma](https://opencv.org/reading-and-writing-videos-using-opencv/),
[tek OpenCV paketi kullanımı](https://pypi.org/project/opencv-python/),
[OpenCV YuNet/SFace hizalama ve özellik API'si](https://docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html),
[OpenCV Zoo SFace modeli ve lisansı](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface).

## Aşama 07: kayıtta aktif konuşmacı kontrolü

`main`, Aşama 06'nın `0cbebf4` commit'ini `ad7fe9f` birleştirmesiyle
içeriyordu; temiz çalışma ağacından `feature/active-speaker-detection`
dalı açıldı. Mevcut `.venv` Python 3.14/CPU ortamı korundu; yalnızca
`python_speech_features==0.6` eklendi. `.venv-diart` değiştirilmedi.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[camera,active-speaker]"
.\.venv\Scripts\python.exe -m turkce_altyazi active-speaker-check "iki_kisi.mp4"
```

Önizlemeye dosyanın sesini de eklemek ve sayısal raporu saklamak için:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi active-speaker-check "iki_kisi.mp4" --play-audio --report data/active-speaker.json
```

Bu dosyada gerçek modelle hesaplanan mevcut raporu, tekrar model çıkarımı
yapmadan sesli incelemek için:

```powershell
.\.venv\Scripts\python.exe -m turkce_altyazi active-speaker-check "iki_kisi.mp4" --review data/stage07-talknet.json --play-audio
```

`--review` yalnızca elinizdeki rapor dosyası varsa çalışır; rapor ve model
ağırlıkları Git'te bulunmaz. Video SHA-256 değeri ve model sürümü uyuşmalıdır.
Yeni bir kopyada önce `--report` ile rapor üretin. `--start 6.24 --seconds 1`
dosya zamanında kısa bölüm seçer. `--no-preview` pencere açmadan özet/rapor
üretir. Bir çağrıda en fazla 300 saniye işlenir; uzun kayıt için açıkça bölüm
seçilir. Önizleme q, pencere kapatma veya Ctrl+C ile kapanır. Ses çalmak için
yalnızca dosya ses çıkışı açılır; mikrofon açılmaz. Kaynaklar ve RAM'deki
kimlik şablonları/kırpmalar bırakılır; ham ses/kare/kırpma dosyası üretilmez.

Sonuçlar `Konuşuyor`, `Konuşmuyor`, `Belirsiz` durumlarıdır. Skorlar
kalibre edilmiş olasılık değildir. Birini seçmek için yüzler arasında
argmax yapılmaz; aynı anda birden fazla veya hiçbir konuşan yüz olabilir.
Sessizlik, kimlik belirsizliği ve eksik veri belirsiz bırakılır.

Gerçek `iki_kisi.mp4` kontrolü: 34.549812 saniye, 864 örnek kare, yedi güvenilir
iz bölümü. Toplam 195.62 saniye, TalkNet çıkarımı 81.92 saniye, RTF 5.66;
bu bir dosya işleme ölçümüdür, canlı sistem gecikmesi değildir. 724 karede
iki kabul edilmiş takip kimliği birlikte vardı; bu bir doğruluk oranı değildir.
Kullanıcı önizlemenin genel olarak doğru göründüğünü bildirdi. Kesin A–B–A,
sessizlik ve kapanış/yeniden açma sonuçları ayrı ayrı onaylanmadı.

Model commit'i, ağırlık özeti/lisans bilgisi, 25 FPS/16 kHz/MFCC/kırpma
ayrıntıları, ses başlangıç ofseti, test ve eksik doğrulamalar için
[Aşama 07 ayrıntıları](docs/stage07-active-speaker.md) belgesine bakın.
