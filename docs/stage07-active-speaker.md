# Aşama 07 — kayıtta aktif konuşmacı kontrolü

Kapsam: yerel sesli videoda yüz izlerine TalkNet skorları ve zaman aralıkları
eklemek. Canlı mikrofon, altyazı-yüz eşleştirmesi ve Aşama 08 uygulanmadı.

## Model, sürüm ve kullanım koşulları

- Resmî kaynak: https://github.com/TaoRuijie/TalkNet-ASD
- Sabit commit: `6d6821479af485e251c4991487e40573b42181b4`.
- Model: yazarın ham videolar için sunduğu `pretrain_TalkSet.model`.
- Resmî demo indirme kimliği: `1AbN9fCf9IexMxEKXLQY2KYBlb-IhSEea`.
- Ağırlık: 63.227.827 bayt; SHA-256
  `d985ddd07dca08864a28337726f5b7d91b6426bebc7327f0e9b21cf9ff1cc937`.
- Kaynak kod MIT; telif ve lisans metni `_talknet/LICENSE.md` içinde korunur.
  Yalnızca çıkarım için gereken dört model modülü ve kayıp başlıkları alınır;
  üç import paket içine göreli olacak şekilde değiştirilmiş, satır sonu
  boşlukları temizlenmiştir; model işlemleri değiştirilmemiştir. Köken
  `_talknet/NOTICE.md` içindedir. CUDA eğitim/demonstrasyon betiği çalıştırılmaz.
- Resmî depo hazır ağırlığa bağlantı verir; ağırlık için ayrı model kartı veya
  ek lisans metni bulunamadı. Kodun MIT lisansı, ayrıca doğrulanmış bir
  ağırlık lisansı beyanı olarak genişletilmez. Ağırlıklar Git'e eklenmez.
  TalkSet/AVA/Columbia verileri indirilmedi; dış video/ses kullanılmadı.

Model ilk çalıştırmada yazarın resmî Drive bağlantısından
`models/talknet/pretrain_TalkSet.model` yoluna indirilir, boyut/özet kontrolünden
geçer. HF_TOKEN gerektirmez. Bağlantı erişilemiyorsa resmî depo demosundaki
bağlantıdan aynı dosyayı bu yola koyun; uygulama aynı özeti denetler. Kısmi veya
HTML indirme model olarak kabul edilmez. Rastgele/açılmayan ağırlıkla çıkarım
başarılı sayılmaz.

## Ortam ve çalışabilirlik

Ana ortam: Python 3.14.0, PyTorch 2.11.0+cpu, NumPy 2.5.4, SciPy 1.18.1,
PyAV 18.1.0, MediaPipe 1.5.0, opencv-contrib-python 5.1.0.95. Resmî MFCC için
yalnızca saf Python `python_speech_features==0.6` eklendi. Ses/kamera
paketleri düşürülmedi, `av<19` korundu; `.venv-diart` değiştirilmedi.
Tam resmî `requirement.txt` kurulmadı; eğitim/veri indirme/scene-detection ve
S3FD bağımlılıkları bu adaptörde gerekmiyor. Bu mevcut ortamda ayrı ortam
gerekmeyen uyumluluk gerçek çalışmayla doğrulandı; yalnızca pip çözümü değil.

487 tensor içeren gerçek checkpoint `weights_only=True`, CPU mapleme ve
strict model/AV başlığı yüklemesiyle açıldı. Eğitimdeki A/V yardımcı başlıkları
çıkarımda kullanılmaz. Üç saniyelik gerçek video ön testinde 75 yüz karesi,
48.000 PCM16 örneği ve 74 sonlu skor elde edildi; çıkarım 4.612 saniye sürdü.
Bu ön test doğrulandıktan sonra tam dosya hattına geçildi.

## Ön işleme ve kayıt zamanı

1. PyAV video ve ses PTS değerlerini ortak dosya başlangıcına göre okur.
   Bilgisayarın işlem saati yalnızca performans ölçümünde kullanılır.
2. Görüntü dosya PTS'sine en yakın kareyle 25 FPS örneklenir; eşit uzaklıkta
   önceki kare seçilir. 120 ms'den uzak veya gerçek video sınırı dışındaki
   kare yok sayılır ve güvenilir yüz üretilmez. Bu kaynağın yaklaşık 20 FPS
   görüntüsü 25 FPS'ye dönüştürüldü; çoğaltma yeni görsel bilgi yaratmaz.
3. MediaPipe/YuNet/SFace ve Aşama 06 kimlik yaşam döngüsü yeniden kullanılır.
   Tespit için görüntü en fazla 960 piksel genişliğe küçültülür; normalize
   kutular asıl boyuta taşınır. Belirsiz kişi kimliği modele güvenilir iz
   olarak verilmez. S3FD yerine bu tespit/takip adaptörü kullanılması bir
   ön işleme farkıdır; resmî AVA değerlendirmesinin eşdeğeri iddia edilmez.
4. Güvenilir kimlik kesintileri ayrı iz bölümleridir; güvenilmeyen kareler
   araya doldurulmaz. En az 10 kare (0.4 saniye) gerekir. Merkez ve yarı yüz
   boyutu 13 karelik medyanla yumuşatılır; kenarlar sıfır yerine tekrarlanır.
5. Resmî demo geometrisi: `cropScale=.40`, 110 değerinde dolgu; dikey alan
   `y-s .. y+1.8s`, yatay `x-1.4s .. x+1.4s`. 224×224 boyuta getirilir,
   griye çevrilir ve ortadaki `[56:168,56:168]` 112×112 alınır. Modelin
   `(x/255-0.4161)/0.1688` normalizasyonu aynen model içinde uygulanır.
6. Ses mono, 16 kHz **PCM16** olur. Normalize float ses MFCC'ye verilmez.
   Resmî `numcep=13`, `winlen=.025`, `winstep=.010` ve diğer varsayılanlar
   kullanılır: 100 Hz MFCC / 25 Hz görüntü, kare başına dört MFCC adımı.
   MFCC/video ortak uzunluğa kırpılır; son kısmi kare skorsuz/belirsiz kalabilir.
7. Resmî demo `durationSet` bir Python kümesidir; tekrar eden üyeler tekilleşir.
   Bu yüzden 1,2,3,4,5,6 saniyelik blokların skorları ortalanır. Çıktı AV
   başlığının sınıf-1 ham logitidir; softmax/olasılık değildir. Son beş karelik
   yerel ortalama uygulanır; olmayan skorlar doldurulmaz. Model gelecek
   bağlamı kullanır: bu çevrimdışı bir kontroldür.

Bu dosyada ses başlangıcı 13.786/48.000 = yaklaşık **0.2872 saniye**;
video başlangıcı 0'dır. Bu ofset korunur, ses başa çekilmez. AAC/resampler
PTS'lerinde ilk ses PTS'sine göre en fazla 25 örnek (1.5625 ms) yuvarlama
farkı ölçüldü. En fazla 32 örnek/2 ms farkta PCM örnekleri kaybedilmeden
ardışık yerleştirilir; sayı ve en büyük fark raporlanır. Tam dosyada 1.604
düzeltme yapıldı. Daha büyük pozitif boşluk sıfır ve eksik ses işaretiyle
kalır; büyük negatif örtüşme hata verir. Eksik ses, gerçek sessizlik gibi
başarılı modele hizalanmış sayılmaz.

## Karar ve belirsizlik

- Ham skor ve yumuşatılmış skor her güvenilir kare/iz için üretilir.
- Skor ≥0.5: konuşuyor; ≤−0.5: konuşmuyor; arası: belirsiz. Bunlar temkinli
  karar bantlarıdır, kalibre edilmiş güven yüzdesi değildir; 0.5 = %50 değildir.
- Yaklaşık 200 ms'lik ses penceresinde RMS −45 dBFS altındaysa belirsiz;
  bu bir konuşma VAD'si değil sessizlik güvenlik kapısıdır. Eksik ses,
  kimlik/kare kaybı, kısa iz veya olmayan skor da belirsizdir.
- Yüzler arasında argmax yapılmaz. İki yüz de konuşuyor, ikisi de konuşmuyor
  veya ikisi de belirsiz olabilir. Ağız hareketi tek başına başarı kanıtı
  sayılmaz; sesli kayıt üzerinden insan kontrolü gerekir.
- Skor bantları, ses kapısı ve alternatif yüz tespiti bu kayıt için genel
  doğruluk kanıtı değildir. Dublaj, ofsetli kayıt, çok küçük yüz, arka plan
  konuşması/müzik ve düşük FPS yanlış veya belirsiz sonuç üretebilir.

## Önizleme, rapor ve kaynak temizliği

README'deki komut varsayılan olarak analizden sonra OpenCV penceresi açar.
q, pencere kapatma ve Ctrl+C dosya/model/pencere kaynaklarını bırakır.
`--play-audio` yalnızca dosya için OutputStream açar; mikrofon kullanılmaz.
Sesli önizleme karelerini PortAudio DAC saatine göre, sessiz önizleme ise
kayıt PTS'si ve oynatma saatiyle programlar. Önizleme yetişemezse atlanan
gösterim kare sayısı bildirilir; önceden hesaplanan ASD skorları değişmez.
Ses çıkış tamponu hatası görünür biçimde durdurulur. Donanım A/V gecikmesi
kalibre edilmedi; modelin ses/kare hizalaması dosya PTS'sine dayanır.

`--report data/active-speaker.json` isteğe bağlı olarak sayısal sonuç yazar:
video/model özeti, dosya zamanları, anonim takip ID, kutu, durum, neden,
ham/yumuşatılmış skor, aralıklar ve işlem süreleri. Ham ses/kare/kırpma,
SFace vektörleri veya ağız landmark dizileri rapora alınmaz. Kaynak video
ve başka kullanıcı dosyası raporla ezilmez. `--review` bu raporu ve aynı
SHA-256'lı videoyu yeniden model çalıştırmadan inceler; ekrana yazılan işlem
süreleri açıkça **önceki rapora ait** olarak belirtilir. Bölüm için
`--start 21 --seconds 2.5` kullanılabilir. İnceleme bir model çıkarım testi
değildir; önceki çıkarım sonuçlarının oynatılmasıdır.

En fazla 300 saniye/çağrı ile RAM sınırlandırılır. Tam kareler geçmişte
tutulmaz; kaynak video iki kez okunup yalnızca 112×112 kırpmalar kısa süre
RAM'de tutulur. Ara ham dosya oluşturulmaz; istisna/Ctrl+C yollarında kimlik
galerisi, kırpmalar, ses tamponları ve model nesneleri temizlenir. Orijinal
video kullanıcı dosyası olarak korunur. `models/`, `data/`, `.venv*`,
`.env` ve yaygın video/ağırlık uzantıları Git dışındadır.

## Gerçek doğrulama ve sınırları

Kaynak kullanıcı tarafından sağlanan `iki_kisi.mp4` (52.192.941 bayt,
34.549812 saniye). Kullanıcı kamera karşısında doğal konuştuklarını bildirdi;
hazır referans konuşmacı zamanları yok. Kayıt dışarı yüklenmedi veya
dağıtılmadı; üçüncü taraf yayın lisansı/yeniden dağıtım izni varsayılmadı.

Gerçek TalkSet ağırlığı ve CPU ile tam video işlendi:

| Ölçüm | Sonuç |
| --- | --- |
| Örnek kare | 864 |
| İki kabul edilmiş kimliğin birlikte bulunduğu kare | 724 (doğruluk oranı değil) |
| Skorlanan kesintisiz iz bölümü | 7 |
| Yüz tespit/takip süresi | 80.640 sn |
| Kırpma/ikinci video okuma | 26.601 sn |
| TalkNet çıkarımı | 81.925 sn |
| Model yükleme/ses dahil toplam | 195.616 sn |
| Toplam RTF | 5.662 |
| Dosya analiz hızı | 4.417 örnek kare/sn |

Bu performans bir kaydın çevrimdışı işlenmesidir; canlı gecikme olarak
sunulmaz. Süreler bu makinedeki tek koşuya aittir, hız garantisi değildir.

Kullanıcıya kayıt sesiyle kontrol için verilen model aralıkları:

| Aralık | Model çıktısı / kontrol amacı |
| --- | --- |
| 6.24–7.12 sn | ID 1 konuşuyor; ID 2 konuşmuyor; ilk sesli kontrol |
| 21.00–23.04 sn | ID 2 konuşuyor; ID 1 konuşmuyor; ikinci kişi |
| 32.44–33.16 sn | ID 1 yeniden konuşuyor; ikinci kez dönüş kontrolü |
| 10.20–10.84 sn | Sessizlik kapısı nedeniyle belirsiz; gerçek konuşmasızlık kontrolü |
| 25.28–25.60 sn | Güvenilir kimlik yok; görüntüde yüz bulunması kimlik kanıtı değildir |

İlk kayıt karesindeki kabul edilmiş ID 1 soldaki, ID 2 sağdaki yüzdür.
Bu eşleşmeler algoritmanın kabulüdür. Kullanıcı sesli önizleme komutundan
sonra “doğru gibi görünüyor” bildiriminde bulundu. Bu genel gözlem kısmi
kullanıcı kontrolü olarak kaydedildi; her aralık için kesin konuşmacı/sessizlik
etiketi, tam kayıt doğruluğu veya q/Ctrl+C/yeniden açma başarısı ayrı ayrı
onaylanmadı. Çok kişili fiziksel kamera takibi de bu kayıt kontrolünden
doğrulanmış sayılmaz. Kesin etiketlenmiş test kümesi, DER/WER/mAP ölçümü yok.

Otomatik testler PTS ofseti ve küçük jitter, büyük ses örtüşmesi hatası,
eksik kare/ses, güvenilir kimlik kesintisi, sessizlik ve belirsiz skor,
birden fazla/hiç konuşan yüz, kırpma geometrisi, raporun kullanıcı dosyasını
koruması, rapor-video eşleşmesi, ses DAC saati ve önizleme q/pencere/Ctrl+C
kaynak temizliğini kapsar. Sahte aygıt testi donanımda başarı sayılmaz.

Son kontrol: ana ortamda 120 test çalıştı, 119'u geçti; yalnızca Diart'a
özgü gerçek eşleyici testi atlandı. Ayrı Diart ortamındaki 27 ses/IPC
regresyon testi geçti. İki ortamda `pip check` temiz. Mevcut
`transcribe ornek.wav` gerçek Türkçe çıktı verdi; diagnostics yardımı ve
önceki komutların regresyon testleri geçti. Kurulum dry-run'ı mevcut
paketlerde sürüm değişikliği önermedi. Wheel içinde MIT lisansı/köken
belgesi bulunduğu, model ağırlığı veya medya bulunmadığı denetlendi.

## Resmî kaynaklar

- [Resmî depo ve kullanım](https://github.com/TaoRuijie/TalkNet-ASD)
- [Sabit sürüm MIT lisansı](https://github.com/TaoRuijie/TalkNet-ASD/blob/6d6821479af485e251c4991487e40573b42181b4/LICENSE.md)
- [Resmî demo, kırpma/MFCC/ensemble](https://github.com/TaoRuijie/TalkNet-ASD/blob/6d6821479af485e251c4991487e40573b42181b4/demoTalkNet.py)
- [Resmî model ve normalizasyon](https://github.com/TaoRuijie/TalkNet-ASD/blob/6d6821479af485e251c4991487e40573b42181b4/model/talkNetModel.py)
- [Resmî FAQ: ham video ve TalkSet](https://github.com/TaoRuijie/TalkNet-ASD/blob/6d6821479af485e251c4991487e40573b42181b4/FAQ.md)
- [Makale](https://arxiv.org/abs/2107.06592)
