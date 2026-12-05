# Sunum notları

Proje boyunca slayta girebilecek bulgular. Her adımda güncellenir ve ilgili kodla aynı commit'e eklenir.

- **[Ölçüm]**: kendi loglarımızda / çıktılarımızda gördüğümüz
- **[Kaynak]**: yayımlanmış bir kaynağa dayanan (bağlantısı en altta)
- **[Doğrulanacak]**: henüz ölçmediğimiz; slayta ölçmeden konmaz

---

## 1. Veri seti

- **[Ölçüm]** Roboflow Universe'te 3 aday Türk plaka seti incelendi:
  - Ana aday (kemalkilicaslan, ~3.500 görüntü) Roboflow'dan kaldırılmıştı; aynı verinin başka bir hesaptaki kopyası (tr-plaka-recognition) kullanıldı.
  - "TR" (Atahan Sürücü, 540 görüntü) bilinçli olarak dışarıda bırakıldı: 4 versiyonunun hepsi 416x416'ya esnetilmiş, plakalar birkaç piksellik şeritlere iniyor.
  - Birleştirilen iki set: tr-plaka-recognition (3.500 görüntü, augmentation yok, orijinal çözünürlük) ve Turkish Number Plates v2 (2.246 kaynak fotoğraf, eğitimde 3 kat augmentation, 640x640'a esnetilmiş, bazı yabancı plakalar var).
- **[Ölçüm]** Birleşik set: train 8.007 görüntü / 10.916 plaka, val 581 / 668, test 372 / 468 (`results/dataset_summary.csv`).
- **[Ölçüm]** Sızıntı önlemi: her setin kendi bölmesi korundu (augmented kopyalar eğitimde kaldı). Parmak izi (dHash) kontrolü, **orijinal bölmelerin kendi içinde** eğitim görüntüsünün neredeyse aynısı olan 24 val/test görüntüsü buldu ve çıkardı.
- **[Ölçüm]** tr-plaka-recognition'ın test bölmesi sadece 5 görüntüydü; valid ile birleştirilip fotoğraf grupları bazında ikiye bölündü (175/175).
- **[Ölçüm]** Gizlilik: görüntülerin bir kısmında arabam.com filigranı ve okunabilir plakalar var; önizleme görseli public repoya konmadı.
- **[Ölçüm]** Mühendislik kararı: görüntüler veri hazırlarken bir kez 640 piksele indirildi. YOLO `imgsz=640` ile zaten bu boyuta indiriyor, yani model aynı veriyi görüyor; ama disk önbelleği ~69 GB'tan ~1 GB'a, epoch süresi 73 sn'den 47 sn'ye düştü.
- **[Ölçüm]** tr-plaka-recognition'da 3.500 dosyanın yalnızca 8'inin adı plakanın kendisi (ör. `06bar467`), hepsi train bölmesinde. OCR testi için doğru cevap kaynağı olamadı; test plakaları elle etiketlendi (bölüm 6).

## 2. Eğitim

- **[Ölçüm]** Transfer learning: COCO ön-eğitimli ağırlıklardan başlandı (708 parçanın 696'sı aktarıldı; aktarılmayanlar 80 sınıflı çıkış katmanı). 1. epoch'ta bile val mAP50 = 0,909.
- **[Ölçüm]** Ortak ayarlar: imgsz 640, batch 32, en fazla 100 epoch, patience 20, seed 0, deterministic, disk önbelleği. Optimizer Ultralytics'in her model için önerdiği.
- **[Ölçüm]** Tekrarlanabilirlik: RAM önbelleğinin deterministik olmadığı Ultralytics uyarısından fark edildi; disk önbelleğine geçildi.
- **[Ölçüm]** YOLO26n: en iyi sonuç 60. epoch, erken durma 80. epoch (~58 dk, ~20 dk kazanç). Val: P 0,950, R 0,949, mAP50 0,980, mAP50-95 0,831. 2,39 M parametre, 5,4 GFLOPs, 5,3 MB.
- **[Ölçüm]** YOLO11n: erken durmadı, 100 epoch'un hepsini koştu (~65 dk); en iyi sonuç 94. epoch. Val: P 0,952, R 0,941, mAP50 0,977, mAP50-95 0,824. 2,60 M parametre, 6,4 GFLOPs, 5,3 MB.
- **[Ölçüm]** Yakınsama hızı: YOLO26n en iyi mAP50-95 değerinin %99'una **46. epoch'ta**, YOLO11n **74. epoch'ta** ulaştı. 1. epoch'taki mAP50: YOLO26n 0,909, YOLO11n 0,863. En iyi modele ulaşma süresi: YOLO26n ~42 dk (60 epoch x 42 sn), YOLO11n ~58 dk (94 epoch x 37 sn). Epoch başına daha yavaş olmasına rağmen YOLO26n en iyi sonuca daha kısa sürede ulaştı.
- **[Ölçüm]** Doğrulama setinde iki model çok yakın (YOLO26n mAP50-95'te +0,007, recall'da +0,008 önde). 581 görüntüde bu fark rastlantı olabilir; asıl karşılaştırma test setinde.

## 3. Test seti sonuçları (`results/detection/test_metrics.csv`)

Modellerin hiç görmediği 372 görüntü / 468 plaka; ayrıca kaynak sete göre alt kümeler.

| | YOLO26n | YOLO11n |
|---|---|---|
| Precision | 0,954 | **0,973** |
| Recall | **0,940** | 0,930 |
| F1 | 0,947 | 0,951 |
| mAP50 | 0,980 | 0,981 |
| mAP50-95 | **0,844** | 0,838 |
| trplaka mAP50-95 (tam sahne, küçük plaka) | **0,837** | 0,823 |
| plakatanima mAP50-95 (640x640 esnetilmiş) | 0,856 | 0,857 |

- **[Ölçüm]** Doğruluk pratikte eşdeğer (farklar 1-2 puan; 372 görüntüde rastlantı olabilir). Yönü tutarlı: YOLO11n daha az yanlış alarm (precision), YOLO26n daha az kaçırma (recall) ve daha sıkı kutu (mAP50-95).
- **[Ölçüm]** Tek tek görüntü süresi (ms, ön işleme + çıkarım + son işleme):

| | GPU toplam | GPU çıkarım | CPU toplam | CPU çıkarım | Son işleme GPU / CPU |
|---|---|---|---|---|---|
| YOLO26n | 3,46 | 2,73 | **28,4** | 27,5 | 0,43 / 0,37 |
| YOLO11n | **3,07** | 2,35 | 31,8 | 30,7 | 0,42 / 0,38 |

- **[Ölçüm]** GPU'da YOLO11n, CPU'da YOLO26n daha hızlı. YOLO26n'in hesabı %16 daha az (5,4'e karşı 6,4 GFLOPs) ama katmanı daha fazla (fused 121'e karşı 101). Bu boyuttaki modellerde GPU süresini katman başına başlatılan işlem sayısı, CPU süresini hesap miktarı belirliyor.
- **[Ölçüm]** İkisi de gerçek zamanlının çok üstünde: GPU'da ~300, CPU'da ~35 görüntü/sn.
- **[Ölçüm]** Seçim: sistemde **YOLO26n** kullanılacak. Gerekçe: tespitten sonra OCR geldiği için kaçırılan plaka kayıp kayıttır (recall önemli); yanlış alarm OCR ve plaka kurallarında elenir; sıkı kutu OCR'a temiz kırpma verir; GPU'suz bilgisayarda da daha hızlı.

## 4. YOLO26 ve YOLO11 farkı

- **[Kaynak + Ölçüm]** NMS'siz uçtan uca çıkarım: YOLO26 çift başlıklı (dual-head) tasarım kullanıyor; eğitimde iki başlık birlikte eğitiliyor, çıkarımda sadece "her nesneye tek tahmin" veren başlık çalışıyor [1].
  Bizim gözlemimiz: eğitimde YOLO26 epoch'u ~42 sn ve 4,8 GB VRAM; YOLO11 ~37 sn ve 4,2 GB. İki başlığı birlikte eğitmenin maliyetiyle tutarlı.
- **[Ölçüm]** NMS'siz yapının hız avantajı **görülmedi**: son işleme süresi hem toplu doğrulamada (0,3 ms) hem tek görüntüde GPU'da (0,43 / 0,42 ms) hem CPU'da (0,37 / 0,38 ms) iki modelde aynı. Neden: görüntü başına 1-2 plaka varken NMS'nin eleyecek pek bir şeyi yok. YOLO26n'in CPU'daki üstünlüğü NMS'den değil, daha az hesaptan geliyor. NMS'siz yapının kazancı kalabalık sahnelerde (çok nesne) beklenir.
- **[Kaynak + Ölçüm]** DFL kaldırıldı: kutu koordinatları daha basit ve donanım dostu biçimde tahmin ediliyor; export ve quantization kolaylaşıyor [1][2]. Bizim loglarımızda YOLO26'da `l1_loss`, YOLO11'de `dfl_loss` sütunu var.
- **[Kaynak + Ölçüm]** MuSGD optimizer, kararlı yakınsama için [1][3]. Ultralytics YOLO26 için MuSGD'yi kendiliğinden seçti (eğitim logu); YOLO26n'in daha erken yakınsaması bununla tutarlı (tek başına kanıt değil: mimari de farklı).
- **[Kaynak + Ölçüm]** STAL (küçük nesneye duyarlı etiket atama): küçük nesneler için pozitif örnek kapsamını garanti ediyor [1]. Küçük plakalı tam sahnelerde (trplaka) YOLO26n'in mAP50-95 üstünlüğü büyüyor (+1,4 puan); bu STAL ile **tutarlı** ama aynı alt kümede mAP50'de YOLO11n önde, yani eğilim, kanıt değil.

## 5. OCR'a köprü

- **[Ölçüm]** Veri setindeki bir araçta plakanın üstünde isim yazılı bir çerçeve var. YOLO yalnızca plaka kutusunu kırptığı için OCR bu yazıyı görmeyecek: "neden önce YOLO, sonra OCR?" sorusunun somut cevabı.
- **[Ölçüm]** Turkish Number Plates'te yabancı (ör. Hindistan formatı) plakalar var: tespit eğitimi için faydalı, ama OCR testinde kullanılmayacak.

## 6. OCR test seti (doğru cevaplar)

- **[Ölçüm]** tr-plaka-recognition'ın test bölmesindeki plakalar elle etiketlendi: 166 fotoğraf, 250 plaka. **231 okunabilir, 19 okunamaz** (insan da okuyamadı; OCR puanına girmez, sayısı raporlanır).
- **[Ölçüm]** Neden test bölmesi: aynı etiketler hem OCR'ı tek başına (etiket kutusundan kırpılan plaka) hem tüm hattı (YOLO26n'in bulduğu kutu) ölçmeye yarıyor. YOLO bu fotoğrafları eğitimde hiç görmedi.
- **[Ölçüm]** Neden tam çözünürlük: eğitim seti 640 piksele küçültülmüştü. OCR her pikseli istediği için kırpmalar `raw/` içindeki orijinal fotoğraftan yapılıyor (etiketler normalize olduğu için her çözünürlüğe uyuyor).
- **[Ölçüm]** Plaka genişliği (tam çözünürlük, 250 plaka): medyan 159 px; 60 px altı 3, 60-100 px 49, 100-150 px 68, 150-250 px 68, 250 px üstü 62. OCR sonuçları bu gruplara göre de raporlanacak ("OCR hangi boyutta zorlanıyor?").
- **[Ölçüm]** Yanlılık önlemi: metinler sıfırdan yazıldı, OCR çıktısıyla ön doldurulmadı. İnsan önüne konan öneriyi onaylamaya meyillidir; ön dolduran motor kayırılmış olurdu.
- **[Ölçüm]** Yazım hatası önlemi: etiketleme aracı her yanıtı Türk plaka biçimine göre anında denetledi; biçime uymayan yanıt ancak ikinci onayla kaydedildi.
- **[Ölçüm]** Araç Tkinter ile yazıldı: denediğimiz OpenCV 5.1.0 penceresi Türkçe klavyedeki "İ" tuşunu "0" olarak okudu, etiketlere fark edilmeden yanlış karakter girerdi.
- **[Ölçüm]** Gizlilik: plaka metinleri (`ocr/data/`) public repoya konmadı; teslim paketine girecek.

## 7. OCR karşılaştırması

- **[Ölçüm]** Yöntem: ayarlar val bölmesinin elle etiketlenen 204 okunabilir plakasında seçildi (`ocr/tune_ocr.py`, 96 ayar). Test bölmesinin 231 plakası seçilen ayarlarla **bir kez** ölçüldü (`ocr/evaluate_ocr.py`). Seçim kuralı taramadan önce kondu: en çok doğru plaka, eşitlikte daha az yanlış plaka.
- **[Ölçüm]** İlk tur (val): iki genel amaçlı motor en iyi ayarla bile plakaların ~%19'unu okudu. Kırpmalara bakınca üç neden görüldü:
  - Plakalar açılı çekilmiş: eğik plakanın kutusu uzuyor, 204 plakanın 51'i yanlışlıkla iki satırlı sanıldı.
  - Çerçevedeki bayi yazıları (web adresi, bayi adı) ve mavi şeritteki "TR" okunup plakaya ekleniyor.
  - Küçük plakalar (90-120 px) bulanık.
- **[Ölçüm]** Önlemler: eğiklik düzeltme (projeksiyon profili, ±20°) ve küçük yazı filtresi (en büyük yazının %60'ından küçükler atılır). Val'de %19 → %27; daha fazlası ayarla gelmedi.
- **[Ölçüm]** Hata analizi (val, EasyOCR): 204 plakanın 80'inde eksik karakter, 55'inde aynı uzunlukta farklı karakter. Sık karıştırmalar 0→D, 6→5, 7→Z, 3→B. Genel amaçlı modeller Türk plaka yazı tipini tanımıyor; bu ön işlemeyle düzelmez.
- **[Kaynak]** Üçüncü model fast-plate-ocr: yalnızca plakalarla eğitilmiş, 65+ ülke, MIT lisansı. Yazarın ülke bazlı sonuçlarında Türkiye plaka doğruluğu %94,8 [4].
- **[Ölçüm]** Test sonuçları (231 plaka; `results/ocr/test_metrics.csv`):

| | EasyOCR | Tesseract | fast-plate-ocr |
|---|---|---|---|
| Tam eşleşme, kurallardan önce | %18,6 | %10,8 | **%94,4** |
| Tam eşleşme, kurallardan sonra | %24,7 | %21,6 | **%94,4** |
| CER, kurallardan önce / sonra | 0,363 / 0,353 | 0,485 / 0,466 | **0,008 / 0,008** |
| Güven ≥ 0,7: doğru / yanlış / onaya | %17,7 / %4,3 / %77,9 | %3,9 / %1,7 / %94,4 | **%92,6 / %3,9 / %3,5** |
| ms/plaka (medyan) | 9,8 (GPU) | 67,7 (CPU) | **7,4 (CPU)** |

- **[Ölçüm]** Plaka genişliğine göre tam eşleşme (fast-plate-ocr): 100 px altı %77,8 (36 plaka), 100-150 px %95,5, 150-250 px %98,5, 250 px üstü %98,4. Zorlanılan yer uzak/küçük plakalar; otopark kamerası plakaya 2-5 m'den bakar.
- **[Ölçüm]** Val %93,6 → test %94,4: ayar seçimi val'e aşırı uymamış.
- **[Ölçüm]** Plaka kuralları genel amaçlı motorlara yarıyor (+6 ve +11 puan: "TR" ve çerçeve parçalarını atıyor, O/0 gibi karışıklıkları düzeltiyor). Plaka modelinin çıktısı zaten biçime uygun, kurallar bir şey eklemiyor; yine de geçersiz okumayı veritabanına sokmayan güvenlik katmanı olarak kalıyor.
- **[Ölçüm]** Güvenlik ayarları (val): kurallarda en fazla 1 düzeltme (2 düzeltme doğruyu artırmadan yanlışı artırdı); güveni 0,7'nin altındaki okuma manuel onaya gider. Yanlış plaka başkasının kaydını açar, onaya düşen plaka görevliye birkaç saniyelik iş çıkarır.
- **[Ölçüm]** Hız: Tesseract'ın süresinin büyük kısmı her plakada yeni süreç başlatmak (pytesseract böyle çalışır). fast-plate-ocr CPU'da bile GPU'daki EasyOCR'dan hızlı; GPU'suz bilgisayarda da çalışır.
- **[Ölçüm]** Mühendislik notu: Tesseract 5'e izinli karakter listesi boşluksuz verilince kelimeleri birleştirip güveni hep 0 döndürüyor; listeye boşluk eklenince düzeldi.
- **[Ölçüm]** fast-plate-ocr'ın eğitim verisi açık kaynaklardan toplanmış; bizim Roboflow setlerimizi içerip içermediği bilinmiyor. Modelin göremeyeceği, son bir haftada yayımlanmış 13 ilan fotoğrafında 11 doğru, 0 yanlış, 2 onaya (bölüm 12): test sonucunun ezberden geldiğine dair bir işaret yok; örnek küçük olduğu için kesin değil.

## 8. Uçtan uca test (YOLO26n + fast-plate-ocr + kurallar)

- **[Ölçüm]** Aynı 166 test fotoğrafı ve 231 okunabilir plaka; plaka bu kez YOLO26n'in kutusundan kırpıldı (`ocr/pipeline.py`, `ocr/evaluate_e2e.py`, `results/e2e/test_metrics.csv`). Kutu-etiket eşleşmesi IoU >= 0,3 (plakalar üst üste binmez; biraz kayık ama doğru okunan kutu kaçırıldı sayılmasın diye).

| | Sadece OCR (etiket kutusu) | Tüm hat (YOLO kutusu) |
|---|---|---|
| Doğru plaka, kayıt açılır | %92,6 | **%90,0** (208) |
| Yanlış plaka | %3,9 | %4,3 (10) |
| Manuel onaya | %3,5 | %3,9 (9) |
| YOLO kaçırdı | - | %1,7 (4) |

- **[Ölçüm]** YOLO'nun bedeli ~2,6 puan: çoğu kaçırılan 4 plaka, gerisi kutunun etiketten biraz farklı olması.
- **[Ölçüm]** 73 kutu hiçbir etiketli plakaya denk gelmedi; mükerrer kutu 0. Yalnızca 3'ü geçerli plaka olarak geçti ve üçü de etiketlenmemiş gerçek arka plan plakası çıktı (kırpmalara bakıldı).
- **[Ölçüm]** Kalan 70 kutu manuel onaya düştü, kayıt açmadı. YOLO güven çeyrekleri 0,40 / 0,57 / 0,69. Düşük güvenli olanların örneklerine bakıldı: plaka parçaları (etiketli plakanın bir kısmı, IoU < 0,3), uzak ve bulanık küçük plakalar, plakaya benzeyen koyu şeritler (ızgara, tampon).
- **[Ölçüm]** Sonuç: test etiketleri arka plandaki bazı plakaları içermiyor; tespit testindeki precision (0,954) bu yüzden gerçekte daha yüksek olabilir.
- **[Ölçüm]** Katmanlı güvenlik: YOLO'nun bulduğu her kutu kayıt açmıyor; OCR + plaka kuralları + güven eşiği 73 kutudan 70'ini durdurdu.
- **[Ölçüm]** Onay kuyruğu yükü: 166 fotoğrafta 70 gereksiz onay (~0,4/fotoğraf). Arayüzde "YOLO güveni < 0,4 ve geçerli plaka yok" kutular kuyruğa alınmıyor; doğrulama setinde bu kural 204 okunabilir plakadan 1'ini kaçırıyor (bölüm 11).
- **[Ölçüm]** Hız: fotoğraf başına medyan 40-58 ms (iki çalıştırma; YOLO GPU'da 19-25 ms, kalanı CPU'da OCR). Fark arka plandaki yükten; saniyede ~17-25 fotoğraf.

## 9. Doluluk verisi (zaman serisi)

- **[Kaynak]** UCI Parking Birmingham [5]: Birmingham'da NCP'nin işlettiği otoparkların doluluğu, 4 Ekim - 19 Aralık 2016. 35.717 ölçüm, 4 sütun: otopark kodu, kapasite, doluluk (araç sayısı), zaman. UCI'deki lisansı CC BY 4.0; ham veri Birmingham Belediyesi'nin UK Open Government Licence ile yayımladığı veriden geliyor.
- **[Ölçüm]** Neden açık veri: kendi sistemimizin birkaç günde biriktireceği giriş-çıkış kaydı bir tahmin modeli eğitmeye yetmez. Tahmin modülü bu veriyle eğitiliyor; sistemin kendi doluluk kaydı aynı veritabanına yazılıyor.
- **[Ölçüm]** İndirilen dosya: 1.479.909 bayt, sha256 `f1e28b9c697769a1...`, 35.717 satır, okunamayan satır yok. 30 otopark; her otoparkın kapasitesi dönem boyunca sabit (220 ile 4.675 arası).
- **[Ölçüm]** Takvim: 77 günlük aralığın 73 gününde veri var; 20-21 Ekim ve 3-4 Aralık'ta hiçbir otoparkta ölçüm yok. Ölçümler yaklaşık yarım saatte bir, 07:30 ile 16:34 arasında; zamanlar tam yarım saate oturmuyor (ör. 07:59:42, 08:25:42), modelde en yakın yarım saate yuvarlanacak.
- **[Ölçüm]** Otopark-gün başına tekil ölçüm (normali 18): 1.766 otopark-günde 18, 222'sinde 14-17.
- **[Ölçüm]** Kalite sorunları:
  - 160 (otopark, zaman) çifti tekrar ediyor: 216 fazla satır, hepsi birebir aynı.
  - 373 ölçümde doluluk kapasiteyi aşıyor; 240'ı tek otoparkta (BHMBCCTHL01), en fazla %104.
  - 12 negatif ve 10 sıfır ölçüm NIA North'ta. Diğer 7 sıfırın 5'i BHMBRCBRG01'de sabah 0 → 30 → 60 diye artıyor (gerçek boş otopark gibi).
  - İki kısa ömürlü otopark: BHMBRTARC01 yalnızca 13-18 Aralık (88 ölçüm); NIA North 16 Ekim - 30 Kasım arasında 9 gün (162 ölçüm, en fazla %31 dolu).
- **[Ölçüm]** Veritabanına aktarım (`database/import_birmingham.py`): satırlar ham haliyle `doluluk_verisi` tablosuna yazıldı. UNIQUE(otopark_kodu, zaman) birebir tekrarları attı: 35.501 satır. Tekrar çalıştırınca bir şey eklemiyor.
- **[Ölçüm]** Mühendislik kararı: temizleme veritabanında değil model kodunda. Ham veri korunuyor, temizleme kuralları tek yerde görünüyor ve değiştirilebiliyor. Aktarım INSERT IGNORE yerine ON DUPLICATE KEY ile yapıldı: IGNORE tekrar eden satırın yanında her hatayı (ör. sütuna sığmayan değer) uyarıya çevirip sessizce geçerdi.
- **[Ölçüm]** Günlük örüntü (örnek SQL, 30 otoparkın ham verisi, saate göre ortalama doluluk oranı): 08:00'de %25,5, 11:00'de %54,6, 13:00-14:00'te %60,6-60,7, 16:00'da %50,2. Her gün aynı saatlerde dolup boşalma, modellerdeki günlük mevsimselliğin gerekçesi.
- **[Ölçüm]** Temizleme kuralları, model sonuçlarına bakmadan kondu (tahmin kodunda uygulanacak):
  - Hem eğitim hem test döneminde (son 2 hafta, 6-19 Aralık) verisi olan otoparklar modele girer. BHMBRTARC01'in eğitimde, NIA North'un testte verisi yok; ikisi dışarıda kalır.
  - Kapasiteyi aşan değerler olduğu gibi bırakılır (%104'e kadar gerçekte olabilir; kırpmak tahmin edilen değeri değiştirir). Sıfırlar bırakılır.
  - Zamanlar en yakın yarım saate yuvarlanır; 07:30 dilimi (21 ölçüm) atılır; aynı dilime birden fazla ölçüm düşerse dilim ortasına en yakını alınır.
  - Eksik dilimler doldurulmaz; metrikler yalnızca gerçek ölçümü olan dilimlerde hesaplanır.

## 10. Doluluk tahmini: naif, SARIMA, XGBoost (`results/forecast/`)

- **[Ölçüm]** Görev: her akşam, ertesi günün 18 yarım saatlik dilimi (08:00-16:30) için doluluk oranı tahmini. 28 otopark (bölüm 9'daki kuralla). Hata, doluluk oranının yüzde puanı cinsinden; yalnızca gerçekten ölçülmüş dilimlerde.
- **[Ölçüm]** Bölme zamana göre: eğitim 4 Eki - 21 Kas, doğrulama 22 Kas - 5 Ara, test 6-19 Ara. Ayarlar doğrulamada seçildi (kural önceden: en düşük MAE, eşitlikte daha basit olan); seçilen ayarlarla 4 Eki - 5 Ara'da yeniden eğitilip test bir kez ölçüldü. Rastgele bölme, modelin geleceği görmesine yol açardı.
- **[Kaynak]** Yöntemler: SARIMA, Box-Jenkins ARIMA ailesinin mevsimsel sürümü [6]; XGBoost, gradyan artırmalı karar ağaçları [7]; SHAP, Shapley değerine dayanan açıklama yöntemi [8].
- **[Ölçüm]** Modeller:
  - Naif: dünün aynı dilimi (dün ölçüm yoksa son 7 günün en yakını). Kıyas noktası.
  - SARIMA: her otoparka ayrı model, mevsim 18 dilim (1 gün). 4 yapı x hafta sonu bayrağı var/yok = 8 aday, 224 fit. Seçilen: `SARIMA(1,0,0)(1,1,1,18)+hafta sonu`.
  - XGBoost: tüm otoparklara tek model; öznitelikler: dilim, haftanın günü, dünün aynı dilimi, geçen haftanın aynı dilimi, dünün ortalaması, kapasite (hepsi bir önceki akşam bilinen bilgiler). 12 ayar (derinlik 3/5/7 x ağaç 200/500 x öğrenme hızı 0,05/0,1). Seçilen: derinlik 7, 200 ağaç, öğrenme hızı 0,05.
- **[Ölçüm]** Doğrulama (5.890 hücre), MAE / RMSE / MAPE:

  | Model | MAE | RMSE | MAPE |
  |---|---|---|---|
  | Naif | 8,39 | 14,48 | %21,0 |
  | SARIMA | 8,60 | 12,27 | %27,2 |
  | XGBoost | **5,13** | **7,54** | **%12,6** |

- **[Ölçüm]** **Test (6.635 hücre):**

  | Model | MAE | RMSE | MAPE |
  |---|---|---|---|
  | Naif | 9,45 | 15,91 | %25,8 |
  | SARIMA | 8,1 | 11,7 | %34,8-34,9 |
  | XGBoost | **5,38** | **8,68** | **%14,9** |

  XGBoost testte naife göre MAE'yi %43, RMSE'yi %45 azalttı. Araç cinsinden (doluluk_tahminleri tablosundan örnek SQL): ortalama mutlak hata XGBoost 68,0, SARIMA ~98,5, naif 107,8 araç (büyük otoparklar bu ortalamayı yukarı çekiyor). SARIMA'nın test değerleri çalıştırmadan çalıştırmaya ikinci ondalık basamakta oynuyor (iki çalıştırmada MAE 8,10 ve 8,13); naif ve XGBoost her seferinde aynı.
- **[Ölçüm]** Günlere göre test MAE (naif / SARIMA / XGBoost): Pazartesi 20,4 / ~9,7 / 7,0; Salı-Perşembe 3,5-4,5 / 4,2-5,3 / 2,8-3,4; Cumartesi 18,5 / 11,9 / 10,4; Pazar 9,6 / ~15,8 / 8,1. Naif model hafta sonu-hafta içi geçişlerinde çöküyor (Cumartesi'yi Cuma'ya, Pazartesi'yi Pazar'a bakarak tahmin ediyor).
- **[Ölçüm]** SARIMA sonucu: hafta sonu bayrağı her yapıda doğrulama MAE'sini ~1,5 puan düşürdü (ör. 10,60 → 9,13). Ortalama hatada naifle başa baş (doğrulamada 8,60 / 8,39, testte 8,1 / 9,45), ama büyük hataları azaltıyor (RMSE doğrulamada 12,3 / 14,5, testte 11,7 / 15,9). En zayıf günü Pazar: bayrak Cumartesi ile Pazar'ı aynı sayıyor. MAPE'si naiften kötü: sabahın düşük doluluklarında göreli hatası büyük.
- **[Ölçüm]** SARIMA'nın tek mevsimsellik sınırı, denenip görüldü (yalnızca doğrulamada): haftanın her günü için ayrı bayrak MAE 9,08 (hafta sonu bayrağından kötü); haftalık mevsim (126 dilim) modelin durum vektörünü büyütüp belleği tüketti, çalıştırılamadı.
- **[Ölçüm]** SHAP (XGBoost, test): öznitelik başına ortalama mutlak katkı: geçen haftanın aynı dilimi 15,1 puan, dünün aynı dilimi 7,1, haftanın günü 2,8, dilim 1,8, dünün ortalaması 1,5, kapasite 1,3. Model kararını en çok haftalık örüntüye dayandırıyor; naif modelin ve SARIMA'nın eksiği tam olarak bu. Grafikte hafta sonu günleri (yüksek haftanın günü değeri) tahmini aşağı çekiyor.
- **[Ölçüm]** Sınırlama: geçen haftanın verisi yokken XGBoost belirgin kötüleşiyor. 3-4 Aralık'ta hiç veri olmadığı için 10-11 Aralık'ta bu öznitelik boş: o iki günde XGBoost MAE 13,7 ve 10,6; geçen hafta verisi olan hücrelerde 4,21, olmayanlarda 11,80. Sistem kendi verisini biriktirirken veri kesintisinin tahmine etkisi bu.
- **[Ölçüm]** Mühendislik kararları:
  - SARIMA'nın 224 fit'i, CPU'nun her iş parçacığına bir süreç düşecek şekilde paralel (i7-13650HX, 20 süreç: ~1,5 dk). GPU kullanılmıyor.
  - Tekrarlanabilirlik: çok iş parçacıklı toplama, ondalıklı sayılarda sırayı değiştirip SARIMA parametrelerini oynatıyordu (iki çalıştırmada doğrulama MAE'si 8,59 / 8,71). Süreç başına tek iş parçacığı ve 200 optimizasyon adımı (50 yerine) ile doğrulama sonuçları çalıştırmalar arasında birebir aynı; yakınsama uyarıları 15'ten 1'e indi. Testteki SARIMA fit'lerinde ikinci basamakta küçük bir oynama kaldı (8,10 / 8,13); nedeni kesin belirlenmedi, seçimi ve sıralamayı etkilemiyor.
  - Tahmin sıfırın altına düşerse 0 alınıyor (bütün modellerde).
- **[Ölçüm]** Veritabanına yazılanlar: `model_metrikleri` (görev `forecast`, naive / sarima / xgboost, MAE / RMSE / MAPE / hücre sayısı, val ve test); `doluluk_tahminleri` (test dönemi, üç model, 21.168 tahmin, araç cinsinden, gerçek değerle). Script her çalıştığında kendi eski tahminlerini silip yeniden yazıyor (tabloda UNIQUE anahtar yok).
- **[Ölçüm]** Grafikler: `test_errors.png` (model hataları), `test_weekday.png` (güne göre hata), `test_example.png` (XGBoost hatası ortanca olan otopark, 14 gün), `shap_test.png` (SHAP).

## 11. Arayüz (Streamlit, `app/app.py`)

- **[Ölçüm]** Dört sekme, hepsi MySQL'den okuyup yazıyor: plaka okuma (giriş / çıkış), onay kuyruğu, araç kayıtları ve doluluk geçmişi, doluluk tahmini ve model karşılaştırması. Arayüzün iskeleti takım arkadaşımın; entegrasyonda aşağıdaki sorunlar ölçülüp düzeltildi. Streamlit 1.68.0.
- **[Ölçüm]** Streamlit'in çalışma biçimi: her tıklamada script baştan sona yeniden çalışıyor (Qt'deki gibi yalnızca düğmeye bağlı fonksiyon değil). İlk taslakta fotoğraf işleme script'in gövdesindeydi: tek fotoğraf yükleyip yalnızca kapı seçimini değiştirince `tespitler`'e 2 → 4 → 6 → 10 satır yazıldı; 130 sn sonra yine yalnızca seçime dokununca iki araç kendiliğinden çıkış yaptı ve ücret kesildi (2 dakikalık çift okuma koruması ilk dakikalarda bunu gizliyordu). Çözüm: veritabanına yazan iş yalnızca "Plakayı oku ve işle" düğmesine basılan turda yapılıyor, sonuç oturum durumunda tutulup sonraki turlarda sadece gösteriliyor. Düzeltmeden sonra aynı denemede satır sayısı değişmedi; çift tıklama ve art arda üç tıklama tek tespit yazdı.
- **[Ölçüm]** Fotoğraf başına tek araç: iki araçlı bir fotoğrafta ilk taslak arka plandaki araç için de kayıt açtı, oysa o araç kapıdan geçmiyordu. (O sentetik fotoğrafta plakanın son rakamı çizimden taşıp kesildiği için 34KLM45 okunmuştu; bu bir OCR hatası değildi. Yazı düzeltilince 34KLM456 doğru okundu, kayıt yine açılacaktı.) Kural: gürültü dışındaki kutulardan en büyüğü kapıdaki aracın plakası sayılır (kapı kamerası tek araca bakar, en yakın aracın plakası en büyük görünür); diğerleri ekranda gösterilir, veritabanına yazılmaz. "En emin kutu" kuralı bunu çözmezdi: uzaktaki plaka da çok emin okunabiliyor (OCR güveni 1,00).
- **[Ölçüm]** Gürültü filtresi: YOLO güveni < 0,4 ve geçerli plaka yoksa okuma kaydedilmez ve kuyruğa girmez (bölüm 8'deki 70 gereksiz onayın kaynağı bu tür kutular).
- **[Ölçüm]** Gürültü filtresinin bedeli, doğrulama setinde (167 fotoğraf, 204 okunabilir plaka). Karar kuralı ölçümden önce kondu: filtre okunabilir plakaların en fazla %1'ini atarsa 0,4 eşiği kalır. 0,4'te 16 kutu atıldı: 15'i plaka olmayan arka plan kutusu, 1'i okunabilir plaka (%0,5), eşik 0,4 kaldı. Onay kuyruğu 90 kutudan 74'e indi. Karşılaştırma için: 0,3'te 6 kutu (0 plaka), 0,5'te 24 kutu (2 plaka). `ocr/evaluate_noise_filter.py`, `results/e2e/noise_filter_val.csv`.
- **[Ölçüm]** Onay kuyruğu: görevli plakanın kırpımını görüp düzeltir, onaylar ya da reddeder. Düzeltilen plaka Türk plaka kurallarından geçmezse kabul edilmez. Onay önce tespitin durumunu değiştiriyor, yalnızca onay bekleyen satırı: aynı tespit ikinci kez onaylanınca "zaten işlenmiş" dönüyor, kayıt iki kez açılmıyor (doğrudan denendi). Onaylanan aracın giriş saati görevlinin tıkladığı an değil, tespitin zamanı.
- Tasarım kararı: çift okuma koruması 2 dakikadan 18 saniyeye (0,3 dk) indirildi; 2 dakika, 10 dakikalık sunumda çıkışı göstermeye izin vermiyordu. Bedeli: tek kapılı Otomatik modda aynı araç 18 saniyeden geç tekrar okunursa çıkış sayılır. Kapı seçiliyse (GİRİŞ / ÇIKIŞ) mükerrer giriş ve kayıtsız çıkış uyarıları bunu yakalar.
- **[Ölçüm]** Uçtan uca demo (Emir'in bilgisayarı, gerçek YOLO26n + fast-plate-ocr, plakası çizilmiş 4 sentetik fotoğraf; plakalar hayali):

  | # | Kapı | Fotoğraf | Sonuç | Veritabanı |
  |---|---|---|---|---|
  | 1 | Otomatik | iki araç | GİRİŞ 25 ERZ 123; arka plandaki plaka işlenmedi | kayıt açıldı |
  | 2 | (sadece kapı seçimi değişti) | | değişiklik yok | yeni satır yok |
  | 3 | GİRİŞ | aynı araç | "zaten içeride" uyarısı (mükerrer giriş) | kayıt açılmadı |
  | 4 | Otomatik | aynı araç | "az önce giriş yaptı" (çift okuma koruması) | kayıt açılmadı |
  | 5 | Otomatik | bulanık plaka | OCR "84AB123" (geçersiz) → onay kuyruğu; geçersiz düzeltme reddedildi, "34 AB 1234" onaylandı | ONAYLANDI, kayıt açıldı |
  | 6 | ÇIKIŞ | içeride olmayan araç | "kayıtsız çıkış" uyarısı | kayıt kapanmadı |
  | 7 | ÇIKIŞ (2 dk sonra) | 25 ERZ 123 | ÇIKIŞ, 1 saat, 10,00 TL | kayıt, girişteki ve çıkıştaki tespite bağlı |

- **[Ölçüm]** Tahmin sekmesi: otopark ve gün seçilip gerçek değer ile üç modelin tahmini (araç sayısı) aynı grafikte; o günün model başına ortalama hatası; verinin Birmingham'dan geldiği ve lisansı sayfada yazıyor. Model karşılaştırma tabloları `model_metrikleri`'nden, her modelin son test çalıştırması (tespit, OCR, uçtan uca, tahmin).
- **[Ölçüm]** Görünüm: açık renkli, az renkli tema (`.streamlit/config.toml`); yazı tipi dosyaları repoda (IBM Plex Sans, SIL OFL 1.1), sınıfta internet olmasa da arayüz aynı görünür.
- **[Ölçüm]** Gizlilik: onaya düşen plakaların kırpımları `app/onay_kirpimlari/` içinde ve git dışında.

## 12. Gerçek dünya testi (`ocr/evaluate_realworld.py`, `results/realworld/`)

- **[Ölçüm]** Veri: son bir haftada (5 Aralık 2026 itibarıyla) yayımlanmış araç ilanlarının ekran görüntüleri, 13 fotoğraf, 8 araç (5 otomobil önden ve arkadan, 2 traktör, 1 arazi aracı). fast-plate-ocr'ın hazır modeli bu fotoğraflardan önce yayımlandığı için onları görmüş olamaz; YOLO26n de yalnızca Roboflow setleriyle eğitildi. Fotoğraflar ve plakalar repoda değil (`realworld/`, git dışı); sunumda plakalar bulanık (`--blur`), ilan numarası filigranları kırpılır.
- **[Ölçüm]** Arayüzle aynı kod (`PlateReader` + `gate_reading`, fotoğraf başına kapıdaki aracın plakası): 11 doğru, 0 yanlış, 2 onaya, 0 kaçırılan.
- **[Ölçüm]** Onaya düşen ikisi de traktör: birinde OCR bir rakamı yanlış okudu ama güveni 0,59 (< 0,70) olduğu için yanlış kayıt açılmadı, onay kuyruğuna gitti; diğeri eğik açıdan küçük ve kirli plaka, geçerli plaka çıkmadı. Yani okunamayan plakada sistem kayıt açmak yerine insana soruyor.
- **[Ölçüm]** Fotoğraf başına ortanca süre 29,6 ms (RTX 4060, YOLO + OCR).
- Sınırlama: örnek küçük (13 fotoğrafta bir fotoğraf ≈ %8) ve aynı aracın iki fotoğrafı birbirinden bağımsız değil; ilan fotoğrafları gündüz, yakın ve temiz, bir kapı kamerasının göreceğinden kolay. Sonuç "test setindeki başarı ezberden gelmiyor" yorumunu destekler, hata oranını kanıtlamaz.

---

## Kaynaklar

1. Jocher ve ark., *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*, arXiv:2606.03748 (2026). https://arxiv.org/abs/2606.03748
2. *Ultralytics YOLO Evolution: An Overview of YOLO26, YOLO11, YOLOv8, and YOLOv5*, arXiv:2510.09653. https://arxiv.org/abs/2510.09653
3. *YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection*, arXiv:2509.25164. https://arxiv.org/abs/2509.25164
4. ankandrew, *fast-plate-ocr: Fast & Lightweight License Plate OCR* (sürüm 1.1.0, MIT). https://github.com/ankandrew/fast-plate-ocr
5. Stolfi, D., *Parking Birmingham* [veri seti], UCI Machine Learning Repository (2017), CC BY 4.0. https://doi.org/10.24432/C51K5Z
6. Box, G. E. P., Jenkins, G. M., *Time Series Analysis: Forecasting and Control*, Holden-Day (1970).
7. Chen, T., Guestrin, C., *XGBoost: A Scalable Tree Boosting System*, KDD 2016. https://doi.org/10.1145/2939672.2939785
8. Lundberg, S. M., Lee, S.-I., *A Unified Approach to Interpreting Model Predictions*, NeurIPS 2017. https://arxiv.org/abs/1705.07874
