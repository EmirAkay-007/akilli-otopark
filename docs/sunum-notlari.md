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
- **[Doğrulanacak]** fast-plate-ocr'ın eğitim verisi açık kaynaklardan toplanmış; bizim Roboflow setlerimizi içerip içermediği bilinmiyor. İçeriyorsa test sonucu iyimserdir. Güncel ilan görüntüleriyle yapılacak gerçek dünya testi bunu kontrol edecek.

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
- **[Doğrulanacak]** Onay kuyruğu yükü: 166 fotoğrafta 70 gereksiz onay (~0,4/fotoğraf). Arayüzde "YOLO güveni < 0,4 ve geçerli plaka yok" kutular kuyruğa alınmayacak; bu kuralın kaçırdığı plaka val'de ölçülecek.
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

---

## Kaynaklar

1. Jocher ve ark., *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*, arXiv:2606.03748 (2026). https://arxiv.org/abs/2606.03748
2. *Ultralytics YOLO Evolution: An Overview of YOLO26, YOLO11, YOLOv8, and YOLOv5*, arXiv:2510.09653. https://arxiv.org/abs/2510.09653
3. *YOLO26: Key Architectural Enhancements and Performance Benchmarking for Real-Time Object Detection*, arXiv:2509.25164. https://arxiv.org/abs/2509.25164
4. ankandrew, *fast-plate-ocr: Fast & Lightweight License Plate OCR* (sürüm 1.1.0, MIT). https://github.com/ankandrew/fast-plate-ocr
5. Stolfi, D., *Parking Birmingham* [veri seti], UCI Machine Learning Repository (2017), CC BY 4.0. https://doi.org/10.24432/C51K5Z
