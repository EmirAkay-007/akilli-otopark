"""Streamlit arayüzü: plaka okuma (giriş / çıkış), onay kuyruğu, araç kayıtları, doluluk tahmini.

    streamlit run app/app.py

Streamlit her tıklamada script'i baştan sona yeniden çalıştırır. Bu yüzden fotoğraf yalnızca
"Plakayı oku ve işle" düğmesine basılan turda işlenir; sonuç session_state'te tutulur, sonraki
turlarda sadece gösterilir. Yoksa her tıklama aynı fotoğrafı yeniden kaydeder, çift okuma
koruması süresi geçince de aracı kendiliğinden çıkarır.
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ocr"))
sys.path.insert(0, str(ROOT / "database"))

from pipeline import PlateReader, gate_reading   # noqa: E402  ("from ocr.pipeline" çalışmaz: ocr/ paket değil)
from plate_rules import clean, is_valid, pretty  # noqa: E402
from veritabani import ParkingDatabase           # noqa: E402

CROP_DIR = ROOT / "app" / "onay_kirpimlari"   # onaya düşen plakaların kırpımı (okunabilir plaka: git dışı)
ROL = {"gate": "Kapıdaki araç", "background": "Arka plan, işlenmedi", "noise": "Gürültü, kaydedilmedi"}
GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
MODEL = {"yolo26n": "YOLO26n", "yolo11n": "YOLO11n", "easyocr": "EasyOCR", "tesseract": "Tesseract",
         "plateocr": "fast-plate-ocr", "yolo26n+plateocr": "YOLO26n + fast-plate-ocr",
         "naive": "Naif", "sarima": "SARIMA", "xgboost": "XGBoost"}
RENK = {"Gerçek": "#222222", "Naif": "#9E9E9E", "SARIMA": "#B07A3B", "XGBoost": "#A33A2C"}   # .streamlit/config.toml ile aynı
KUTU = {"ok": "#2E8540", "review": "#C88A2A", "background": "#A89F8C", "noise": "#6E6E6E"}   # fotoğraftaki çerçeveler
SECILEN = {"yolo26n", "plateocr", "xgboost"}
KIYAS = {   # görev: (başlık, [(metrik, sütun adı, biçim)]); değerler model_metrikleri'nden
    "detection": ("Plaka tespiti", [("precision", "Precision", "{:.3f}"), ("recall", "Recall", "{:.3f}"),
                                    ("mAP50_95", "mAP50-95", "{:.3f}"), ("cpu_total_ms", "CPU ms/görüntü", "{:.1f}")]),
    "ocr": ("Karakter okuma (OCR)", [("exact_rules", "Tam eşleşme", "{:.1%}"), ("cer_rules", "CER", "{:.3f}"),
                                     ("ms_median", "ms/plaka", "{:.1f}")]),
    "e2e": ("Uçtan uca", [("correct", "Doğru", "{:.1%}"), ("wrong", "Yanlış", "{:.1%}"),
                          ("review", "Onaya", "{:.1%}"), ("missed", "Kaçırılan", "{:.1%}")]),
    "realworld": ("Gerçek dünya testi (son bir haftanın ilan fotoğrafları)",
                  [("photos", "Fotoğraf", "{:.0f}"), ("correct", "Doğru", "{:.1%}"), ("wrong", "Yanlış", "{:.1%}"),
                   ("review", "Onaya", "{:.1%}"), ("missed", "Kaçırılan", "{:.1%}")]),
    "forecast": ("Doluluk tahmini (hata: doluluk oranının yüzde puanı)",
                 [("mae", "MAE", "{:.2f}"), ("rmse", "RMSE", "{:.2f}"), ("mape", "MAPE %", "{:.1f}")]),
}

st.set_page_config(page_title="Akıllı Otopark ve Plaka Tanıma", layout="wide")


@st.cache_resource(show_spinner="YOLO26n ve fast-plate-ocr yükleniyor...")
def load_reader():
    return PlateReader()


def saat(v):
    """Tablolarda tarih-saat: 05.12.2026 23:18:07; boşsa tire."""
    return "—" if v is None or pd.isna(v) else f"{v:%d.%m.%Y %H:%M:%S}"


def save_crop(image, box, tespit_id, pad=0.15):
    """Onaya düşen plakanın kırpımı: görevli plakayı görmeden düzeltemez."""
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    CROP_DIR.mkdir(exist_ok=True)
    image.crop((max(0, round(x1 - px)), max(0, round(y1 - py)),
                min(image.width, round(x2 + px)), min(image.height, round(y2 + py)))).save(CROP_DIR / f"{tespit_id}.jpg")


def process_photo(db, reader, image, kaynak, kapi):
    """Fotoğrafı bir kez işler: yalnızca kapıdaki aracın plakası tespitler tablosuna yazılır;
    okuma güvenliyse giriş/çıkış yapılır, değilse onay kuyruğuna düşer."""
    readings = reader.read(image)
    ana, roller = gate_reading(readings)   # kural ocr/pipeline.py içinde, testlerle ortak
    sonuc = {"kaynak": kaynak, "ms_det": reader.last_ms_det, "roller": roller, "tespit_id": None, "islem": None}
    if ana is not None:
        tespit_id = db.log_detection(kaynak=kaynak, bbox=ana.box, yolo_guven=ana.det_conf, ocr_ham=ana.raw,
                                     plaka=ana.plate, ocr_guven=ana.ocr_conf, kapi=kapi, status=ana.status)
        sonuc["tespit_id"] = tespit_id
        if ana.status == "ok":
            sonuc["islem"] = db.process_plate(ana.plate, kapi=kapi, tespit_id=tespit_id)
        else:
            save_crop(image, ana.box, tespit_id)
    cizili = image.copy()
    draw = ImageDraw.Draw(cizili)
    kalin = max(3, image.width // 160)   # ekranda küçültülünce de görünsün
    for r, rol in roller:
        renk = KUTU[r.status] if rol == "gate" else KUTU[rol]
        draw.rectangle(r.box, outline=renk, width=kalin if rol == "gate" else max(2, kalin // 2))
    sonuc["image"] = cizili
    return sonuc


def show_islem(res):
    islem = res.get("islem")
    if islem == "GIRIS":
        st.success(f"GİRİŞ: {pretty(res['plaka'])}, saat {res['zaman']}")
    elif islem == "CIKIS":
        st.info(f"ÇIKIŞ: {pretty(res['plaka'])}, {res['sure_saat']} saat, ücret {res['ucret']:.2f} TL")
    elif islem in ("UYARI", "YOKSAYILDI"):
        st.warning(res.get("mesaj"))
    else:
        st.error(res.get("mesaj"))


def show_result(sonuc):
    if sonuc is None:
        st.info("Fotoğraf yükleyip **Plakayı oku ve işle** düğmesine basın.")
        return
    st.subheader("Son okuma", anchor=False)
    if not sonuc["roller"]:
        st.warning("Görüntüde plaka bulunamadı.")
    elif sonuc["tespit_id"] is None:
        st.warning("Yalnızca gürültü bulundu (düşük güvenli kutu, geçerli plaka yok); kayıt açılmadı.")
    elif sonuc["islem"] is None:
        st.warning(f"Plaka güvenle okunamadı: tespit #{sonuc['tespit_id']} onay kuyruğuna gönderildi.")
    else:
        show_islem(sonuc["islem"])
    st.image(sonuc["image"], caption=f"{sonuc['kaynak']} · YOLO {sonuc['ms_det']:.0f} ms", width=640)
    for r, rol in sonuc["roller"]:
        gosterim = pretty(r.plate) if r.plate else "geçersiz / okunamadı"
        st.markdown(f"**{ROL[rol]}:** `{gosterim}` (OCR ham: `{r.raw}`)")
        st.caption(f"YOLO güveni %{r.det_conf * 100:.1f} · OCR güveni %{r.ocr_conf * 100:.1f} · OCR {r.ms_ocr:.1f} ms")


try:
    db = ParkingDatabase()
    status = db.get_occupancy_status()
except (Exception, SystemExit) as e:   # MySQL kapalı, .env eksik...
    st.error(f"Veritabanına bağlanılamadı: {e}")
    st.stop()
reader = load_reader()

st.title("Akıllı Otopark ve Plaka Tanıma (ANPR)", anchor=False)
st.caption(status.get("otopark_adi", ""))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Kapasite", status.get("toplam_kapasite", 0))
c2.metric("İçerideki araç", status.get("iceride", 0))
c3.metric("Boş yer", status.get("bos_yer", 0))
c4.metric("Doluluk", f"%{float(status.get('doluluk_orani', 0)):.0f}")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs(["Plaka Okuma (Giriş / Çıkış)", "Onay Kuyruğu",
                                  "Araç Kayıtları ve Doluluk", "Yoğunluk Tahmini ve Metrikler"])

# Plaka okuma: giriş / çıkış
with tab1:
    sol, sag = st.columns(2)
    with sol:
        kapi_secimi = st.radio("Kapı", ["Otomatik (içerideki duruma göre)", "GIRIS", "CIKIS"], horizontal=True)
        kapi = None if kapi_secimi.startswith("Otomatik") else kapi_secimi
        uploaded = st.file_uploader("Araç fotoğrafı", type=["jpg", "jpeg", "png"])
        image = None
        if uploaded is not None:
            try:
                image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")   # telefon fotoğrafı yan durmasın
            except Exception as e:
                st.error(f"Fotoğraf açılamadı: {e}")
        if st.button("Plakayı oku ve işle", type="primary", disabled=image is None):
            with st.spinner("YOLO26n ve OCR çalışıyor..."):
                st.session_state["son_okuma"] = process_photo(db, reader, image, uploaded.name, kapi)
            st.rerun()   # üstteki doluluk sayacı işlemden önce okundu; yeni turda güncel haliyle çizilsin
        if image is not None:
            st.image(image, caption="Yüklenen fotoğraf", width=320)
    with sag:
        show_result(st.session_state.get("son_okuma"))

# Onay kuyruğu
with tab2:
    st.subheader("Onay bekleyen tespitler", anchor=False)
    st.caption("Plaka güvenle okunamadığında kayıt açılmaz; görevli plakayı düzeltip onaylar ya da reddeder.")
    mesaj = st.session_state.pop("kuyruk_mesaj", None)
    if mesaj:
        show_islem(mesaj)
    bekleyenler = db.list_pending()
    if not bekleyenler:
        st.info("Onay bekleyen tespit yok.")
    for item in bekleyenler:
        tid = item["id"]
        with st.container(border=True):
            c_img, c_bilgi, c_plaka, c_onay, c_red = st.columns([2, 3, 2, 1, 1], vertical_alignment="center")
            kirpim = CROP_DIR / f"{tid}.jpg"
            if kirpim.exists():
                c_img.image(str(kirpim), width="stretch")
            else:
                c_img.caption("Kırpım yok")
            c_bilgi.markdown(f"**#{tid}** · {item['zaman']:%d.%m.%Y %H:%M:%S} · kapı: {item['kapi'] or 'otomatik'}")
            c_bilgi.caption(f"{item['kaynak']} · OCR ham: `{item['ocr_ham']}` · OCR güveni %{item['ocr_guven'] * 100:.1f}"
                            f" · YOLO güveni %{item['yolo_guven'] * 100:.1f}")
            duzeltilen = c_plaka.text_input("Plaka", value=item["plaka"] or item["ocr_ham"], key=f"plaka_{tid}",
                                            label_visibility="collapsed")
            if c_onay.button("Onayla", key=f"onay_{tid}", type="primary"):
                temiz = clean(duzeltilen)
                if is_valid(temiz):
                    st.session_state["kuyruk_mesaj"] = db.approve(tid, temiz)
                    st.rerun()
                else:
                    c_plaka.error("Geçerli bir Türk plakası değil")
            if c_red.button("Reddet", key=f"red_{tid}"):
                db.reject(tid)
                st.session_state["kuyruk_mesaj"] = {"islem": "UYARI", "mesaj": f"Tespit #{tid} reddedildi, kayıt açılmadı."}
                st.rerun()

# Araç kayıtları ve doluluk geçmişi
with tab3:
    sol, sag = st.columns([3, 2])
    with sol:
        st.subheader("Son araç hareketleri", anchor=False)
        kayitlar = db.fetch_table("SELECT id, plaka, giris_saati, cikis_saati, ucret, durum "
                                  "FROM arac_kayitlari ORDER BY id DESC LIMIT 50")
        if kayitlar:
            df = pd.DataFrame(kayitlar)
            df["plaka"] = df["plaka"].map(pretty)
            df["giris_saati"] = df["giris_saati"].map(saat)
            df["cikis_saati"] = df["cikis_saati"].map(saat)
            df["ucret"] = df["ucret"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}".replace(".", ","))
            df["durum"] = df["durum"].map({"ICERIDE": "İçeride", "CIKIS_YAPTI": "Çıktı"})
            df = df.rename(columns={"id": "No", "plaka": "Plaka", "giris_saati": "Giriş", "cikis_saati": "Çıkış",
                                    "ucret": "Ücret (TL)", "durum": "Durum"})
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.info("Henüz araç giriş-çıkış kaydı yok.")
        with st.expander("Son tespitler (tespitler tablosu)"):
            tespitler = db.fetch_table("SELECT id, zaman, kaynak, kapi, plaka, ocr_ham, ocr_guven, durum, "
                                       "onaylanan_plaka FROM tespitler ORDER BY id DESC LIMIT 50")
            if tespitler:
                df = pd.DataFrame(tespitler)
                df["zaman"] = df["zaman"].map(saat)
                df = df.rename(columns={"id": "No", "zaman": "Zaman", "kaynak": "Kaynak", "kapi": "Kapı",
                                        "plaka": "Plaka", "ocr_ham": "OCR ham", "ocr_guven": "OCR güveni",
                                        "durum": "Durum", "onaylanan_plaka": "Onaylanan"})
                st.dataframe(df.fillna("—"), width="stretch", hide_index=True)
            else:
                st.caption("Henüz tespit yok.")
    with sag:
        st.subheader("Doluluk geçmişi", anchor=False)
        loglar = db.fetch_table("SELECT kayit_zamani, doluluk_sayisi FROM (SELECT id, kayit_zamani, doluluk_sayisi "
                                "FROM doluluk_loglari ORDER BY id DESC LIMIT 100) son ORDER BY id")
        if loglar:
            # basamaklı çizgi: doluluk iki kayıt arasında sabit kalır, giriş/çıkış anında atlar
            grafik = alt.Chart(pd.DataFrame(loglar)).mark_line(interpolate="step-after", point=True, color="#222222").encode(
                x=alt.X("kayit_zamani:T", title="Saat", axis=alt.Axis(format="%H:%M:%S", tickCount=5, labelAngle=0)),
                y=alt.Y("doluluk_sayisi:Q", title="İçerideki araç", axis=alt.Axis(tickMinStep=1)))
            st.altair_chart(grafik, width="stretch")
        else:
            st.info("Doluluk geçmişi her giriş ve çıkıştan sonra yazılır; henüz kayıt yok.")

# Doluluk tahmini ve model karşılaştırması
with tab4:
    st.subheader("Ertesi günün doluluk tahmini", anchor=False)
    st.caption("Veri: UCI Parking Birmingham (Stolfi 2017, CC BY 4.0; ham veri Birmingham Belediyesi, UK OGL). "
               "Kendi otoparkımızın birkaç günlük kaydı model eğitmeye yetmediği için açık veri kullanıldı. "
               "Gösterilen: test dönemi (6-19 Aralık 2016), bir gün önceden yapılan tahminler, araç sayısı.")
    otoparklar = [r["otopark_kodu"] for r in
                  db.fetch_table("SELECT DISTINCT otopark_kodu FROM doluluk_tahminleri ORDER BY otopark_kodu")]
    if not otoparklar:
        st.info("`doluluk_tahminleri` boş: önce `python forecast/train_forecast.py` çalıştırılmalı.")
    else:
        gunler = [r["gun"] for r in
                  db.fetch_table("SELECT DISTINCT DATE(hedef_zaman) AS gun FROM doluluk_tahminleri ORDER BY gun")]
        c1, c2 = st.columns(2)
        otopark = c1.selectbox("Otopark", otoparklar)
        gun = c2.selectbox("Gün", gunler, format_func=lambda d: f"{d:%d.%m.%Y} {GUNLER[d.weekday()]}")
        df = pd.DataFrame(db.fetch_table(
            "SELECT model_adi, hedef_zaman, tahmin, gercek FROM doluluk_tahminleri "
            "WHERE otopark_kodu = %s AND DATE(hedef_zaman) = %s ORDER BY hedef_zaman", (otopark, gun)))
        tablo = df.pivot_table(index="hedef_zaman", columns="model_adi", values="tahmin").rename(columns=MODEL)
        tablo.insert(0, "Gerçek", df.groupby("hedef_zaman")["gercek"].first())
        tablo.index = tablo.index.strftime("%H:%M")
        st.line_chart(tablo, x_label="Saat", y_label="Araç sayısı", color=[RENK.get(c, "#808080") for c in tablo.columns])
        olculen = df.dropna(subset=["gercek"])
        if not olculen.empty:
            hata = (olculen["tahmin"] - olculen["gercek"]).abs().groupby(olculen["model_adi"]).mean()
            for col, (model, deger) in zip(st.columns(len(hata)), hata.items()):
                col.metric(f"{MODEL.get(model, model)}: bu günkü ortalama hata", f"{deger:.0f} araç")

    st.divider()
    st.subheader("Model karşılaştırması (test seti)", anchor=False)
    metrikler = db.fetch_table(
        """SELECT m.gorev, m.model_adi, m.metrik, m.deger
           FROM model_metrikleri m
           JOIN (SELECT gorev, model_adi, MAX(calisma_zamani) AS son
                 FROM model_metrikleri WHERE veri_bolumu = 'test' GROUP BY gorev, model_adi) s
             ON s.gorev = m.gorev AND s.model_adi = m.model_adi AND s.son = m.calisma_zamani
           WHERE m.veri_bolumu = 'test'""")
    if not metrikler:
        st.info("`model_metrikleri` tablosunda henüz kayıt yok.")
    else:
        df = pd.DataFrame(metrikler)
        for gorev, (baslik, sutunlar) in KIYAS.items():
            part = df[df["gorev"] == gorev].pivot_table(index="model_adi", columns="metrik", values="deger")
            if part.empty:
                continue
            goster = pd.DataFrame({ad: part[m].map(bicim.format) for m, ad, bicim in sutunlar if m in part.columns})
            goster.insert(0, "Seçilen", ["seçildi" if m in SECILEN else "" for m in part.index])
            goster.index = [MODEL.get(m, m) for m in part.index]
            st.markdown(f"**{baslik}**")
            st.dataframe(goster, width="stretch")
