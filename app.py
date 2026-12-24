"""Estimasi harga penawaran rumah Bandung Raya (XGBoost, LightGBM, CatBoost; data listing 99.co)."""

import html
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", message="X does not have valid feature names")

# ---------------------------------------------------------------------------
# Pilihan warna: "pink-kuning", "pink-hijau", atau "hijau-biru".
# Kalau diganti, samakan juga 3 warna di .streamlit/config.toml (lihat README).
# ---------------------------------------------------------------------------
PALET = "pink-kuning"

PALET_DEF = {
    "pink-kuning": dict(hero1="#8E1752", hero2="#C42676", herosub="#FFF0F6", aksen="#FFC93C",
                        primer="#E0368A", teks="#3A1030", muted="#7B5A6D", tagbg="#FFF0F6",
                        tagfg="#A21B5C", chipbg="#FFF3C4", chipfg="#6B4E00", dipilih="#C2185B",
                        garis="#F3D5E3", lembut="#FFF0F6", bayang="rgba(142,23,82,.10)"),
    "pink-hijau": dict(hero1="#8E1752", hero2="#C42676", herosub="#FFF0F6", aksen="#2BB673",
                       primer="#E0368A", teks="#3A1030", muted="#7B5A6D", tagbg="#FFF0F6",
                       tagfg="#A21B5C", chipbg="#DDF7EA", chipfg="#0F6B43", dipilih="#C2185B",
                       garis="#F3D5E3", lembut="#FFF0F6", bayang="rgba(142,23,82,.10)"),
    "hijau-biru": dict(hero1="#0B5E50", hero2="#12829E", herosub="#E6F6FA", aksen="#4FB3F0",
                       primer="#0E8F7A", teks="#0F2E3D", muted="#557080", tagbg="#E3F6F1",
                       tagfg="#0B6B57", chipbg="#DFF0FA", chipfg="#0E5C85", dipilih="#0B7A67",
                       garis="#D3E8EE", lembut="#EAF7F4", bayang="rgba(11,94,80,.10)"),
}

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model_harga_rumah_bdg.joblib"
XGB_PATH = BASE / "model_xgb.json"
LGBM_PATH = BASE / "model_lgbm.txt"
CAT_PATH = BASE / "model_catboost.cbm"
IKLAN_PATH = BASE / "data_iklan.csv"

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]

st.set_page_config(page_title="Estimasi Harga Rumah Bandung Raya", page_icon="🏠", layout="wide")

CSS_STATIS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp input, .stApp button, .stApp td, .stApp th, .stApp li,
.hero, .hero div, .hero p, .listing, .listing div, .listing span, .mini, .mini div, .mini span,
.iklan, .iklan div, .iklan span, .iklan a,
.bh, .bh div, .bh a, .brand, .brand span { font-family: 'Inter', sans-serif; }
.stApp h2, .stApp h3 { color: var(--teks); font-weight: 700; }
.block-container { padding-top: 5rem; max-width: 1200px; }
[data-testid="stMetricValue"] { color: var(--teks); font-weight: 700; }

.hero { background: linear-gradient(135deg, var(--hero1) 0%, var(--hero2) 100%);
        border-radius: 20px; padding: 34px 40px; margin-bottom: 24px; }
.hero .judul { color: #fff; font-size: 2rem; font-weight: 700; line-height: 1.2; margin: 0 0 12px 0; }
.hero .garis { width: 56px; height: 4px; border-radius: 2px; background: var(--aksen); margin-bottom: 12px; }
.hero .sub { color: var(--herosub); font-size: 1rem; margin: 0; }

.listing, .mini, .iklan { background: #fff; border: 1px solid var(--garis); border-radius: 16px;
                          box-shadow: 0 2px 10px var(--bayang); }
.listing { padding: 20px 22px; }
.mini { padding: 16px 16px 14px; min-height: 150px; }
.mini.sel { border: 2px solid var(--primer); }
.iklan { padding: 16px 16px 14px; min-height: 230px; margin-bottom: 14px; }
.tags { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
.tag { background: var(--tagbg); color: var(--tagfg); border-radius: 8px; padding: 4px 10px;
       font-size: .85rem; font-weight: 500; }
.price { font-size: 1.75rem; font-weight: 700; color: var(--teks); line-height: 1.2; }
.price small { font-size: .8rem; font-weight: 500; color: var(--muted); margin-left: 6px; }
.cicilan { display: inline-block; margin: 6px 0 4px; padding: 6px 12px; background: var(--chipbg);
           border-radius: 8px; color: var(--chipfg); font-size: 1rem; font-weight: 600; }
.ltitle { font-weight: 600; color: var(--teks); font-size: 1.05rem; }
.specs { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 10px; color: var(--teks); font-size: .95rem; }
.mname { font-weight: 600; color: var(--teks); margin-bottom: 4px; }
.mprice { font-size: 1.25rem; font-weight: 700; color: var(--teks); }
.msub { color: var(--muted); font-size: .85rem; margin-top: 8px; }
.inama { font-weight: 600; color: var(--teks); font-size: .98rem; line-height: 1.3; margin: 8px 0 2px; }
.iloc { color: var(--muted); font-size: .85rem; margin-bottom: 6px; }
.ihrg { font-weight: 700; color: var(--teks); font-size: 1.15rem; }
.badge { display: inline-block; border-radius: 8px; padding: 3px 9px; font-size: .8rem;
         font-weight: 600; margin-top: 8px; }
.badge.murah { background: #D9F5EA; color: #0F7A55; }
.badge.mahal { background: #FDE4E1; color: #A12B1F; }
.badge.dipilih { background: var(--dipilih); color: #fff; }
.badge.setara { background: var(--lembut); color: var(--teks); }
.stApp a.lihat { display: inline-block; margin-top: 10px; padding: 6px 12px; border-radius: 8px;
                 background: var(--dipilih); color: #fff !important; font-weight: 600;
                 font-size: .85rem; text-decoration: none; }
.stApp a.lihat:hover { filter: brightness(1.1); }

.brand { display: flex; align-items: center; gap: 10px; margin: 0 0 6px 2px; }
.brand span { font-weight: 750; font-size: 1.2rem; color: var(--hero1); letter-spacing: -.5px; }
.bh { position: relative; overflow: hidden; border-radius: 24px; padding: 44px 48px; min-height: 400px;
      background: linear-gradient(110deg, var(--hero1), var(--hero2)); color: #fff; }
.bh svg.ilus { position: absolute; right: 0; bottom: 0; height: 100%; width: 53%; }
.bh .salin { position: relative; max-width: 53%; }
.bh .alis { font-size: 11px; font-weight: 700; letter-spacing: 1.7px; text-transform: uppercase; color: var(--aksen); }
.bh .judul2 { font-size: clamp(34px, 3.8vw, 53px); line-height: 1.09; letter-spacing: -2px; font-weight: 800;
              margin: 14px 0; color: #fff; }
.bh .isi { color: var(--herosub); font-size: 16px; max-width: 460px; margin: 18px 0 25px; }
.stApp .bh a.cta { display: inline-block; background: var(--aksen); color: #1F0A17 !important; padding: 14px 21px;
                   border-radius: 11px; font-weight: 700; text-decoration: none; cursor: pointer; }
.stApp .bh a.cta b { margin-left: 22px; }
.stApp .bh a.cta:hover { filter: brightness(1.08); }
.stApp .bh a.tautan { color: #fff !important; margin-left: 14px; font-size: 14px; font-weight: 600;
                      text-decoration: none; cursor: pointer; }
.stApp .bh a.tautan:hover { text-decoration: underline; }
@media (max-width: 830px) { .bh { padding: 30px; } .bh svg.ilus { width: 51%; } }
@media (max-width: 600px) {
  .bh { padding: 25px 22px 170px; min-height: 0; }
  .bh svg.ilus { height: 176px; width: 100%; }
  .bh .salin { max-width: 100%; }
  .bh .isi { font-size: 14px; margin: 12px 0 18px; }
  .bh .judul2 { letter-spacing: -1px; }
}
"""
_root = ":root{" + "".join(f"--{k}:{v};" for k, v in PALET_DEF[PALET].items()) + "}"
st.markdown(f"<style>{_root}{CSS_STATIS}</style>", unsafe_allow_html=True)


# ---------- Utilitas ----------
@st.cache_resource
def muat_bundle():
    """Metadata + preprocessor dari joblib; tiap model dimuat dari format aslinya."""
    bundle = joblib.load(MODEL_PATH)
    xgb = XGBRegressor()
    xgb.load_model(XGB_PATH)
    cat = CatBoostRegressor()
    cat.load_model(str(CAT_PATH))
    bundle["models"] = {
        "XGBoost": xgb,
        "LightGBM": lgb.Booster(model_file=str(LGBM_PATH)),
        "CatBoost": cat,
    }
    return bundle


@st.cache_data
def muat_iklan():
    return pd.read_csv(IKLAN_PATH)


def angka_id(x, desimal=2):
    """Format angka gaya Indonesia: 1.234,56"""
    return f"{x:,.{desimal}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt(desimal):
    """Pemformat angka gaya Indonesia untuk tabel."""
    return lambda v: angka_id(v, desimal)


def rupiah(x):
    return "Rp " + angka_id(x, 0)


def miliar(x):
    return f"Rp {angka_id(x / 1e9, 2)} miliar"


def harga_ringkas(x):
    """Gaya 99.co: 'Rp 3,3 Miliar' atau 'Rp 850 Juta'."""
    if x >= 1e9:
        v = round(x / 1e9, 1)
        teks = str(int(v)) if v == int(v) else angka_id(v, 1)
        return f"Rp {teks} Miliar"
    return f"Rp {angka_id(x / 1e6, 0)} Juta"


def tanggal_id(iso):
    try:
        t = pd.to_datetime(iso)
        return f"{t.day} {BULAN[t.month - 1]} {t.year}"
    except Exception:
        return "-"


def cicilan_bulanan(harga, dp_persen, tenor_tahun, bunga_persen):
    """Cicilan anuitas per bulan (simulasi, bukan penawaran bank)."""
    pokok = harga * (1 - dp_persen / 100)
    n = int(tenor_tahun * 12)
    m = bunga_persen / 100 / 12
    if m == 0:
        return pokok / n
    return pokok * m / (1 - (1 + m) ** -n)


def buat_input(bundle, perumahan, lt, lb, kt, km):
    """Susun input persis seperti saat training (nama kolom + Rasio_LB_LT)."""
    x = pd.DataFrame([{
        "Perumahan": perumahan,
        "Luas_Tanah": lt,
        "Luas_Bangunan": lb,
        "Kamar_Tidur": kt,
        "Kamar_Mandi": km,
    }])
    x["Rasio_LB_LT"] = x["Luas_Bangunan"] / x["Luas_Tanah"]
    return x[bundle["fitur_model"]]


def prediksi_semua(bundle, perumahan, lt, lb, kt, km):
    """Harga (Rp) dari tiga model untuk satu spesifikasi."""
    xt = bundle["preprocessor"].transform(buat_input(bundle, perumahan, lt, lb, kt, km))
    kali = bundle["multiplier_rupiah"]
    return {nama: max(float(m.predict(xt)[0]), 0.0) * kali for nama, m in bundle["models"].items()}


def prediksi_rupiah(bundle, perumahan, lt, lb, kt, km):
    return prediksi_semua(bundle, perumahan, lt, lb, kt, km)["XGBoost"]


def cari_pembanding(ref, lt, lb, kt, km, toleransi=0.20):
    return ref[
        ref["Luas_Tanah"].between(lt * (1 - toleransi), lt * (1 + toleransi))
        & ref["Luas_Bangunan"].between(lb * (1 - toleransi), lb * (1 + toleransi))
        & ref["Kamar_Tidur"].eq(kt)
        & ref["Kamar_Mandi"].eq(km)
    ]


def iklan_serupa(iklan, perumahan, lt, lb, kt, km, n=6):
    """Iklan di perumahan yang sama dengan spesifikasi paling mendekati input."""
    d = iklan[iklan["Perumahan"] == perumahan].copy()
    d["jarak"] = (
        (d["Luas_Tanah"] - lt).abs() / lt
        + (d["Luas_Bangunan"] - lb).abs() / lb
        + 0.15 * (d["Kamar_Tidur"] - kt).abs()
        + 0.15 * (d["Kamar_Mandi"] - km).abs()
    )
    return d.nsmallest(n, "jarak")


def cek_rentang(ref, lt, lb, kt, km):
    """Peringatan jika input di luar rentang data kawasan tersebut."""
    pesan = []
    rasio = lb / lt
    rasio_ref = ref["Luas_Bangunan"] / ref["Luas_Tanah"]
    for nama, nilai, kolom, satuan in [
        ("Luas tanah", lt, "Luas_Tanah", " m²"),
        ("Luas bangunan", lb, "Luas_Bangunan", " m²"),
        ("Kamar tidur", kt, "Kamar_Tidur", ""),
        ("Kamar mandi", km, "Kamar_Mandi", ""),
    ]:
        lo, hi = ref[kolom].min(), ref[kolom].max()
        if nilai < lo or nilai > hi:
            pesan.append(f"{nama} {nilai:g}{satuan} di luar rentang data kawasan ini "
                         f"({lo:g}–{hi:g}{satuan}).")
    if rasio < rasio_ref.min() or rasio > rasio_ref.max():
        pesan.append("Perbandingan luas bangunan terhadap luas tanah tidak lazim untuk kawasan ini.")
    return pesan


def kartu_listing(perumahan, estimasi, lt, lb, kt, km):
    return (
        '<div class="listing">'
        f'<div class="tags"><span class="tag">Rumah</span><span class="tag">{html.escape(perumahan)}</span></div>'
        f'<div class="price">{harga_ringkas(estimasi)}<small>estimasi harga penawaran</small></div>'
        f'<div class="ltitle" style="margin-top:10px">Rumah {lt} m² di {html.escape(perumahan)}</div>'
        f'<div class="specs"><span>🛏️ {kt}</span><span>🛁 {km}</span>'
        f'<span>LT {lt} m²</span><span>LB {lb} m²</span></div>'
        '</div>'
    )


def kartu_mini(nama, estimasi, n_serupa, terpilih, estimasi_terpilih):
    if terpilih:
        badge = '<span class="badge dipilih">Dipilih</span>'
    else:
        selisih = (estimasi - estimasi_terpilih) / estimasi_terpilih * 100
        if abs(selisih) < 0.5:
            badge = '<span class="badge setara">Setara</span>'
        elif selisih < 0:
            badge = f'<span class="badge murah">{angka_id(abs(selisih), 0)}% lebih murah</span>'
        else:
            badge = f'<span class="badge mahal">{angka_id(selisih, 0)}% lebih mahal</span>'
    kelas = "mini sel" if terpilih else "mini"
    return (
        f'<div class="{kelas}">'
        f'<div class="mname">{html.escape(nama)}</div>'
        f'<div class="mprice">{harga_ringkas(estimasi)}</div>'
        f'{badge}'
        f'<div class="msub">{n_serupa} iklan serupa</div>'
        '</div>'
    )


def kartu_model(nama, harga, utama, selisih_persen):
    if utama:
        badge = '<span class="badge dipilih">Model utama</span>'
    elif abs(selisih_persen) < 0.5:
        badge = '<span class="badge setara">Hampir sama dengan XGBoost</span>'
    else:
        tanda = "lebih tinggi" if selisih_persen > 0 else "lebih rendah"
        badge = f'<span class="badge setara">{angka_id(abs(selisih_persen), 1)}% {tanda} dari XGBoost</span>'
    kelas = "mini sel" if utama else "mini"
    return (
        f'<div class="{kelas}" style="min-height:120px">'
        f'<div class="mname">{nama}</div>'
        f'<div class="mprice">{harga_ringkas(harga)}</div>'
        f'{badge}'
        '</div>'
    )


def kartu_iklan(r, estimasi):
    nama = html.escape(str(r["Nama_Rumah"]))
    if len(nama) > 85:
        nama = nama[:82] + "..."
    link = str(r["Link"])
    tombol = ""
    if link.startswith("https://www.99.co/"):
        tombol = (f'<a class="lihat" href="{html.escape(link, quote=True)}" target="_blank" '
                  'rel="noopener noreferrer">Lihat iklan di 99.co ↗</a>')
    selisih = (r["Harga"] - estimasi) / estimasi * 100
    if abs(selisih) < 0.5:
        badge = '<span class="badge setara">Setara estimasi</span>'
    elif selisih < 0:
        badge = f'<span class="badge murah">{angka_id(abs(selisih), 0)}% di bawah estimasi</span>'
    else:
        badge = f'<span class="badge mahal">{angka_id(selisih, 0)}% di atas estimasi</span>'
    return (
        '<div class="iklan">'
        f'<div class="tags"><span class="tag">{html.escape(str(r["Perumahan"]))}</span></div>'
        f'<div class="ihrg">{harga_ringkas(r["Harga"])}</div>{badge}'
        f'<div class="inama">{nama}</div>'
        f'<div class="iloc">{html.escape(str(r["Lokasi"]))} · diperbarui {tanggal_id(r["Tanggal_Update"])}</div>'
        f'<div class="specs" style="margin-top:4px"><span>🛏️ {int(r["Kamar_Tidur"])}</span>'
        f'<span>🛁 {int(r["Kamar_Mandi"])}</span><span>LT {int(r["Luas_Tanah"])} m²</span>'
        f'<span>LB {int(r["Luas_Bangunan"])} m²</span></div>'
        f'{tombol}'
        '</div>'
    )


def iklan_harga_dekat(iklan, perumahan, estimasi, kecuali_link, n=3):
    """Iklan di perumahan yang sama dengan harga paling dekat ke estimasi (di luar iklan yang sudah tampil)."""
    d = iklan[(iklan["Perumahan"] == perumahan) & ~iklan["Link"].isin(kecuali_link)].copy()
    d["selisih"] = (d["Harga"] - estimasi).abs()
    return d.nsmallest(n, "selisih")


def tampilkan_iklan(df, estimasi):
    """Tampilkan iklan dalam baris berisi 3 kartu."""
    baris = list(df.iterrows())
    for awal in range(0, len(baris), 3):
        kolom = st.columns(3)
        for kol, (_, r) in zip(kolom, baris[awal:awal + 3]):
            kol.markdown(kartu_iklan(r, estimasi), unsafe_allow_html=True)


ILUSTRASI = " ".join("""
<svg class="ilus" viewBox="0 0 600 400" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
<defs><linearGradient id="bhsun" x2="0" y2="1"><stop stop-color="#ffdb88"/><stop offset="1" stop-color="#ff9878"/></linearGradient>
<pattern id="bhslats" width="8" height="8" patternUnits="userSpaceOnUse"><rect width="8" height="8" fill="#c9795f"/><path d="M0 0V8" stroke="#803b43" stroke-width="3"/></pattern>
<g id="bhtree"><ellipse cy="-57" rx="21" ry="57" fill="#591534"/><path d="M0 10V-90M0-37L13-61M0-53L-9-69" stroke="#b74e6b" stroke-width="2"/></g></defs>
<circle cx="433" cy="149" r="118" fill="url(#bhsun)"/>
<path fill="#dd6685" d="M35 291L201 145L252 171L326 108L445 198L549 101L600 116V400H35Z"/>
<path fill="#a22a58" d="M0 323L100 212L172 242L254 196L330 252L513 172L600 216V400H0Z"/>
<path d="M143 90q9-7 18 3q6-11 18-8M195 70q8-4 14 3q5-8 13-6" stroke="#ffd4c6" stroke-width="3" fill="none"/>
<path d="M0 400Q52 313 198 305L600 247V400" fill="#641636"/>
<use href="#bhtree" x="100" y="340"/><use href="#bhtree" x="550" y="307"/><use href="#bhtree" transform="translate(582 333) scale(1.5)"/>
<path fill="#ffdfbf" d="M152 336V230L397 201L514 240V335Z"/><path fill="#cb795f" d="M397 201L514 240V335H397Z"/>
<path fill="#ffe7cc" d="M185 242V157L345 110V237Z"/><path fill="#dd8974" d="M345 110L469 156V238L345 237Z"/>
<path d="M166 166V151L345 96L485 149V162L345 119Z" fill="#421632"/>
<path fill="#57213a" d="M210 175L323 148V235L210 241Z"/><path d="M248 165V238M285 157V236" stroke="#ffa47a" stroke-width="4"/>
<path fill="url(#bhslats)" d="M364 143L448 174V235H364Z"/>
<path d="M124 250V237L398 213L531 240V254L398 234Z" fill="#44132e"/>
<rect x="175" y="261" width="118" height="75" fill="#703049"/><path d="M214 261V336M254 261V336" stroke="#ffca91" stroke-width="4"/>
<rect x="319" y="252" width="51" height="84" fill="#8b4144"/><rect x="327" y="258" width="35" height="78" fill="url(#bhslats)"/><rect x="412" y="257" width="91" height="79" fill="#592138"/>
<path d="M96 339H533L600 400H0Z" fill="#42152f"/><path d="M313 337H378L322 400H157Z" fill="#dd8b80"/><path d="M297 344H374M277 354H364M251 366H353" stroke="#663044" stroke-width="4"/>
<g fill="#892448"><circle cx="131" cy="337" r="33"/><circle cx="173" cy="345" r="26"/><circle cx="485" cy="353" r="31"/><circle cx="539" cy="350" r="46"/><circle cx="599" cy="353" r="63"/></g>
</svg>
""".split())

LOGO = (
    '<svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true">'
    '<rect width="36" height="36" rx="11" style="fill:var(--dipilih)"/>'
    '<path d="M7 18L18 9L29 18M11 17V27H25V17" fill="none" stroke="white" stroke-width="2.6"/>'
    '<path d="M18 21V27" stroke="#ffd17f" stroke-width="4"/></svg>'
)

HERO_BERANDA = (
    '<div class="bh">' + ILUSTRASI +
    '<div class="salin">'
    '<div class="alis">Bandung Raya &nbsp;/&nbsp; 5 kawasan</div>'
    '<div class="judul2">Eksplorasi harga<br>hunian impianmu</div>'
    '<div class="isi">Masukkan spesifikasi rumah untuk melihat estimasi harga penawaran '
    'dan membandingkan lima kawasan.</div>'
    '<a class="cta go-1" href="#" role="button">Cek harga rumah <b>→</b></a>'
    '<a class="tautan go-2" href="#" role="button">Cara kerja model</a>'
    '</div></div>'
)


# ---------- Muat model dan data ----------
for berkas in (MODEL_PATH, XGB_PATH, LGBM_PATH, CAT_PATH, IKLAN_PATH):
    if not berkas.exists():
        st.error(f"File tidak ditemukan: {berkas.name}. Letakkan di folder yang sama dengan app.py.")
        st.stop()

bundle = muat_bundle()
iklan = muat_iklan()
daftar = bundle["daftar_perumahan"]
err_kawasan = {r["Perumahan"]: r for r in bundle["error_perumahan"]}
skor = bundle["skor_final"]

# ---------- Header ----------
st.markdown(f'<div class="brand">{LOGO}<span>Hunian Bandung Raya</span></div>', unsafe_allow_html=True)

tab_beranda, tab_prediksi, tab_model = st.tabs(["Beranda", "Prediksi harga", "Di balik prediksi"])

# ====================== TAB BERANDA ======================
with tab_beranda:
    st.markdown(HERO_BERANDA, unsafe_allow_html=True)

# ====================== TAB PREDIKSI ======================
with tab_prediksi:
    st.markdown(
        '<div class="hero">'
        '<div class="judul">Berapa Harga Hunian Impianmu?</div>'
        '<div class="garis"></div>'
        '<p class="sub">Eksplorasi estimasi harga rumah berdasarkan lokasi dan spesifikasi pilihanmu.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    kiri, kanan = st.columns([1, 1.3], gap="large")

    with kiri:
        st.subheader("Spesifikasi rumah")
        perumahan = st.selectbox("Perumahan", daftar, index=daftar.index("Summarecon Bandung"))
        lt = st.number_input("Luas tanah (m²)", min_value=20, max_value=3000, value=120, step=5)
        lb = st.number_input("Luas bangunan (m²)", min_value=20, max_value=2000, value=132, step=5)
        c1, c2 = st.columns(2)
        kt = c1.number_input("Kamar tidur", min_value=1, max_value=20, value=3, step=1)
        km = c2.number_input("Kamar mandi", min_value=1, max_value=20, value=2, step=1)
        st.caption("Hasil diperbarui otomatis setiap input diubah.")

    ref = iklan[iklan["Perumahan"] == perumahan]
    semua = prediksi_semua(bundle, perumahan, lt, lb, kt, km)
    estimasi = semua["XGBoost"]

    with kanan:
        st.subheader("Hasil estimasi")
        st.markdown(kartu_listing(perumahan, estimasi, lt, lb, kt, km), unsafe_allow_html=True)
        st.caption(f"Perkiraan tepatnya {rupiah(estimasi)}. Ini estimasi harga penawaran, "
                   "bukan harga transaksi dan bukan penilaian resmi.")

        for pesan in cek_rentang(ref, lt, lb, kt, km):
            st.warning(pesan + " Estimasi bisa kurang dapat diandalkan.")

        st.markdown("#### Simulasi cicilan KPR")
        k1, k2, k3 = st.columns(3)
        dp = k1.slider("Uang muka (%)", 0, 50, 20, step=5)
        tenor = k2.slider("Tenor (tahun)", 5, 30, 20)
        bunga = k3.slider("Bunga/tahun (%)", 3.0, 12.0, 7.0, step=0.25)
        cicilan = cicilan_bulanan(estimasi, dp, tenor, bunga)
        st.markdown(f'<div class="cicilan">Cicilan mulai Rp {angka_id(cicilan / 1e6, 2)} juta/bulan</div>',
                    unsafe_allow_html=True)
        st.caption(f"Pinjaman {rupiah(estimasi * (1 - dp / 100))} untuk {tenor} tahun. "
                   "Asumsi umum untuk simulasi, bukan penawaran bank.")

    # ---- Iklan serupa ----
    st.divider()
    st.subheader(f"Iklan dengan spesifikasi mirip di {perumahan}")
    serupa = cari_pembanding(ref, lt, lb, kt, km)
    if len(serupa) == 0:
        st.info("Tidak ada iklan dengan spesifikasi sangat mirip (luas ±20%, kamar sama persis) di kawasan ini. "
                "Iklan di bawah adalah yang paling mendekati.")
    else:
        st.write(f"{len(serupa)} iklan berspesifikasi serupa, median harga penawaran "
                 f"**{miliar(serupa['Harga'].median())}**.")
        if len(serupa) < 10:
            st.caption("Jumlah iklan serupa kurang dari 10, jadi pembanding ini lemah.")

    terdekat = iklan_serupa(iklan, perumahan, lt, lb, kt, km, n=6)
    tampilkan_iklan(terdekat, estimasi)

    st.markdown("#### Iklan dengan harga mendekati estimasi")
    st.caption(f"Tiga iklan di {perumahan} yang harganya paling dekat dengan estimasi {harga_ringkas(estimasi)}, "
               "apa pun spesifikasinya.")
    harga_dekat = iklan_harga_dekat(iklan, perumahan, estimasi, set(terdekat["Link"]), n=3)
    tampilkan_iklan(harga_dekat, estimasi)

    st.caption("Enam iklan pertama dipilih dari kemiripan luas tanah, luas bangunan, jumlah kamar tidur, dan jumlah "
               "kamar mandi di perumahan yang sama. Tiga iklan terakhir dipilih dari kedekatan harga dengan estimasi. "
               "Fasilitas tidak dipakai karena tidak ada di data. Data iklan diambil 17–18 Desember 2026, jadi iklan "
               "bisa sudah tidak tersedia atau harganya berubah. Tombol membuka halaman iklan asli di 99.co.")

    # ---- Bandingkan perumahan ----
    st.divider()
    st.subheader("Bandingkan dengan perumahan lain")
    st.caption("Spesifikasi sama persis, hanya kawasannya yang diganti.")
    hasil_banding = []
    for nama in daftar:
        s = cari_pembanding(iklan[iklan["Perumahan"] == nama], lt, lb, kt, km)
        hasil_banding.append({
            "nama": nama,
            "estimasi": prediksi_rupiah(bundle, nama, lt, lb, kt, km),
            "n": len(s),
            "median": (s["Harga"].median() / 1e9) if len(s) else None,
        })
    hasil_banding.sort(key=lambda r: r["estimasi"])

    kolom_kartu = st.columns(len(hasil_banding))
    for kol, r in zip(kolom_kartu, hasil_banding):
        kol.markdown(
            kartu_mini(r["nama"], r["estimasi"], r["n"], r["nama"] == perumahan, estimasi),
            unsafe_allow_html=True,
        )

    with st.expander("Lihat tabel perbandingan"):
        tabel_banding = pd.DataFrame({
            "Perumahan": [r["nama"] for r in hasil_banding],
            "Estimasi model (Rp miliar)": [r["estimasi"] / 1e9 for r in hasil_banding],
            "Iklan serupa (jumlah)": [r["n"] for r in hasil_banding],
            "Median iklan serupa (Rp miliar)": [r["median"] for r in hasil_banding],
        })
        st.dataframe(
            tabel_banding.style.format({
                "Estimasi model (Rp miliar)": fmt(2),
                "Median iklan serupa (Rp miliar)": fmt(2),
            }, na_rep="-"),
            hide_index=True, width="stretch",
        )

# ====================== TAB MODEL ======================
with tab_model:
    st.subheader(f"Model: {bundle['nama_model']}")
    st.write(
        "Model dilatih dari listing rumah dijual di 99.co (diambil 17–18 Desember 2026) untuk lima kawasan: "
        + ", ".join(daftar) + ". Input: kawasan, luas tanah, luas bangunan, kamar tidur, kamar mandi, "
        "dan rasio luas bangunan terhadap luas tanah. Target: harga penawaran."
    )
    st.write(
        "Tiga algoritma (XGBoost, LightGBM, CatBoost) dibandingkan dengan data dan pembagian yang sama. "
        "XGBoost dipilih karena error validasi silang (RMSE) terendah di antara algoritma yang memenuhi "
        "kriteria R² ≥ 0,85 dan selisih train–validasi ≤ 0,10. Hasil ketiganya untuk spesifikasi yang kamu isi "
        "ada di bawah ini."
    )

    st.markdown("**Perbandingan harga dari tiga model**")
    st.caption(f"Spesifikasi dari isian terakhir di tab Prediksi harga: {perumahan}, LT {lt} m², LB {lb} m², "
               f"{kt} kamar tidur, {km} kamar mandi. XGBoost adalah model utama aplikasi ini.")
    kolom_model = st.columns(3)
    for kol, (nama, harga) in zip(kolom_model, semua.items()):
        kol.markdown(
            kartu_model(nama, harga, nama == "XGBoost", (harga - estimasi) / estimasi * 100),
            unsafe_allow_html=True,
        )
    selisih_maks = max(semua.values()) - min(semua.values())
    st.caption(f"Selisih tertinggi dan terendah antar model: {miliar(selisih_maks)}. "
               "Semakin kecil selisihnya, semakin sepakat ketiga model.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² data uji", angka_id(skor["R2_Test"], 3))
    m2.metric("Rata-rata meleset (MAE)", f"Rp {angka_id(skor['MAE_Test'] * 1000, 0)} juta")
    m3.metric("MAPE data uji", f"{angka_id(skor['MAPE_%_Test'], 1)}%")
    m4.metric("Prediksi dalam ±20%", f"{angka_id(skor['Dalam_20%_Test'], 1)}%")
    st.caption("R² tinggi tidak berarti tiap rumah akurat. Untuk satu rumah, perhatikan MAE "
               "dan jumlah iklan serupa.")

    st.markdown("**Train vs test (cek good fitting)**")
    tabel = pd.DataFrame({
        "Metrik": ["R²", "MAE (Rp miliar)", "RMSE (Rp miliar)", "MAPE (%)", "Dalam ±20% (%)"],
        "Train": [skor["R2_Train"], skor["MAE_Train"], skor["RMSE_Train"],
                  skor["MAPE_%_Train"], skor["Dalam_20%_Train"]],
        "Test": [skor["R2_Test"], skor["MAE_Test"], skor["RMSE_Test"],
                 skor["MAPE_%_Test"], skor["Dalam_20%_Test"]],
    })
    st.dataframe(tabel.style.format({"Train": fmt(3), "Test": fmt(3)}),
                 hide_index=True, width="stretch")
    st.write(
        f"Selisih R² train–test {angka_id(skor['Gap_R2'], 3)}. Model belajar dengan baik di data latih "
        "dan hasilnya tetap tinggi di data uji, jadi tidak terindikasi overfitting berat. "
        "Error pada data uji tetap lebih besar daripada data latih, wajar untuk data yang belum pernah dilihat."
    )

    cv = bundle["skor_cv"]
    st.markdown("**Validasi silang 5 lipatan (data training)**")
    st.write(f"R² {angka_id(cv['R2_CV'], 3)} · MAE Rp {angka_id(cv['MAE_CV'] * 1000, 0)} juta · "
             f"RMSE Rp {angka_id(cv['RMSE_CV'] * 1000, 0)} juta · selisih R² train–validasi "
             f"{angka_id(cv['Gap_CV_R2'], 3)}")

    st.markdown("**Error per kawasan (data uji)**")
    ek = pd.DataFrame(bundle["error_perumahan"])
    ek_tampil = pd.DataFrame({
        "Perumahan": ek["Perumahan"],
        "Jumlah data uji": ek["N_Test"],
        "R²": ek["R2"],
        "MAE (Rp juta)": ek["MAE"] * 1000,
        "MAPE (%)": ek["MAPE_%"],
        "Dalam ±20% (%)": ek["Dalam_20%"],
    })
    format_kolom = {"R²": fmt(3), "MAE (Rp juta)": fmt(0), "MAPE (%)": fmt(1), "Dalam ±20% (%)": fmt(1)}
    st.dataframe(ek_tampil.style.format(format_kolom), hide_index=True, width="stretch")

    st.markdown("**Batasan**")
    st.markdown(
        "- Ini estimasi **harga penawaran** saat data diambil, bukan harga transaksi dan bukan prediksi harga masa depan.\n"
        "- Data satu sumber (99.co) dan hanya dua hari pengambilan.\n"
        "- Tidak ada data kondisi, umur, fasilitas, atau alamat unit, sehingga tidak bisa dibedakan antar unit.\n"
        f"- Cakupan: {bundle['scope']}.\n"
        "- Spesifikasi di luar rentang data training akan diprediksi kurang andal.\n"
        "- Cicilan KPR hanya simulasi dari asumsi DP, tenor, dan bunga yang kamu atur, bukan penawaran bank.\n"
        "- Iklan serupa berasal dari data yang diambil pada Desember 2026 dan bisa sudah tidak tersedia."
    )
# ---------- Tombol di Beranda: pindah ke tab yang dituju ----------
SKRIP_NAV = """
<script>
(function () {
  var doc = window.parent.document;
  if (doc.__navBeranda) { return; }
  doc.__navBeranda = true;
  doc.addEventListener("click", function (e) {
    var el = e.target.closest("a.go-1, a.go-2");
    if (!el) { return; }
    e.preventDefault();
    var tabs = doc.querySelectorAll('[role="tab"]');
    var i = el.classList.contains("go-1") ? 1 : 2;
    if (tabs[i]) { tabs[i].click(); window.parent.scrollTo({top: 0, behavior: "smooth"}); }
  });
})();
</script>
"""
try:
    if hasattr(st, "iframe"):
        st.iframe(SKRIP_NAV, height=1)
    else:
        import streamlit.components.v1 as components
        components.html(SKRIP_NAV, height=0)
except Exception:
    pass
