"""Estimasi harga penawaran rumah Bandung Raya (model XGBoost, data listing 99.co)."""

import warnings
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", message="X does not have valid feature names")

MODEL_PATH = Path(__file__).parent / "model_harga_rumah_bdg.joblib"
XGB_PATH = Path(__file__).parent / "model_xgb.json"

st.set_page_config(page_title="Estimasi Harga Rumah Bandung Raya", page_icon="🏠", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp input, .stApp button, .stApp td, .stApp th, .stApp li,
.hero, .hero div, .hero p, .listing, .listing div, .listing span, .mini, .mini div, .mini span { font-family: 'Inter', sans-serif; }
.stApp h2, .stApp h3 { color: #14224F; font-weight: 700; }
.block-container { padding-top: 5rem; max-width: 1200px; }
[data-testid="stMetricValue"] { color: #14224F; font-weight: 700; }

.hero { background: linear-gradient(135deg, #0F1E4A 0%, #1B2F6E 100%);
        border-radius: 20px; padding: 34px 40px; margin-bottom: 24px; }
.hero .judul { color: #fff; font-size: 2rem; font-weight: 700; line-height: 1.2; margin: 0 0 12px 0; }
.hero .garis { width: 56px; height: 4px; border-radius: 2px; background: #F26B1D; margin-bottom: 12px; }
.hero .sub { color: #D5DCF0; font-size: 1rem; margin: 0; }

.listing, .mini { background: #fff; border: 1px solid #DCE1EE; border-radius: 16px;
                  box-shadow: 0 2px 10px rgba(20,34,79,.08); }
.listing { padding: 20px 22px; }
.mini { padding: 16px 16px 14px; min-height: 150px; }
.mini.sel { border: 2px solid #F26B1D; }
.tags { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
.tag { background: #FFF1E6; color: #B84A0B; border-radius: 8px; padding: 4px 10px;
       font-size: .85rem; font-weight: 500; }
.price { font-size: 1.75rem; font-weight: 700; color: #14224F; line-height: 1.2; }
.price small { font-size: .8rem; font-weight: 500; color: #6B7491; margin-left: 6px; }
.cicilan { display: inline-block; margin: 10px 0 12px; padding: 5px 10px; background: #FFF1E6;
           border-radius: 8px; color: #B84A0B; font-size: .9rem; text-decoration: underline; }
.ltitle { font-weight: 600; color: #14224F; font-size: 1.05rem; }
.specs { display: flex; gap: 16px; flex-wrap: wrap; margin-top: 10px; color: #34415F; font-size: .95rem; }
.mname { font-weight: 600; color: #14224F; margin-bottom: 4px; }
.mprice { font-size: 1.25rem; font-weight: 700; color: #14224F; }
.msub { color: #6B7491; font-size: .85rem; margin-top: 8px; }
.badge { display: inline-block; border-radius: 8px; padding: 3px 9px; font-size: .8rem;
         font-weight: 600; margin-top: 8px; }
.badge.murah { background: #D9F5EA; color: #0F7A55; }
.badge.mahal { background: #FDE4E1; color: #A12B1F; }
.badge.dipilih { background: #D9560B; color: #fff; }
.badge.setara { background: #EEF1F8; color: #14224F; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------- Utilitas ----------
@st.cache_resource
def muat_bundle():
    """Metadata + preprocessor dari joblib, model XGBoost dari format JSON bawaan XGBoost."""
    bundle = joblib.load(MODEL_PATH)
    xgb = XGBRegressor()
    xgb.load_model(XGB_PATH)
    bundle["xgb"] = xgb
    return bundle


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


def prediksi_rupiah(bundle, perumahan, lt, lb, kt, km):
    x = buat_input(bundle, perumahan, lt, lb, kt, km)
    hasil = float(bundle["xgb"].predict(bundle["preprocessor"].transform(x))[0]) * bundle["multiplier_rupiah"]
    return max(hasil, 0.0)


def cari_pembanding(ref, lt, lb, kt, km, toleransi=0.20):
    return ref[
        ref["Luas_Tanah"].between(lt * (1 - toleransi), lt * (1 + toleransi))
        & ref["Luas_Bangunan"].between(lb * (1 - toleransi), lb * (1 + toleransi))
        & ref["Kamar_Tidur"].eq(kt)
        & ref["Kamar_Mandi"].eq(km)
    ]


def cek_rentang(ref, lt, lb, kt, km):
    """Peringatan jika input di luar rentang data training kawasan tersebut."""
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


def kartu_listing(perumahan, estimasi, cicilan, lt, lb, kt, km):
    return (
        '<div class="listing">'
        f'<div class="tags"><span class="tag">Rumah</span><span class="tag">{perumahan}</span></div>'
        f'<div class="price">{harga_ringkas(estimasi)}<small>estimasi harga penawaran</small></div>'
        f'<div class="cicilan">Cicilan mulai Rp {angka_id(cicilan / 1e6, 2)} juta/bulan</div>'
        f'<div class="ltitle">Rumah {lt} m² di {perumahan}</div>'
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
        f'<div class="mname">{nama}</div>'
        f'<div class="mprice">{harga_ringkas(estimasi)}</div>'
        f'{badge}'
        f'<div class="msub">{n_serupa} listing serupa</div>'
        '</div>'
    )


# ---------- Muat model ----------
for berkas in (MODEL_PATH, XGB_PATH):
    if not berkas.exists():
        st.error(f"File model tidak ditemukan: {berkas.name}. "
                 "Letakkan di folder yang sama dengan app.py.")
        st.stop()

bundle = muat_bundle()
ref_all = bundle["train_reference"]
daftar = bundle["daftar_perumahan"]
err_kawasan = {r["Perumahan"]: r for r in bundle["error_perumahan"]}
skor = bundle["skor_final"]

# ---------- Header ----------
st.markdown(
    '<div class="hero">'
    '<div class="judul">Berapa harga wajar rumah di Bandung Raya?</div>'
    '<div class="garis"></div>'
    '<p class="sub">Masukkan spesifikasi rumah dan dapatkan estimasi harga penawarannya. '
    'Bukan harga transaksi dan bukan penilaian resmi.</p>'
    '</div>',
    unsafe_allow_html=True,
)

tab_prediksi, tab_model = st.tabs(["Prediksi harga", "Tentang model"])

# ====================== TAB PREDIKSI ======================
with tab_prediksi:
    kiri, kanan = st.columns([1, 1.3], gap="large")

    with kiri:
        st.subheader("Spesifikasi rumah")
        perumahan = st.selectbox("Perumahan", daftar, index=daftar.index("Summarecon Bandung"))
        lt = st.number_input("Luas tanah (m²)", min_value=20, max_value=3000, value=120, step=5)
        lb = st.number_input("Luas bangunan (m²)", min_value=20, max_value=2000, value=132, step=5)
        c1, c2 = st.columns(2)
        kt = c1.number_input("Kamar tidur", min_value=1, max_value=20, value=3, step=1)
        km = c2.number_input("Kamar mandi", min_value=1, max_value=20, value=2, step=1)
        with st.expander("Atur simulasi cicilan KPR"):
            dp = st.slider("Uang muka (DP, %)", 0, 50, 20, step=5)
            tenor = st.slider("Tenor (tahun)", 5, 30, 20)
            bunga = st.slider("Bunga per tahun (%)", 3.0, 12.0, 7.0, step=0.25)
            st.caption("Asumsi umum untuk simulasi, bukan penawaran bank. Sesuaikan dengan skema KPR yang dipakai.")
        st.caption("Hasil diperbarui otomatis setiap input diubah.")

    ref = ref_all[ref_all["Perumahan"] == perumahan]

    with kanan:
        st.subheader("Hasil estimasi")
        estimasi = prediksi_rupiah(bundle, perumahan, lt, lb, kt, km)
        p90 = err_kawasan[perumahan]["P90_Abs_Error"] * bundle["multiplier_rupiah"]
        cicilan = cicilan_bulanan(estimasi, dp, tenor, bunga)

        st.markdown(kartu_listing(perumahan, estimasi, cicilan, lt, lb, kt, km), unsafe_allow_html=True)
        st.caption(f"Perkiraan tepatnya {rupiah(estimasi)}")
        st.write(f"Kisaran wajar: **{miliar(max(estimasi - p90, 0))}** sampai **{miliar(estimasi + p90)}**")
        st.caption(
            f"Kisaran memakai galat P90 pada data uji {perumahan} (±{miliar(p90)}). "
            "Artinya 9 dari 10 prediksi uji meleset tidak lebih dari angka itu. "
            "Ini patokan kasar, bukan interval statistik terkalibrasi."
        )

        for pesan in cek_rentang(ref, lt, lb, kt, km):
            st.warning(pesan + " Estimasi bisa kurang dapat diandalkan.")

        serupa = cari_pembanding(ref, lt, lb, kt, km)
        st.markdown("**Listing serupa di data training**")
        if len(serupa) == 0:
            st.info("Tidak ada listing dengan spesifikasi mirip (luas ±20%, kamar sama persis) di kawasan ini.")
        else:
            st.write(f"{len(serupa)} listing, median penawaran **{miliar(serupa['Harga'].median())}**.")
            if len(serupa) < 10:
                st.caption("Jumlah listing serupa kurang dari 10, jadi pembanding ini lemah.")

    st.divider()
    st.subheader("Bandingkan dengan perumahan lain")
    st.caption("Spesifikasi sama persis, hanya kawasannya yang diganti.")
    hasil_banding = []
    for nama in daftar:
        s = cari_pembanding(ref_all[ref_all["Perumahan"] == nama], lt, lb, kt, km)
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
            "Listing serupa (jumlah)": [r["n"] for r in hasil_banding],
            "Median listing serupa (Rp miliar)": [r["median"] for r in hasil_banding],
        })
        st.dataframe(
            tabel_banding.style.format({
                "Estimasi model (Rp miliar)": fmt(2),
                "Median listing serupa (Rp miliar)": fmt(2),
            }, na_rep="-"),
            hide_index=True, width="stretch",
        )
    st.caption("Selisih antar kawasan belum tentu sebab-akibat: kualitas bangunan, akses, dan fasilitas "
               "tidak ada di data. Kawasan dengan listing serupa sedikit sebaiknya tidak dijadikan ranking.")

# ====================== TAB MODEL ======================
with tab_model:
    st.subheader(f"Model: {bundle['nama_model']}")
    st.write(
        "Model dilatih dari listing rumah dijual di 99.co (diambil 17–18 Desember 2026) untuk lima kawasan: "
        + ", ".join(daftar) + ". Input: kawasan, luas tanah, luas bangunan, kamar tidur, kamar mandi, "
        "dan rasio luas bangunan terhadap luas tanah. Target: harga penawaran."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("R² data uji", angka_id(skor["R2_Test"], 3))
    m2.metric("Rata-rata meleset (MAE)", f"Rp {angka_id(skor['MAE_Test'] * 1000, 0)} juta")
    m3.metric("MAPE data uji", f"{angka_id(skor['MAPE_%_Test'], 1)}%")
    m4.metric("Prediksi dalam ±20%", f"{angka_id(skor['Dalam_20%_Test'], 1)}%")
    st.caption("R² tinggi tidak berarti tiap rumah akurat. Untuk satu rumah, perhatikan MAE, kisaran wajar, "
               "dan jumlah listing serupa.")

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
        "Galat P90 (Rp juta)": ek["P90_Abs_Error"] * 1000,
    })
    st.dataframe(
        ek_tampil.style.format({"R²": fmt(3), "MAE (Rp juta)": fmt(0), "MAPE (%)": fmt(1),
                                "Dalam ±20% (%)": fmt(1), "Galat P90 (Rp juta)": fmt(0)}),
        hide_index=True, width="stretch",
    )

    st.markdown("**Batasan**")
    st.markdown(
        "- Ini estimasi **harga penawaran** saat data diambil, bukan harga transaksi dan bukan prediksi harga masa depan.\n"
        "- Data satu sumber (99.co) dan hanya dua hari pengambilan.\n"
        "- Tidak ada data kondisi, umur, fasilitas, atau alamat unit, sehingga tidak bisa dibedakan antar unit.\n"
        f"- Cakupan: {bundle['scope']}.\n"
        "- Spesifikasi di luar rentang data training akan diprediksi kurang andal.\n"
        "- Cicilan KPR hanya simulasi dari asumsi DP, tenor, dan bunga yang kamu atur, bukan penawaran bank."
    )