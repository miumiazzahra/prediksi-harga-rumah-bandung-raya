# Estimasi Harga Rumah Bandung Raya

Aplikasi web untuk memperkirakan **harga penawaran rumah** di lima perumahan Bandung Raya dari spesifikasinya: luas tanah, luas bangunan, jumlah kamar tidur, dan jumlah kamar mandi. Model machine learning dilatih dari data listing 99.co, lalu dipasang ke aplikasi Streamlit yang memberi hasil secara langsung.

## Fitur

- **Beranda** dengan banner sambutan dan tombol menuju halaman prediksi.
- **Prediksi harga langsung.** Ubah spesifikasi, hasil estimasi ikut berubah.
- **Simulasi cicilan KPR** tepat di bawah harga, dengan uang muka, tenor, dan bunga yang bisa diatur sendiri.
- **Perbandingan tiga model** (di tab Models). Spesifikasi yang sama diprediksi oleh XGBoost (model utama), LightGBM, dan CatBoost.
- **Iklan serupa.** Enam iklan dengan spesifikasi paling mirip dan tiga iklan dengan harga paling dekat ke estimasi, lengkap dengan harga, lokasi, dan tombol ke halaman iklannya di 99.co.
- **Perbandingan antar perumahan.** Spesifikasi sama, kawasan berbeda, lengkap dengan selisihnya.
- **Peringatan di luar rentang data.** Aplikasi memberi tahu jika input tidak lazim untuk kawasan tersebut.
- **Halaman Models** dengan grafik: pentingnya tiap fitur, akurasi prediksi, perbandingan akurasi lima kawasan, dan hasil tiga model, lengkap dengan metrik train vs test dan validasi silang.

## Data

| | |
|---|---|
| Sumber | Listing rumah dijual di 99.co (scraping, 17–18 Desember 2026) |
| Cakupan | Summarecon Bandung, Podomoro Park Bandung, Setra Duta, Kota Baru Parahyangan, Batununggal Indah |
| Ukuran | 4.250 listing bersih (3.382 data latih, 868 data uji) |
| Pembersihan | Hapus duplikat, iklan sewa dan lelang, harga di luar Rp100 juta–50 miliar, luas di bawah 20 m², dan iklan yang tidak sesuai kawasan |
| Target | Harga penawaran (Rp) |

Fitur model: perumahan, luas tanah, luas bangunan, kamar tidur, kamar mandi, dan rasio luas bangunan terhadap luas tanah.

## Model dan hasil

Tiga algoritma (XGBoost, LightGBM, CatBoost) dibandingkan dengan baseline median, lalu di-tuning dengan GridSearchCV. Data dibagi dengan `StratifiedGroupKFold` supaya listing dengan spesifikasi identik tidak tersebar ke data latih dan uji sekaligus. Model utama: **XGBoost** (`learning_rate=0.05`, `max_depth=5`, `n_estimators=220`, `reg_lambda=6`), dipilih karena error validasi silang (RMSE) terendah di antara algoritma yang memenuhi kriteria R² ≥ 0,85 dan selisih train–validasi ≤ 0,10.

| Metrik | Train | Test |
|---|---|---|
| R² | 0,953 | 0,924 |
| MAE | Rp453 juta | Rp628 juta |
| MAPE | 12,0% | 16,1% |
| Prediksi dalam ±20% dari harga asli | 84,0% | 71,4% |

Validasi silang pada data latih: R² 0,885 dengan selisih train–validasi 0,072. Selisih R² train–test sebesar 0,030 menunjukkan model tidak overfitting berat. Di data uji, LightGBM (R² 0,926) dan CatBoost (R² 0,916) memberi hasil yang mirip dengan XGBoost. Detail per kawasan ada di tab **Models** pada aplikasi.

## Batasan

- Hasilnya estimasi **harga penawaran** saat data diambil, bukan harga transaksi dan bukan prediksi harga di masa depan.
- Data berasal dari satu sumber dan dua hari pengambilan. Iklan yang ditampilkan bisa sudah tidak tersedia.
- Kondisi, umur bangunan, fasilitas, dan alamat unit tidak ada di data, sehingga dua rumah dengan spesifikasi sama dianggap sama.
- Akurasi berbeda antar kawasan. Summarecon Bandung paling akurat (MAPE 12,1%), sedangkan Podomoro Park Bandung paling lemah (MAPE 20,4%).
- Spesifikasi di luar rentang data latih akan diprediksi kurang andal.
- Cicilan KPR hanya simulasi dari asumsi yang diatur pengguna, bukan penawaran bank.
