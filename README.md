# Estimasi Harga Rumah Bandung Raya

Aplikasi web untuk memperkirakan **harga penawaran rumah** di lima perumahan Bandung Raya dari spesifikasinya: luas tanah, luas bangunan, jumlah kamar tidur, dan jumlah kamar mandi. Model machine learning (XGBoost) dilatih dari data listing 99.co, lalu dipasang ke aplikasi Streamlit yang memberi hasil secara langsung.

## Fitur

- **Prediksi harga langsung.** Ubah spesifikasi, hasil estimasi ikut berubah.
- **Kisaran wajar.** Estimasi ditemani kisaran yang dihitung dari galat historis model di kawasan yang dipilih.
- **Simulasi cicilan KPR.** Uang muka, tenor, dan bunga bisa diatur sendiri.
- **Pembanding listing serupa.** Menampilkan jumlah dan median harga listing dengan spesifikasi mirip di data latih.
- **Perbandingan antar perumahan.** Spesifikasi sama, kawasan berbeda, lengkap dengan selisihnya.
- **Peringatan di luar rentang data.** Aplikasi memberi tahu jika input tidak lazim untuk kawasan tersebut, karena estimasinya jadi kurang andal.
- **Halaman transparansi model.** Metrik train vs test, hasil validasi silang, dan error per kawasan ditampilkan terbuka.

## Data

| | |
|---|---|
| Sumber | Listing rumah dijual di 99.co (scraping, 17–18 Desember 2026) |
| Cakupan | Summarecon Bandung, Podomoro Park Bandung, Setra Duta, Kota Baru Parahyangan, Batununggal Indah |
| Ukuran | sekitar 4.250 listing bersih (3.382 data latih, 868 data uji) |
| Filter | Rumah dijual, harga Rp100 juta–50 miliar, luas tanah dan bangunan minimal 20 m², minimal 1 kamar tidur dan 1 kamar mandi |
| Target | Harga penawaran (Rp) |

Fitur model: perumahan, luas tanah, luas bangunan, kamar tidur, kamar mandi, dan rasio luas bangunan terhadap luas tanah.

## Model dan hasil

Tiga algoritma (XGBoost, LightGBM, CatBoost) dibandingkan dengan baseline median, lalu di-tuning dengan GridSearchCV. Data dibagi dengan `StratifiedGroupKFold` supaya listing dengan spesifikasi identik tidak tersebar ke data latih dan uji sekaligus. Model terpilih: **XGBoost** (`learning_rate=0.05`, `max_depth=5`, `n_estimators=400`, `reg_lambda=6`).

| Metrik | Train | Test |
|---|---|---|
| R² | 0,966 | 0,922 |
| MAE | Rp386 juta | Rp624 juta |
| MAPE | 10,6% | 16,0% |
| Prediksi dalam ±20% dari harga asli | 87,3% | 73,3% |

Validasi silang pada data latih: R² 0,883 dengan selisih train–validasi 0,086. Selisih R² train–test sebesar 0,043 menunjukkan model tidak overfitting berat. Detail per kawasan ada di tab **Tentang model** pada aplikasi.

## Batasan

- Hasilnya estimasi **harga penawaran** saat data diambil, bukan harga transaksi dan bukan prediksi harga di masa depan.
- Data berasal dari satu sumber dan dua hari pengambilan.
- Kondisi, umur bangunan, fasilitas, dan alamat unit tidak ada di data, sehingga dua rumah dengan spesifikasi sama dianggap sama.
- Akurasi berbeda antar kawasan. Misalnya Summarecon Bandung paling akurat (MAPE 12,0%), sedangkan Podomoro Park Bandung paling lemah (MAPE 21,2%).
- Spesifikasi di luar rentang data latih akan diprediksi kurang andal.
- Cicilan KPR hanya simulasi dari asumsi yang diatur pengguna, bukan penawaran bank.

