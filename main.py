# ============================================================
# main.py - Aplikasi Web Streamlit Kelompok 8 (05TPLP013)
# Dataset  : Mall Customers (segmentasi pelanggan dengan K-Means)
# Isi      : Tentang dataset, EDA, PCA, K-Means & evaluasi, form prediksi segmen
# Jalankan : streamlit run main.py
# File yang dibutuhkan di folder yang sama: Mall_Customers.csv
# ============================================================

# ---------- 1. MEMANGGIL ALAT (library) ----------
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------- 2. PENGATURAN HALAMAN DAN WARNA PASTEL ----------
st.set_page_config(
    page_title="Segmentasi Pelanggan Mall (K-Means) - Kelompok 8",
    page_icon="🛍️",
    layout="wide",
)

SEED = 42
PINK, BLUE, LAV, INK = "#7FB3F0", "#A9CDF5", "#B7C4F2", "#3D4A66"
DEEP_PINK = "#3F7FD6"
# Warna tiap cluster (pastel), dipakai di semua grafik agar konsisten
PALET = ["#7FB3F0", "#9CC5F0", "#CDB8F0", "#9AD9C0", "#F7C98B",
         "#4F7FE0", "#8FD3E8", "#C5D88F", "#D8B08C", "#B0B7C9"]
WARNA_GENDER = {"Female": "#7FB3F0", "Male": "#2F5FA8"}

# Tampilan (CSS): latar putih bersih, sidebar pastel, kartu beraksen kiri, kotak callout
st.markdown(f"""
<style>
.stApp {{ background: linear-gradient(180deg, #FFFFFF 0%, #F5F9FF 100%); }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #F3F8FF 0%, #E8F2FF 100%); border-right: 1px solid #ECEFF7; }}
h1, h2, h3, h4 {{ color: {INK}; }}

/* Hero Banner */
.hero {{
    background: linear-gradient(120deg, #4F8FE0 0%, #98C1EE 100%);
    border-radius: 18px;
    padding: 30px 36px;
    margin-bottom: 10px;
    box-shadow: 0 6px 20px rgba(160, 185, 230, 0.25);
}}
.hero h1 {{ margin: 0 0 8px 0; font-size: 2.05rem; color: #FFFFFF !important; text-shadow: 0 1px 4px rgba(61,74,102,0.18); }}
.hero p {{ margin: 0; color: #FFFFFF; font-size: 1.02rem; opacity: 0.96; }}

.kredit-baris {{
    font-size: 0.85rem;
    color: #7A86A1;
    margin-bottom: 18px;
    padding-left: 4px;
}}

/* Kartu Angka Beraksen Kiri */
.kartu {{
    background: #FFFFFF;
    border-radius: 14px;
    padding: 16px 20px;
    border: 1px solid #EEF1F8;
    box-shadow: 0 3px 12px rgba(150, 175, 220, 0.16);
    height: 100%;
}}
.kartu .judul {{ font-size: 0.82rem; color: #7C89A6; margin-bottom: 4px; }}
.kartu .nilai {{ font-size: 1.85rem; font-weight: 700; color: {INK}; line-height: 1.2; }}
.kartu .ket {{ font-size: 0.78rem; color: #8A96B0; margin-top: 4px; }}
.kartu.pink {{ border-left: 5px solid {PINK}; }}
.kartu.biru {{ border-left: 5px solid {BLUE}; }}
.kartu.ungu {{ border-left: 5px solid {LAV}; }}

/* Kotak Callout Masalah Utama */
.callout {{
    background: #F2F7FF;
    border-left: 5px solid {DEEP_PINK};
    border-radius: 10px;
    padding: 16px 20px;
    margin: 14px 0 18px 0;
    border-top: 1px solid #D5E4FA;
    border-right: 1px solid #D5E4FA;
    border-bottom: 1px solid #D5E4FA;
}}
.callout .label {{
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: {DEEP_PINK};
    text-transform: uppercase;
    margin-bottom: 6px;
}}
.callout .isi {{
    font-size: 0.96rem;
    color: {INK};
    line-height: 1.55;
}}

/* Kartu Langkah / Alur */
.langkah {{
    background: #F6FAFF;
    border-radius: 14px;
    padding: 16px 18px;
    border: 1px solid #DCE8F8;
    height: 100%;
}}

/* Kartu Anggota (halaman Identitas) */
.anggota {{
    background: #FFFFFF;
    border-radius: 14px;
    padding: 20px 22px;
    border: 1px solid #EEF1F8;
    border-top: 5px solid {PINK};
    box-shadow: 0 3px 12px rgba(150, 175, 220, 0.16);
    text-align: center;
    height: 100%;
}}
.anggota .avatar {{
    width: 64px; height: 64px; border-radius: 50%;
    background: linear-gradient(135deg, #4F8FE0 0%, #98C1EE 100%);
    color: #FFFFFF; font-size: 1.5rem; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    margin: 0 auto 12px auto;
}}
.anggota .nama {{ font-size: 1.02rem; font-weight: 700; color: {INK}; }}
.anggota .nim {{ font-size: 0.9rem; color: #5B6A8C; margin-top: 4px; font-family: monospace; }}

/* Kotak Hasil Prediksi */
.hasil {{ border-radius: 18px; padding: 22px 26px; margin: 8px 0 14px 0; }}
.hasil h2 {{ margin: 0 0 4px 0; }}

/* Tombol & Tab */
.stButton > button[kind="primary"], .stDownloadButton > button, .stFormSubmitButton > button {{
    background: {PINK};
    color: #14305A;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1.4rem;
}}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
    background: #5E9BEA;
    color: #0E2444;
}}
button[data-baseweb="tab"] {{ font-weight: 600; }}
div[data-testid="stExpander"] {{ border-radius: 12px; border: 1px solid #DCE8F7; background: #FFFFFF; }}
</style>
""", unsafe_allow_html=True)

# Gaya grafik Matplotlib / Seaborn agar serasi dengan tema pastel
sns.set_theme(style="whitegrid", rc={
    "axes.edgecolor": "#D7DFEE", "grid.color": "#E9EEF7", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.titlecolor": INK, "figure.facecolor": "white",
    "axes.titleweight": "bold", "axes.titlesize": 12,
})


def tampil(fig):
    """Menampilkan grafik di web lalu menutupnya agar memori tidak penuh."""
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def kartu(judul, nilai, ket="", warna="biru"):
    """Kartu angka ringkasan berwarna pastel dengan aksen kiri."""
    return (
        f'<div class="kartu {warna}">'
        f'<div class="judul">{judul}</div>'
        f'<div class="nilai">{nilai}</div>'
        f'<div class="ket">{ket}</div>'
        f'</div>'
    )


def baris_kartu(daftar):
    """Menampilkan beberapa kartu sejajar. daftar = [(judul, nilai, ket, warna), ...]"""
    for kolom, isi in zip(st.columns(len(daftar)), daftar):
        kolom.markdown(kartu(*isi), unsafe_allow_html=True)


def warna_cluster(i):
    return PALET[int(i) % len(PALET)]


# ---------- 3. DATA & MODEL ----------
INCOME = "Annual Income (k$)"
SPENDING = "Spending Score (1-100)"
FITUR_SEMUA = ["Age", INCOME, SPENDING]
FITUR_MODEL = [INCOME, SPENDING]
K_UTAMA = 5

ARTI = {
    "CustomerID": "Nomor identitas pelanggan (tidak dipakai sebagai fitur)",
    "Gender": "Jenis kelamin pelanggan (Female / Male)",
    "Age": "Usia pelanggan dalam tahun",
    INCOME: "Pendapatan tahunan dalam ribuan dolar",
    SPENDING: "Skor belanja yang diberikan mall (1-100)",
}

DATA_PATH = Path(__file__).parent / "Mall_Customers.csv"

# Identitas kelompok (satu sumber data untuk sidebar, beranda, dan halaman Identitas)
KELOMPOK = "Kelompok 8"
MATKUL = "Machine Learning"
KELAS = "05TPLP013"
KAMPUS = "Universitas Pamulang"
DOSEN = "Farizi Ilham, S.Kom., M.Kom."
JUDUL_PROYEK = "Segmentasi Pelanggan Mall dengan K-Means Clustering"
ANGGOTA = [
    {"nama": "Dika Rahmat Fadillah", "nim": "241011400525"},
    {"nama": "Kurniawan Bagus Satria", "nim": "241011400529"},
    {"nama": "Muhammad Arwani Mahfud", "nim": "241011402040"},
]


@st.cache_data
def baca_data(isi: bytes) -> pd.DataFrame:
    import io
    return pd.read_csv(io.BytesIO(isi))


def muat_data() -> pd.DataFrame:
    if DATA_PATH.exists():
        return baca_data(DATA_PATH.read_bytes())
    st.warning("File **Mall_Customers.csv** tidak ditemukan di folder aplikasi. Silakan unggah filenya di bawah ini.")
    up = st.file_uploader("Unggah Mall_Customers.csv", type=["csv"])
    if up is None:
        st.stop()
    return baca_data(up.getvalue())


def latih(data, fitur, k):
    scaler = StandardScaler().fit(data[fitur])
    X = scaler.transform(data[fitur])
    model = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    return scaler, model, X


@st.cache_resource
def model_utama():
    """Model untuk prediksi: Income + Spending Score, K = 5."""
    return latih(df, FITUR_MODEL, K_UTAMA)


@st.cache_data
def evaluasi_k(fitur):
    baris = []
    for k in range(2, 11):
        _, model, X = latih(df, list(fitur), k)
        baris.append({"K": k, "Inertia": model.inertia_, "Silhouette Score": silhouette_score(X, model.labels_)})
    return pd.DataFrame(baris)


def interpretasi(income, spending):
    if 40 <= income <= 70 and 40 <= spending <= 60:
        return "Pelanggan menengah (sedang-sedang)"
    a = "tinggi" if income > 60 else "rendah"
    b = "tinggi" if spending > 50 else "rendah"
    return f"Income {a}, belanja {b}"


def profil_cluster():
    _, model, _ = model_utama()
    hasil = df.assign(Cluster=model.labels_)
    tabel = hasil.groupby("Cluster")[FITUR_SEMUA].mean()
    tabel.insert(0, "Jumlah", hasil["Cluster"].value_counts())
    tabel["Interpretasi"] = [interpretasi(r[INCOME], r[SPENDING]) for _, r in tabel.iterrows()]
    return tabel.round(1)


def prediksi(data):
    scaler, model, _ = model_utama()
    return model.predict(scaler.transform(data[FITUR_MODEL]))


df = muat_data()
SKOR_UTAMA = evaluasi_k(tuple(FITUR_MODEL)).set_index("K").loc[K_UTAMA, "Silhouette Score"]


# ============================================================
# HALAMAN 1: BERANDA
# ============================================================
def halaman_beranda():
    daftar_nama = ", ".join(f"<b>{a['nama']}</b> ({a['nim']})" for a in ANGGOTA)
    st.markdown(f"""
    <div class="hero">
        <h1>🛍️ Segmentasi Pelanggan Mall (K-Means)</h1>
        <p>Eksplorasi data, PCA, evaluasi K-Means, dan prediksi segmen pelanggan pada dataset Mall Customers</p>
    </div>
    <div class="kredit-baris">
        Disusun oleh <b>{KELOMPOK}</b>: {daftar_nama}
    </div>
    """, unsafe_allow_html=True)

    n_f, n_m = int((df["Gender"] == "Female").sum()), int((df["Gender"] == "Male").sum())
    kosong = int(df.isna().sum().sum())

    baris_kartu([
        ("Jumlah pelanggan", f"{len(df)}", "baris data Mall Customers", "pink"),
        ("Fitur untuk model", f"{len(FITUR_MODEL)}", "Income dan Spending Score", "biru"),
        ("Missing value", f"{kosong}", "data bersih siap pakai", "ungu"),
        ("Silhouette (K=5)", f"{SKOR_UTAMA:.3f}".replace(".", ","), f"{n_f} perempuan / {n_m} laki-laki", "pink"),
    ])

    st.markdown("### Tentang proyek")
    st.write(
        "Website ini merangkum tugas mata kuliah **Machine Learning** (Kelas 05TPLP013, Universitas Pamulang) "
        "pada dataset **Mall Customers**: mulai dari pengenalan struktur dan kualitas data, eksplorasi data (EDA), "
        "reduksi dimensi dengan **PCA**, pengelompokan pelanggan dengan **K-Means** beserta evaluasinya (Elbow dan Silhouette), "
        "hingga **simulasi prediksi segmen** untuk satu pelanggan maupun banyak pelanggan lewat file CSV. "
        "Semua angka dan grafik dihitung langsung dari file `Mall_Customers.csv`."
    )

    st.markdown("""
    <div class="callout">
        <div class="label">Masalah Utama & Fokus Evaluasi</div>
        <div class="isi">
            Dataset ini <b>tidak memiliki label</b>, sehingga K-Means adalah pembelajaran tanpa pengawasan dan tidak diukur dengan akurasi.
            Kualitas segmentasi dinilai dengan <b>Metode Elbow</b> dan <b>Silhouette Score</b>, lalu setiap segmen diinterpretasikan
            dari rata-rata <b>Income</b> dan <b>Spending Score</b> agar bermanfaat bagi pihak mall.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Alur website")
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        '<div class="langkah"><b>1 · Pengantar & Eksplorasi</b><br><br>'
        'Pelajari struktur, kualitas data, statistik deskriptif, serta grafik distribusi, hubungan fitur, dan korelasi.</div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="langkah"><b>2 · Pengolahan & Model</b><br><br>'
        'Lihat bagaimana 3 fitur diringkas dengan PCA dan dikelompokkan menggunakan <i>StandardScaler + K-Means</i>, lengkap dengan evaluasi K.</div>',
        unsafe_allow_html=True,
    )
    c3.markdown(
        '<div class="langkah"><b>3 · Penerapan Prediksi</b><br><br>'
        'Uji model secara langsung lewat input satu pelanggan maupun unggah file CSV untuk menentukan segmen banyak pelanggan sekaligus.</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# HALAMAN 2: TENTANG DATASET
# ============================================================
def halaman_dataset():
    st.title("📄 Tentang Dataset (Mall Customers)")
    st.caption("Mengenali struktur, kualitas data, dan statistik deskriptif sebelum pemodelan.")
    t1, t2, t3 = st.tabs(["📋 Ringkasan", "✅ Kualitas Data", "🧮 Statistik"])

    with t1:
        baris_kartu([
            ("Jumlah baris", f"{df.shape[0]}", "pelanggan", "biru"),
            ("Jumlah kolom", f"{df.shape[1]}", "ID, gender, usia, income, spending", "pink"),
            ("Fitur numerik", f"{len(FITUR_SEMUA)}", "usia, income, spending score", "ungu"),
        ])
        st.markdown("#### Tabel data")
        st.dataframe(df, width="stretch", height=300, hide_index=True)
        st.markdown("#### Arti kolom-kolom dataset")
        st.table(pd.DataFrame({"Kolom": list(ARTI.keys()), "Artinya": list(ARTI.values())}).set_index("Kolom"))
        with st.expander("Lihat tipe data tiap kolom"):
            st.dataframe(df.dtypes.astype(str).rename("Tipe Data").to_frame(), width="stretch")

    with t2:
        kosong, dup, id_dup = int(df.isna().sum().sum()), int(df.duplicated().sum()), int(df["CustomerID"].duplicated().sum())
        baris_kartu([
            ("Nilai kosong", kosong, "tidak ada" if kosong == 0 else "perlu ditangani", "biru"),
            ("Baris duplikat", dup, "tidak ada" if dup == 0 else "perlu dicek", "pink"),
            ("ID duplikat", id_dup, "tidak ada" if id_dup == 0 else "perlu dicek", "ungu"),
        ])
        if kosong + dup + id_dup == 0:
            st.success("Data bersih: tidak ditemukan nilai kosong, baris duplikat, maupun ID duplikat.")
        else:
            st.warning("Ada masalah kualitas data, silakan periksa.")

        st.markdown("#### Distribusi gender")
        hitung = df["Gender"].value_counts()
        c1, c2 = st.columns([3, 2])
        with c1:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            sns.barplot(x=hitung.index, y=hitung.values, palette=[WARNA_GENDER[g] for g in hitung.index],
                        hue=hitung.index, legend=False, ax=ax)
            ax.set_xlabel("Gender")
            ax.set_ylabel("Jumlah pelanggan")
            ax.set_title("Distribusi Gender")
            for wadah in ax.containers:
                ax.bar_label(wadah)
            tampil(fig)
        with c2:
            st.dataframe(pd.DataFrame({"Jumlah": hitung, "Persentase (%)": (hitung / hitung.sum() * 100).round(2)}), width="stretch")
            st.caption("Jumlah pelanggan perempuan dan laki-laki cukup seimbang.")

    with t3:
        stat = df[FITUR_SEMUA].describe().T
        stat["median"], stat["variance"] = df[FITUR_SEMUA].median(), df[FITUR_SEMUA].var()
        stat = stat[["count", "mean", "median", "std", "variance", "min", "25%", "50%", "75%", "max"]]
        st.dataframe(stat.round(2), width="stretch")
        st.caption("Statistik meliputi rata-rata, median, standar deviasi, varians, minimum, kuartil, dan maksimum.")


# ============================================================
# HALAMAN 3: EKSPLORASI DATA (EDA)
# ============================================================
def halaman_eda():
    st.title("📊 Eksplorasi Data (EDA)")
    st.caption("Melihat sebaran dan hubungan antar fitur untuk memahami pola pelanggan sebelum dikelompokkan.")
    t1, t2, t3, t4 = st.tabs(["📈 Distribusi", "👥 Gender", "🔗 Hubungan Fitur", "🌡️ Korelasi"])

    with t1:
        pilih = st.multiselect("Pilih fitur (maks. 3)", FITUR_SEMUA, default=FITUR_SEMUA, max_selections=3)
        if pilih:
            fig, axes = plt.subplots(1, len(pilih), figsize=(4.6 * len(pilih), 3.8), squeeze=False)
            for ax, f in zip(axes[0], pilih):
                sns.histplot(data=df, x=f, kde=True, color=BLUE, ax=ax)
                ax.set_title(f"Distribusi {f}")
                ax.set_ylabel("Frekuensi")
            tampil(fig)
        st.caption("Histogram dengan garis kepadatan (KDE) menunjukkan bentuk sebaran tiap fitur.")

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            hitung = df["Gender"].value_counts()
            fig, ax = plt.subplots(figsize=(5, 3.8))
            sns.barplot(x=hitung.index, y=hitung.values, palette=[WARNA_GENDER[g] for g in hitung.index],
                        hue=hitung.index, legend=False, ax=ax)
            ax.set_title("Jumlah Pelanggan per Gender")
            ax.set_xlabel("Gender")
            ax.set_ylabel("Jumlah")
            for wadah in ax.containers:
                ax.bar_label(wadah)
            tampil(fig)
        with c2:
            f = st.selectbox("Bandingkan fitur", FITUR_SEMUA, index=2)
            fig, ax = plt.subplots(figsize=(5, 3.8))
            sns.boxplot(data=df, x="Gender", y=f, hue="Gender", palette=WARNA_GENDER, legend=False,
                        order=["Female", "Male"], ax=ax)
            ax.set_title(f"{f} berdasarkan gender")
            tampil(fig)
        rata = df.groupby("Gender")[SPENDING].mean().round(1)
        st.caption(f"Rata-rata Spending Score: perempuan {rata['Female']}, laki-laki {rata['Male']}.")

    with t3:
        c1, c2 = st.columns(2)
        sx = c1.selectbox("Sumbu X", FITUR_SEMUA, index=1)
        sy = c2.selectbox("Sumbu Y", FITUR_SEMUA, index=2)
        fig, ax = plt.subplots(figsize=(7.5, 5))
        sns.scatterplot(data=df, x=sx, y=sy, hue="Gender", palette=WARNA_GENDER, alpha=0.85, s=60, ax=ax)
        ax.set_title(f"Hubungan {sx} dan {sy}")
        tampil(fig)
        st.caption("Pada pasangan Income dan Spending Score, titik-titik tampak membentuk beberapa kelompok, yang menjadi dasar penggunaan K-Means.")

    with t4:
        fig, ax = plt.subplots(figsize=(6, 4.6))
        sns.heatmap(
            df[FITUR_SEMUA].corr(), annot=True, fmt=".2f", cmap=sns.diverging_palette(220, 350, as_cmap=True),
            center=0, linewidths=1, linecolor="white", ax=ax, annot_kws={"size": 11},
        )
        ax.set_title("Korelasi antar fitur numerik")
        tampil(fig)
        st.caption("Nilai mendekati 0 berarti hubungan linear antar fitur lemah, sedangkan mendekati -1 atau 1 berarti hubungan kuat.")


# ============================================================
# HALAMAN 4: REDUKSI DIMENSI (PCA)
# ============================================================
def halaman_pca():
    st.title("📉 Reduksi Dimensi (PCA)")
    st.caption("PCA meringkas 3 fitur (usia, income, spending score) menjadi 2 komponen agar mudah divisualisasikan.")
    st.info("PCA di halaman ini hanya untuk visualisasi. Model K-Means tidak dilatih dari hasil PCA.")

    X = StandardScaler().fit_transform(df[FITUR_SEMUA])
    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(X)
    var = pca.explained_variance_ratio_

    baris_kartu([
        ("Variansi PC1", f"{var[0]:.1%}".replace(".", ","), "komponen utama pertama", "biru"),
        ("Variansi PC2", f"{var[1]:.1%}".replace(".", ","), "komponen utama kedua", "pink"),
        ("Total variansi", f"{var.sum():.1%}".replace(".", ","), "informasi yang dipertahankan", "ungu"),
    ])
    st.write("")

    label = model_utama()[1].labels_
    st.markdown("#### Proyeksi 2 dimensi")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for c in sorted(set(label)):
        m = label == c
        ax.scatter(Z[m, 0], Z[m, 1], s=55, color=warna_cluster(c), label=f"Cluster {c}", alpha=0.9, edgecolor="white")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Proyeksi PCA berwarna menurut cluster (Income + Spending, K = 5)")
    ax.legend(title="")
    tampil(fig)

    st.markdown("#### Bobot fitur (loading)")
    muat = pd.DataFrame(pca.components_.T, index=FITUR_SEMUA, columns=["PC1", "PC2"])
    fig, ax = plt.subplots(figsize=(5, 3.2))
    sns.heatmap(muat, annot=True, fmt=".2f", cmap=sns.diverging_palette(220, 350, as_cmap=True), center=0,
                linewidths=1, linecolor="white", ax=ax, cbar=False)
    ax.set_title("Loading tiap fitur pada PC1 dan PC2")
    tampil(fig)


# ============================================================
# HALAMAN 5: K-MEANS & EVALUASI
# ============================================================
def halaman_modelling():
    st.title("⚙️ K-Means & Evaluasi")
    st.caption("Pelanggan dikelompokkan berdasarkan fitur yang dipilih. Atur parameter di bawah ini.")

    col_a, col_b = st.columns(2)
    fitur = col_a.multiselect("Pilih fitur untuk clustering", FITUR_SEMUA, default=FITUR_MODEL)
    k = col_b.slider("Jumlah cluster (K)", 2, 10, K_UTAMA)

    if len(fitur) < 2:
        st.warning("Pilih minimal 2 fitur.")
        st.stop()

    t_eval, t_model = st.tabs(["📈 Evaluasi K", "🎯 Hasil Model"])

    with t_eval:
        ev = evaluasi_k(tuple(fitur))
        terbaik = int(ev.loc[ev["Silhouette Score"].idxmax(), "K"])
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5.2, 3.8))
            ax.plot(ev["K"], ev["Inertia"], marker="o", color=PINK, linewidth=2)
            ax.set_title("Metode Elbow")
            ax.set_xlabel("Jumlah cluster (K)")
            ax.set_ylabel("Inertia")
            tampil(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5.2, 3.8))
            ax.plot(ev["K"], ev["Silhouette Score"], marker="o", color=BLUE, linewidth=2)
            ax.axvline(terbaik, color=LAV, linestyle="--")
            ax.set_title("Silhouette Score")
            ax.set_xlabel("Jumlah cluster (K)")
            ax.set_ylabel("Silhouette Score")
            tampil(fig)
        st.dataframe(ev.round(3), width="stretch", hide_index=True)
        st.success(f"Silhouette tertinggi untuk fitur ini: K = {terbaik}")

    with t_model:
        if st.button("🚀 Jalankan Model", type="primary"):
            scaler, model, X = latih(df, fitur, k)
            skor = silhouette_score(X, model.labels_)
            hasil = df.assign(Cluster=model.labels_)

            baris_kartu([
                ("Jumlah cluster", f"{k}", "nilai K yang dipilih", "pink"),
                ("Silhouette Score", f"{skor:.3f}".replace(".", ","), "makin tinggi makin baik", "biru"),
                ("Inertia", f"{model.inertia_:.1f}".replace(".", ","), "jumlah jarak kuadrat ke pusat", "ungu"),
            ])
            st.write("")

            st.markdown("#### Visualisasi cluster")
            pusat = scaler.inverse_transform(model.cluster_centers_)
            fig, ax = plt.subplots(figsize=(7.5, 5))
            for c in range(k):
                m = hasil["Cluster"] == c
                ax.scatter(hasil.loc[m, fitur[0]], hasil.loc[m, fitur[1]], s=55, color=warna_cluster(c),
                           label=f"Cluster {c}", alpha=0.9, edgecolor="white")
            ax.scatter(pusat[:, 0], pusat[:, 1], s=220, marker="*", color="gold", edgecolor=INK, label="Pusat cluster", zorder=5)
            ax.set_xlabel(fitur[0])
            ax.set_ylabel(fitur[1])
            ax.set_title(f"Hasil K-Means (K = {k})")
            ax.legend(title="")
            tampil(fig)

            st.markdown("#### Rata-rata tiap cluster")
            st.dataframe(hasil.groupby("Cluster")[FITUR_SEMUA].mean().round(1).join(
                hasil["Cluster"].value_counts().rename("Jumlah")), width="stretch")
            st.markdown("#### Data hasil clustering")
            st.dataframe(hasil, height=250, width="stretch", hide_index=True)
            st.download_button("⬇️ Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"), "hasil_cluster.csv", "text/csv")
        else:
            st.info("Klik tombol **Jalankan Model** untuk memulai.")


# ============================================================
# HALAMAN 6: PREDIKSI SATU PELANGGAN
# ============================================================
def isi_contoh():
    pilihan = st.session_state["mulai_dari"]
    if pilihan.startswith("Pusat Cluster"):
        c = int(pilihan.split()[-1])
        baris = profil_cluster().loc[c]
        st.session_state["in_income"], st.session_state["in_spending"] = int(round(baris[INCOME])), int(round(baris[SPENDING]))
    else:
        st.session_state["in_income"], st.session_state["in_spending"] = int(df[INCOME].median()), int(df[SPENDING].median())


def hasil_prediksi_html(cluster, interp):
    w = warna_cluster(cluster)
    return (
        f'<div class="hasil" style="background:{w}33;border:2px solid {w}">'
        f'<h2>🛍️ Segmen: Cluster {cluster}</h2><div>Pelanggan ini tergolong <b>{interp}</b>.</div></div>'
    )


def halaman_prediksi_satu():
    st.title("👤 Prediksi Satu Pelanggan")
    st.caption("Simulasi penentuan segmen pelanggan baru menggunakan model K-Means (Income + Spending Score, K = 5).")

    baris_kartu([
        ("Jumlah segmen", f"{K_UTAMA}", "cluster K-Means", "biru"),
        ("Silhouette Score", f"{SKOR_UTAMA:.3f}".replace(".", ","), "kualitas pemisahan", "pink"),
        ("Data latih", f"{len(df)}", "pelanggan", "ungu"),
    ])
    st.write("")

    st.session_state.setdefault("in_income", int(df[INCOME].median()))
    st.session_state.setdefault("in_spending", int(df[SPENDING].median()))
    st.selectbox(
        "Isi otomatis dari data contoh",
        ["Nilai tengah (median) dataset"] + [f"Pusat Cluster {c}" for c in range(K_UTAMA)],
        key="mulai_dari",
        on_change=isi_contoh,
        help="Pilih contoh agar kotak input terisi otomatis, lalu sesuaikan angkanya jika diperlukan.",
    )

    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)
        income = c1.number_input(INCOME, 0, 500, key="in_income")
        spending = c2.number_input(SPENDING, 1, 100, key="in_spending")
        kirim = st.form_submit_button("🔮 Prediksi Segmen")

    if kirim:
        baru = pd.DataFrame({INCOME: [income], SPENDING: [spending]})
        cluster = int(prediksi(baru)[0])
        st.markdown(hasil_prediksi_html(cluster, profil_cluster().loc[cluster, "Interpretasi"]), unsafe_allow_html=True)
        if not df[INCOME].min() <= income <= df[INCOME].max():
            st.warning(f"Income di luar rentang data latih ({df[INCOME].min()}-{df[INCOME].max()} k$), hasil kurang dapat diandalkan.")

        label = model_utama()[1].labels_
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for c in range(K_UTAMA):
            m = label == c
            ax.scatter(df.loc[m, INCOME], df.loc[m, SPENDING], s=45, color=warna_cluster(c), label=f"Cluster {c}", alpha=0.85, edgecolor="white")
        ax.scatter([income], [spending], s=300, marker="*", color="gold", edgecolor=INK, label="Pelanggan baru", zorder=5)
        ax.set_xlabel(INCOME)
        ax.set_ylabel(SPENDING)
        ax.set_title("Posisi pelanggan baru terhadap cluster")
        ax.legend(title="")
        tampil(fig)
        st.caption("⚠️ Hasil ini hanya contoh penerapan pembelajaran mesin untuk tugas kuliah.")


# ============================================================
# HALAMAN 7: PREDIKSI MASSAL (CSV)
# ============================================================
def halaman_prediksi_massal():
    st.title("📁 Prediksi Massal (CSV)")
    st.caption("Unggah file CSV untuk menentukan segmen banyak pelanggan sekaligus.")
    st.markdown(f"Unggah file **CSV** yang memiliki kolom **{INCOME}** dan **{SPENDING}**. Kolom lain akan dipertahankan sebagai referensi.")

    st.download_button("⬇️ Unduh contoh format CSV", df[FITUR_MODEL].head(10).to_csv(index=False).encode("utf-8"),
                       "contoh_input.csv", "text/csv")
    file = st.file_uploader("Pilih file CSV", type="csv")
    if file is None:
        return
    try:
        data = pd.read_csv(file)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("File tidak bisa dibaca. Pastikan formatnya CSV dengan pemisah koma.")
        return
    kurang = [c for c in FITUR_MODEL if c not in data.columns]
    if kurang:
        st.error("Kolom belum ada: " + ", ".join(kurang))
        return
    data[FITUR_MODEL] = data[FITUR_MODEL].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    bersih = data.dropna(subset=FITUR_MODEL).copy()
    if len(bersih) < len(data):
        st.warning(f"{len(data) - len(bersih)} baris dilewati karena nilainya kosong atau bukan angka.")
    if bersih.empty:
        st.error("Tidak ada baris yang bisa diprediksi.")
        return

    bersih["Cluster"] = prediksi(bersih)
    bersih["Interpretasi"] = bersih["Cluster"].map(profil_cluster()["Interpretasi"])

    jumlah = bersih["Cluster"].value_counts().sort_index()
    baris_kartu([
        ("Total pelanggan", len(bersih), "baris diproses", "ungu"),
        ("Segmen terbanyak", f"Cluster {int(jumlah.idxmax())}", f"{int(jumlah.max())} pelanggan", "biru"),
        ("Segmen terkecil", f"Cluster {int(jumlah.idxmin())}", f"{int(jumlah.min())} pelanggan", "pink"),
    ])
    st.write("")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    sns.barplot(x=jumlah.index.astype(str), y=jumlah.values, palette=[warna_cluster(c) for c in jumlah.index],
                hue=jumlah.index.astype(str), legend=False, ax=ax)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Jumlah pelanggan")
    ax.set_title("Jumlah pelanggan per segmen")
    for wadah in ax.containers:
        ax.bar_label(wadah)
    tampil(fig)

    st.success(f"{len(bersih)} baris berhasil diprediksi.")
    st.dataframe(bersih, width="stretch", hide_index=True)
    st.download_button("⬇️ Unduh hasil prediksi (.csv)", bersih.to_csv(index=False).encode("utf-8"), "hasil_prediksi.csv", "text/csv")


# ============================================================
# HALAMAN 8: KESIMPULAN & SARAN
# ============================================================
def halaman_kesimpulan():
    st.title("✅ Kesimpulan & Saran")
    st.caption("Rangkuman hasil segmentasi serta rekomendasi pengembangan.")

    st.markdown("### Karakteristik tiap cluster (K = 5)")
    st.dataframe(profil_cluster(), width="stretch")

    st.markdown("### Kesimpulan")
    st.markdown(
        f"1. **Kualitas Data:** Dataset Mall Customers memiliki **{len(df)} pelanggan** dan **3 fitur numerik** tanpa *missing value* maupun duplikasi data.\n"
        f"2. **Segmentasi (K-Means):** Model dengan fitur Income dan Spending Score menghasilkan **lima segmen pelanggan** dengan Silhouette Score **{SKOR_UTAMA:.3f}**.\n"
        "3. **Pemanfaatan Segmen:** Segmen **income tinggi, belanja tinggi** paling potensial bagi pihak mall, sedangkan segmen **income tinggi, belanja rendah** "
        "berpeluang ditingkatkan lewat promosi yang tepat sasaran."
    )

    st.markdown("### Keterbatasan")
    st.markdown(
        "1. File `Mall_Customers.csv` harus satu folder dengan `main.py`.\n"
        "2. Data hanya 200 pelanggan dengan sedikit fitur numerik, sehingga belum tentu mewakili kondisi sebenarnya.\n"
        "3. Hanya memakai K-Means, belum dibandingkan dengan algoritma lain.\n"
        "4. Belum ada penyimpanan permanen; hasil diunduh manual dalam bentuk CSV."
    )

    st.markdown("### Saran Pengembangan")
    st.markdown(
        "- **Eksplorasi Model Pembanding:** Bandingkan K-Means dengan DBSCAN atau Hierarchical Clustering.\n"
        "- **Tambah Data dan Fitur:** Gunakan lebih banyak pelanggan dan fitur seperti frekuensi kunjungan atau kategori belanja.\n"
        "- **Penyimpanan Hasil:** Tambahkan database untuk menyimpan hasil segmentasi."
    )

    st.info("⚠️ **Catatan Akademik:** Aplikasi ini dibuat untuk memenuhi tugas mata kuliah Machine Learning.")


# ============================================================
# HALAMAN 9: IDENTITAS & KREDIT
# ============================================================
def halaman_identitas():
    st.title("🪪 Identitas & Kredit")
    st.caption("Identitas kelompok penyusun, mata kuliah, dan informasi proyek.")

    st.markdown(f"""
    <div class="hero">
        <h1>👥 {KELOMPOK}</h1>
        <p>{JUDUL_PROYEK}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Anggota kelompok")
    kolom = st.columns(len(ANGGOTA))
    for i, (kol, a) in enumerate(zip(kolom, ANGGOTA), start=1):
        inisial = "".join(w[0] for w in a["nama"].split()[:2]).upper()
        kol.markdown(
            f'<div class="anggota"><div class="avatar">{inisial}</div>'
            f'<div class="nama">{a["nama"]}</div>'
            f'<div class="nim">NIM {a["nim"]}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown("### Informasi akademik")
    st.table(pd.DataFrame({
        "Keterangan": ["Nama kelompok", "Mata kuliah", "Kelas", "Universitas", "Dosen pengampu", "Judul proyek", "Dataset", "Metode"],
        "Isi": [KELOMPOK, MATKUL, KELAS, KAMPUS, DOSEN, JUDUL_PROYEK,
                "Mall Customers (200 pelanggan)", "K-Means Clustering (StandardScaler, Elbow, Silhouette Score)"],
    }).set_index("Keterangan"))

    st.info("Aplikasi ini dibuat untuk memenuhi tugas mata kuliah Machine Learning.")


# ---------- 4. NAVIGASI MULTIPAGE TERKATEGORI (SIDEBAR) ----------
pg = st.navigation({
    "Pengantar": [
        st.Page(halaman_beranda, title="Beranda", icon="🏠", default=True),
        st.Page(halaman_dataset, title="Tentang Dataset", icon="📄"),
        st.Page(halaman_eda, title="Eksplorasi Data (EDA)", icon="📊"),
    ],
    "Pengolahan & Model": [
        st.Page(halaman_pca, title="Reduksi Dimensi (PCA)", icon="📉"),
        st.Page(halaman_modelling, title="K-Means & Evaluasi", icon="⚙️"),
    ],
    "Penerapan": [
        st.Page(halaman_prediksi_satu, title="Prediksi Satu Pelanggan", icon="👤"),
        st.Page(halaman_prediksi_massal, title="Prediksi Massal (CSV)", icon="📁"),
        st.Page(halaman_kesimpulan, title="Kesimpulan & Saran", icon="✅"),
    ],
    "Tentang": [
        st.Page(halaman_identitas, title="Identitas & Kredit", icon="🪪"),
    ],
})

# Blok informasi kelompok di bagian bawah sidebar
with st.sidebar:
    st.markdown("---")
    st.caption(
        f"**Tugas {MATKUL}**  \n"
        "Segmentasi Pelanggan Mall — K-Means  \n"
        f"Kelas {KELAS} · {KAMPUS}"
    )
    daftar = "<br>".join(f"• {a['nama']} ({a['nim']})" for a in ANGGOTA)
    st.markdown(
        "<div style='font-size:0.83rem; color:#3D4A66; line-height:1.55;'>"
        f"<b>Disusun oleh {KELOMPOK}:</b><br>{daftar}<br><br>"
        f"<span style='color:#7C89A6; font-size:0.78rem;'>Dosen: {DOSEN}</span>"
        "</div>",
        unsafe_allow_html=True,
    )

pg.run()
