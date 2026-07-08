import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import difflib
from datetime import datetime

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Employee Data Insight",
    layout="wide"
)
if "page" not in st.session_state:
    st.session_state.page = "Data Ingestion"

# ===============================
# LOAD CSS
# ===============================
def load_css():
    css_path = os.path.join(
        os.path.dirname(__file__),
        "assets",
        "style.css"
    )
    if os.path.exists(css_path):
        with open(css_path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning("style.css tidak ditemukan")

load_css()

# ===============================
# SIDEBAR NAVIGATION
# ===============================
PAGES = [
    "Data Ingestion",
    "Data Cleaning",
    "Data Quality",
    "Data Accuracy",
    "Ringkasan Eksekutif"
]

st.sidebar.markdown("## 🧑‍💼 Employee Data Insight")
st.sidebar.caption("HR Data Quality & Accuracy Platform")

st.session_state.page = st.sidebar.radio(
    "Navigation",
    PAGES,
    index=PAGES.index(st.session_state.page)
)

st.sidebar.divider()
st.session_state.setdefault("thr_kategori_similarity", 0.72)
st.session_state.setdefault("thr_nama_similarity", 0.90)

st.sidebar.divider()
st.sidebar.caption(
    "Web ini hanya memeriksa **kelengkapan, duplikasi, dan format** data. "
    "Nilai yang kosong tidak pernah diisi otomatis — verifikasi tetap dilakukan oleh perusahaan."
)

# ===============================
# PROGRESS STEPPER (AREA UTAMA)
# ===============================
def render_stepper(pages, current_page):
    current_idx = pages.index(current_page)
    items_html = ""
    for i, p in enumerate(pages):
        label = p.split(" ", 1)[1] if " " in p else p
        state = "done" if i < current_idx else ("active" if i == current_idx else "todo")
        items_html += f'<div class="step {state}"><span class="dot">{i + 1}</span><span class="label">{label}</span></div>'
        if i < len(pages) - 1:
            connector_state = "done" if i < current_idx else "todo"
            items_html += f'<div class="connector {connector_state}"></div>'
    st.markdown(f'<div class="stepper">{items_html}</div>', unsafe_allow_html=True)

render_stepper(PAGES, st.session_state.page)

# ===============================
# HELPER: DETEKSI KOLOM BERDASARKAN KATA KUNCI
# ===============================
def find_column(columns, keywords):
    """Cari kolom pertama yang cocok dengan salah satu keyword (substring, case-insensitive)."""
    for col in columns:
        col_l = col.lower()
        for kw in keywords:
            if kw in col_l:
                return col
    return None


def _is_subsequence(short, long):
    """True jika semua huruf di `short` muncul berurutan di dalam `long` (tak harus berdampingan)."""
    it = iter(long)
    return all(ch in it for ch in short)


_NEGATION_PREFIXES = ["in", "non", "un", "tidak", "bukan", "belum", "tanpa"]


def _is_negation_pair(short_l, long_l):
    """
    Cegah 'Active' vs 'Inactive', 'Aktif' vs 'Tidak Aktif' / 'Non Aktif', dst
    dianggap typo/singkatan — itu 2 kategori yang BERLAWANAN makna, bukan
    variasi penulisan dari nilai yang sama. Spasi diabaikan saat membandingkan
    supaya "Non Aktif" dan "Nonaktif" sama-sama tertangkap.
    """
    short_ns = short_l.replace(" ", "")
    long_ns = long_l.replace(" ", "")
    for prefix in _NEGATION_PREFIXES:
        if long_ns == prefix + short_ns:
            return True
    return False


def format_rupiah(x):
    """
    Format angka gaji untuk TAMPILAN saja (titik = ribuan, koma = desimal),
    mis. 15980028 -> "15.980.028,00". Nilai asli di df_clean tetap numerik
    murni (float), tidak diubah jadi teks, supaya validasi kewajaran gaji
    di Step 4 tetap bisa jalan.
    """
    if pd.isna(x):
        return ""
    return f"{x:,.2f}".replace(",", "#").replace(".", ",").replace("#", ".")


def normalize_phone(value):
    """
    Seragamkan format nomor telepon ke '+62...', apa pun bentuk aslinya
    (0812..., 62812..., +62812..., dengan spasi/strip, dsb).
    Tidak mengurangi/menghilangkan digit, hanya menyeragamkan prefix.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return value
    s = re.sub(r"[\s\-()]", "", str(value))
    if s.startswith("+62"):
        return s
    if s.startswith("62"):
        return "+" + s
    if s.startswith("0"):
        return "+62" + s[1:]
    return s  # format tidak dikenali dibiarkan apa adanya, akan tertangkap sbg "tidak valid" di Step 4


def parse_mixed_dates(series):
    """
    Parse tanggal yang formatnya BERCAMPUR dalam satu kolom (mis. sebagian
    baris "2000-11-27", sebagian "27/11/2000", sebagian "27-11-2000").
    pd.to_datetime() bawaan pandas cuma mengunci SATU format untuk seluruh
    kolom (untuk performa), jadi baris berformat lain akan gagal (NaT).
    Di sini setiap format dicoba satu per satu, hanya untuk baris yang
    belum berhasil di-parse oleh format sebelumnya.
    """
    candidate_formats = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"]
    result = pd.Series([pd.NaT] * len(series), index=series.index, dtype="datetime64[ns]")
    for fmt in candidate_formats:
        mask = result.isna() & series.notna()
        if not mask.any():
            break
        result.loc[mask] = pd.to_datetime(series[mask], format=fmt, errors="coerce")
    # Sisa yang masih belum ke-parse (format tak dikenal/tak baku) -> coba parser umum
    mask = result.isna() & series.notna()
    if mask.any():
        result.loc[mask] = pd.to_datetime(series[mask], errors="coerce", dayfirst=True)
    return result


def smart_title(text):
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return text
    words = str(text).split(" ")
    result = []
    for w in words:
        core = w.strip(".,()")
        core_no_dots = core.replace(".", "")
        if core_no_dots.isalpha() and core_no_dots.isupper() and 2 <= len(core_no_dots) <= 5:
            result.append(w)  # pertahankan singkatan resmi apa adanya
        else:
            result.append(w[:1].upper() + w[1:].lower() if w else w)
    return " ".join(result)


def find_possible_abbreviations(values, ratio_threshold=0.72):
    findings = []
    n = len(values)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = str(values[i]), str(values[j])
            a_l, b_l = a.lower().strip(), b.lower().strip()
            if a_l == b_l or not a_l or not b_l:
                continue

            short, long_ = (a, b) if len(a) <= len(b) else (b, a)
            short_l, long_l = short.lower(), long_.lower()

            if _is_negation_pair(short_l, long_l):
                continue

            reason = None
            ratio = difflib.SequenceMatcher(None, a_l, b_l).ratio()

            if ratio >= ratio_threshold:
                reason = f"ejaan mirip ({ratio:.0%})"
            elif 2 <= len(short_l) <= 0.6 * len(long_l) and _is_subsequence(short_l, long_l):
                reason = "kemungkinan singkatan"
            else:
                words = long_l.split()
                if len(words) >= 2:
                    initials = "".join(w[0] for w in words if w)
                    if short_l.replace(".", "") == initials:
                        reason = "kemungkinan singkatan (inisial)"

            if reason:
                findings.append({"nilai_a": a, "nilai_b": b, "alasan": reason})
    return findings


def is_text_column(series):
    return pd.api.types.is_object_dtype(series) or isinstance(series.dtype, pd.StringDtype)


# ===============================
# HELPER: NILAI KOSONG "TERSAMAR" (PLACEHOLDER)
# ===============================
PLACEHOLDER_MISSING_TOKENS = {
    "-", "--", "na", "n/a", "n.a", "n.a.", "nan", "none", "null",
    "kosong", "tidak ada", "tdk ada", "tidak diisi", "belum diisi",
    "unknown", "unk", "?", "-,-", ".", "..", "...", "tba", "tbd",
}


def normalize_missing_placeholders(df):
    df = df.copy()
    total_changed = 0
    for col in df.columns:
        if not is_text_column(df[col]):
            continue
        s = df[col]
        is_str = s.notna() & s.map(lambda v: isinstance(v, str))
        normalized_check = s.where(~is_str, s.astype(str).str.strip().str.lower())
        placeholder_mask = is_str & normalized_check.isin(PLACEHOLDER_MISSING_TOKENS)
        changed = int(placeholder_mask.sum())
        if changed:
            df.loc[placeholder_mask, col] = np.nan
            total_changed += changed
    return df, total_changed


# ===============================
# HELPER: OUTLIER BERBASIS IQR (BUKAN ANGKA TETAP)
# ===============================
# ===============================
# HELPER: DETEKSI DUPLIKAT "MIRIP" (FUZZY) & KONTAK GANDA
# ===============================
def find_fuzzy_person_duplicates(df, name_col, birth_col=None, email_col=None,
                                  phone_col=None, id_col=None, threshold=0.90):
    fuzzy_rows = []
    if name_col and name_col in df.columns:
        keep_cols = [c for c in [id_col, name_col, birth_col, email_col] if c and c in df.columns]
        sub = df[keep_cols].dropna(subset=[name_col]).copy()
        sub["_name_key"] = sub[name_col].astype(str).str.lower().str.strip()
        names = sub["_name_key"].tolist()
        idxs = sub.index.tolist()
        n = len(sub)
        if n <= 3000:  # batasi supaya perbandingan O(n^2) tidak meledak di dataset raksasa
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = names[i], names[j]
                    if a == b:
                        continue
                    ratio = difflib.SequenceMatcher(None, a, b).ratio()
                    if ratio < threshold:
                        continue
                    row_i, row_j = sub.loc[idxs[i]], sub.loc[idxs[j]]
                    same_birth = (
                        birth_col in sub.columns and pd.notna(row_i.get(birth_col)) and
                        row_i.get(birth_col) == row_j.get(birth_col)
                    )
                    same_email = (
                        email_col in sub.columns and pd.notna(row_i.get(email_col)) and
                        str(row_i.get(email_col)).lower() == str(row_j.get(email_col)).lower()
                    )
                    if same_birth or same_email or ratio >= 0.95:
                        fuzzy_rows.append({
                            "ID 1": row_i.get(id_col, "-") if id_col else "-",
                            "Nama 1": row_i[name_col],
                            "ID 2": row_j.get(id_col, "-") if id_col else "-",
                            "Nama 2": row_j[name_col],
                            "Skor Kemiripan Nama": f"{ratio:.0%}",
                            "Sinyal Pendukung": " & ".join(filter(None, [
                                "Tanggal Lahir Sama" if same_birth else "",
                                "Email Sama" if same_email else "",
                                "Nama nyaris identik" if (not same_birth and not same_email) else "",
                            ])),
                        })

    contact_rows = []
    for contact_col, label in [(phone_col, "Nomor Telepon"), (email_col, "Email")]:
        if contact_col and contact_col in df.columns and id_col and id_col in df.columns:
            sub = df[[id_col, contact_col] + ([name_col] if name_col in df.columns else [])].dropna(subset=[contact_col])
            dup_vals = sub[contact_col].value_counts()
            dup_vals = dup_vals[dup_vals > 1]
            for val, cnt in dup_vals.items():
                rows = sub[sub[contact_col] == val]
                if rows[id_col].nunique() > 1:
                    for _, r in rows.iterrows():
                        contact_rows.append({
                            "Jenis Kontak": label,
                            "Nilai Kontak": val,
                            "ID Karyawan": r.get(id_col, "-"),
                            "Nama": r.get(name_col, "-") if name_col in df.columns else "-",
                        })

    fuzzy_df = pd.DataFrame(fuzzy_rows)
    contact_df = pd.DataFrame(contact_rows)
    return fuzzy_df, contact_df


# ===============================
# HELPER: KARTU STATISTIK BERGAYA DASHBOARD PERUSAHAAN
# ===============================
def render_stat_cards(cards):
    """
    cards: list of dict {"value", "label", "tone": danger|warning|success|neutral}
    """
    html = '<div class="stat-card-row">'
    for c in cards:
        tone = c.get("tone", "neutral")
        html += (
            f'<div class="stat-card tone-{tone}">'
            f'<div class="stat-card-value">{c["value"]}</div>'
            f'<div class="stat-card-label">{c["label"]}</div>'
            f'</div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def render_info_banner(text, tone="info"):
    st.markdown(f'<div class="info-banner tone-{tone}">{text}</div>', unsafe_allow_html=True)


# =========================================================
# STEP 1 — DATA INGESTION
# =========================================================
if st.session_state.page == "Data Ingestion":

    st.subheader("Step 1 — Upload & Preview Data Karyawan")
    if "uploader_key_counter" not in st.session_state:
        st.session_state["uploader_key_counter"] = 0

    has_existing_data = "raw_data" in st.session_state

    if has_existing_data:
        active_name = st.session_state.get("uploaded_filename", "file sebelumnya")
        info_col, btn_col = st.columns([4, 1])
        with info_col:
            st.success(f"Data aktif saat ini: **{active_name}**")
        with btn_col:
            if st.button("Ganti Data", use_container_width=True):
                for key in [
                    "raw_data", "uploaded_filename", "uploaded_file_signature",
                    "clean_data", "quality_score", "quality_df",
                    "accuracy_score", "accuracy_checks",
                    "dup_id_count", "id_col"
                ]:
                    st.session_state.pop(key, None)
                st.session_state["uploader_key_counter"] += 1
                st.rerun()

        uploader_container = st.expander("⬆️ Upload file lain (opsional, akan menggantikan data aktif)")
    else:
        uploader_container = st.container()

    with uploader_container:
        uploaded_file = st.file_uploader(
            "Upload file CSV atau Excel berisi data karyawan",
            type=["csv", "xlsx"],
            key=f"file_uploader_{st.session_state['uploader_key_counter']}"
        )

    if uploaded_file is not None:
        file_signature = (uploaded_file.name, uploaded_file.size)
    
        if file_signature != st.session_state.get("uploaded_file_signature"):
            try:
                if uploaded_file.name.lower().endswith(".csv"):
                    header_df = pd.read_csv(uploaded_file, nrows=0, encoding="utf-8")
                else:
                    header_df = pd.read_excel(uploaded_file, engine="openpyxl", nrows=0)
                uploaded_file.seek(0)
    
                leading_zero_sensitive_cols = [
                    c for c in header_df.columns
                    if any(kw in c.lower() for kw in
                           ["telepon", "phone", "no_hp", "hp", "handphone",
                            "id_karyawan", "nik", "employee_id", "id_pegawai", "emp_id"])
                ]
                dtype_map = {c: str for c in leading_zero_sensitive_cols}
    
                if uploaded_file.name.lower().endswith(".csv"):
                    try:
                        df_new = pd.read_csv(uploaded_file, encoding="utf-8", dtype=dtype_map)
                    except UnicodeDecodeError:
                        uploaded_file.seek(0)
                        df_new = pd.read_csv(uploaded_file, encoding="latin1", dtype=dtype_map)
                else:
                    df_new = pd.read_excel(uploaded_file, engine="openpyxl", dtype=dtype_map)

                st.session_state["raw_data"] = df_new
                st.session_state["uploaded_filename"] = uploaded_file.name
                st.session_state["uploaded_file_signature"] = file_signature

                # Data baru masuk → hasil analisis lama (Step 2-5) sudah tidak relevan
                for key in [
                    "clean_data", "quality_score", "quality_df",
                    "accuracy_score", "accuracy_checks",
                    "dup_id_count", "id_col"
                ]:
                    st.session_state.pop(key, None)

                st.rerun()

            except Exception as e:
                st.error("❌ File gagal dibaca")
                st.code(str(e))
                st.stop()

    if "raw_data" not in st.session_state:
        st.info("Silakan upload file data karyawan untuk memulai analisis")
        st.stop()

    df = st.session_state["raw_data"]

    try:
        st.dataframe(df.head(20), use_container_width=True)
        df_for_missing_check, placeholder_count = normalize_missing_placeholders(df)

        # ===============================
        # RINGKASAN DATA
        # ===============================
        dup_count = df.duplicated().sum()
        total_missing_real = int(df_for_missing_check.isnull().sum().sum())

        render_stat_cards([
            {"value": df.shape[0], "label": "Jumlah Karyawan (baris)", "tone": "neutral"},
            {"value": df.shape[1], "label": "Jumlah Kolom", "tone": "neutral"},
            {"value": total_missing_real, "label": "Total Nilai Kosong (termasuk placeholder)",
             "tone": "danger" if total_missing_real else "success"},
            {"value": int(dup_count), "label": "Baris Duplikat Persis",
             "tone": "danger" if dup_count else "success"},
        ])

        if placeholder_count > 0:
            render_info_banner(
                f"🔎 Ditemukan <b>{placeholder_count} sel</b> berisi teks placeholder "
                f"(mis. \"-\", \"N/A\", \"tidak ada\") yang sebenarnya berarti kosong. "
                f"Sudah dihitung sebagai nilai kosong di atas, dan akan dinormalisasi jadi kosong beneran di Step 2.",
                tone="info"
            )

    except Exception as e:
        st.error("Data tidak dapat ditampilkan")
        st.code(str(e))
        st.stop()

    # ===============================
    # STRUKTUR KOLOM
    # ===============================
    st.markdown("### Struktur Kolom")

    info_df = pd.DataFrame({
        "Kolom": df.columns,
        "Tipe Data": df.dtypes.astype(str),
        "Missing (termasuk placeholder)": df_for_missing_check.isnull().sum().values,
        "Missing (%)": (df_for_missing_check.isnull().mean().values * 100).round(2),
        "Unique": df.nunique().values
    })

    st.dataframe(info_df, use_container_width=True)

    # ===============================
    # STATUS DATA (GATE)
    # ===============================
    st.markdown("### Status Awal Data")

    issues = []
    if info_df["Missing (termasuk placeholder)"].sum() > 0:
        issues.append("missing value")
    if dup_count > 0:
        issues.append("baris duplikat")

    if issues:
        st.warning(f"Data memiliki {' dan '.join(issues)} — akan diproses di Step 2")
    else:
        st.success("Data tidak memiliki missing value maupun duplikat besar")

    st.divider()
    if st.button("➡️ Lanjut ke Data Cleaning"):
        st.session_state.page = "Data Cleaning"
        st.rerun()


# =========================================================
# STEP 2 — DATA CLEANING
# =========================================================
elif st.session_state.page == "Data Cleaning":
    st.subheader("Step 2 — Data Cleaning")

    if "raw_data" not in st.session_state:
        st.warning("Upload data terlebih dahulu (Step 1)")
        st.stop()

    df = st.session_state["raw_data"].copy()
    df_clean = df.copy()
    cleaning_log = []

    # ======================================================
    # 1️⃣ NORMALISASI NAMA KOLOM
    # ======================================================
    original_columns = df_clean.columns.tolist()

    df_clean.columns = (
        df_clean.columns
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^\w\s]", "", regex=True)
        .str.replace(r"\s+", "_", regex=True)
    )

    if original_columns != df_clean.columns.tolist():
        cleaning_log.append(
            "Nama kolom dinormalisasi (lowercase, underscore, tanpa simbol)"
        )

    # ======================================================
    # 1️⃣b NORMALISASI PLACEHOLDER KOSONG -> NaN ASLI
    # Dilakukan SEBELUM deteksi tipe data (numerik/tanggal/dsb) di bawah,
    # supaya teks seperti "-", "N/A", "tidak ada" tidak ikut dianggap
    # sebagai nilai kategori/teks yang sah.
    # ======================================================
    df_clean, placeholder_changed = normalize_missing_placeholders(df_clean)
    if placeholder_changed > 0:
        cleaning_log.append(
            f"{placeholder_changed} sel berisi placeholder kosong (mis. '-', 'N/A', 'tidak ada') "
            "dinormalisasi menjadi nilai kosong (NaN) yang sesungguhnya"
        )

    # ======================================================
    # 2️⃣ HAPUS DUPLIKASI BARIS (SELURUH KOLOM)
    # ======================================================
    before_rows = df_clean.shape[0]
    df_clean = df_clean.drop_duplicates()
    after_rows = df_clean.shape[0]

    if before_rows != after_rows:
        cleaning_log.append(
            f"{before_rows - after_rows} baris duplikat (identik di semua kolom) dihapus"
        )

    # ======================================================
    # 2️⃣b DUPLIKASI BERDASARKAN ID KARYAWAN (JIKA ADA)
    # ======================================================
    id_col = find_column(df_clean.columns, ["id_karyawan", "nik", "employee_id", "id_pegawai", "emp_id", "id"])
    dup_id_count = 0
    if id_col is not None:
        dup_id_mask = df_clean[id_col].duplicated(keep=False)
        dup_id_count = df_clean[id_col].duplicated().sum()
        if dup_id_count > 0:
            cleaning_log.append(
                f"Ditemukan {dup_id_count} ID karyawan ('{id_col}') duplikat — perlu ditinjau manual, tidak dihapus otomatis"
            )
        # Kolom penanda: memberi tahu baris mana saja yang ID-nya
        # duplikat, supaya kelihatan langsung di tabel preview
        # tanpa harus mencari-cari manual.
        df_clean.insert(
            0, "catatan_duplikat",
            np.where(dup_id_mask, "🔁 ID Duplikat", "")
        )

    # ======================================================
    # 2️⃣c DUPLIKAT "MIRIP" (FUZZY) & KONTAK GANDA
    # Menangkap kasus yang lolos dari cek exact-match maupun ID-duplikat:
    # - Nama nyaris sama + tanggal lahir/email sama -> kemungkinan ID typo
    # - Nomor HP/email yang sama dipakai oleh ID karyawan yang berbeda
    # ======================================================
    name_col_early = find_column(df_clean.columns, ["nama", "name"])
    birth_col_early = find_column(df_clean.columns, ["tanggal_lahir", "tgl_lahir", "birth", "dob"])
    email_col_early = find_column(df_clean.columns, ["email", "e_mail"])
    phone_col_early = find_column(df_clean.columns, ["telepon", "phone", "no_hp", "hp", "handphone"])

    fuzzy_dup_df, contact_dup_df = find_fuzzy_person_duplicates(
        df_clean,
        name_col=name_col_early,
        birth_col=birth_col_early,
        email_col=email_col_early,
        phone_col=phone_col_early,
        id_col=id_col,
        threshold=st.session_state["thr_nama_similarity"],
    )

    st.markdown("### 🔁 Ringkasan Deteksi Duplikat")

    render_stat_cards([
        {"value": int(dup_id_count), "label": "Duplikat ID Karyawan",
         "tone": "danger" if dup_id_count else "success"},
        {"value": len(fuzzy_dup_df), "label": "Pasangan Nama Mirip (dugaan)",
         "tone": "warning" if len(fuzzy_dup_df) else "success"},
        {"value": len(contact_dup_df), "label": "Kontak (HP/Email) Dipakai ID Berbeda",
         "tone": "danger" if len(contact_dup_df) else "success"},
    ])

    if dup_id_count or len(fuzzy_dup_df) or len(contact_dup_df):
        render_info_banner(
            f"Ditemukan <b>{dup_id_count} ID duplikat</b>, "
            f"<b>{len(fuzzy_dup_df)} pasangan nama mirip</b>, dan "
            f"<b>{len(contact_dup_df)} kontak ganda</b>. Segera verifikasi ke sumber data asli.",
            tone="warning" if (dup_id_count or len(contact_dup_df)) else "info"
        )

    if not fuzzy_dup_df.empty:
        with st.expander(f"Lihat {len(fuzzy_dup_df)} pasangan nama mirip yang perlu ditinjau"):
            st.dataframe(fuzzy_dup_df, use_container_width=True)
        cleaning_log.append(
            f"Ditemukan {len(fuzzy_dup_df)} pasangan baris dengan nama sangat mirip "
            "(diperkuat tanggal lahir/email sama) — kemungkinan duplikat orang yang sama dengan ID berbeda"
        )

    if not contact_dup_df.empty:
        with st.expander(f"Lihat {len(contact_dup_df)} baris dengan kontak (HP/Email) dipakai ID berbeda"):
            st.dataframe(contact_dup_df, use_container_width=True)
        cleaning_log.append(
            f"Ditemukan {len(contact_dup_df)} baris dengan nomor telepon/email yang sama "
            "dipakai oleh lebih dari satu ID karyawan"
        )

    st.session_state["fuzzy_dup_count"] = len(fuzzy_dup_df)
    st.session_state["contact_dup_count"] = len(contact_dup_df)

    # ======================================================
    # 3️⃣ NORMALISASI ISI DATA
    # ======================================================

    # Kolom-kolom berikut butuh perlakuan KHUSUS saat normalisasi teks:
    # - Email    → harus huruf kecil semua (bukan Title Case)
    # - ID/Kode/Telepon → JANGAN di-title-case & JANGAN dipaksa jadi numerik,
    #   karena bisa menghilangkan angka nol di depan (mis. "0812..." → 812.0)
    #   dan merusak validasi format di Step 4.
    # - Jenis Kelamin → diseragamkan ke 2 nilai baku, apa pun singkatan/variasi
    #   penulisan aslinya (L, Laki-Laki, Pria, dsb semuanya jadi "Laki-laki").
    # - Kolom penanda sistem (catatan_duplikat) → dilewati sepenuhnya, bukan data asli.
    email_like_col = find_column(df_clean.columns, ["email", "e_mail"])
    gender_like_col = find_column(df_clean.columns, ["jenis_kelamin", "gender", "jk"])
    phone_like_col = find_column(df_clean.columns, ["telepon", "phone", "no_hp", "hp", "handphone"])
    salary_like_col = find_column(df_clean.columns, ["gaji", "salary", "upah", "pendapatan"])
    system_cols = {"catatan_duplikat"}
    no_recase_cols = set()
    no_numeric_cols = set()
    for kw_group in [
        ["id_karyawan", "nik", "employee_id", "id_pegawai", "emp_id", "kode", "_id"],
        ["telepon", "phone", "no_hp", "hp", "handphone"],
    ]:
        found = find_column(df_clean.columns, kw_group)
        if found:
            no_recase_cols.add(found)
            no_numeric_cols.add(found)

    # Peta standarisasi Jenis Kelamin: apa pun singkatannya, disatukan
    # jadi 2 label baku. Ini BUKAN soal valid/tidak valid (L dan P sudah
    # dianggap valid), tapi soal KONSISTENSI penulisan di seluruh data.
    GENDER_MAP = {
        "l": "Laki-laki", "laki-laki": "Laki-laki", "laki laki": "Laki-laki",
        "pria": "Laki-laki", "male": "Laki-laki", "m": "Laki-laki",
        "p": "Perempuan", "perempuan": "Perempuan",
        "wanita": "Perempuan", "female": "Perempuan", "f": "Perempuan", "w": "Perempuan",
    }

    GENDER_FULL_WORDS = {
        "laki-laki", "laki laki", "pria", "male",
        "perempuan", "wanita", "female",
    }

    for col in df_clean.columns:

        if col in system_cols:
            continue

        # =========================
        # A. OBJECT / STRING
        # =========================
        if is_text_column(df_clean[col]):

            series = (
                df_clean[col]
                .astype(str)
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
                .replace({"nan": None, "None": None, "": None})
            )

            # -------------------------
            # Coba konversi DATETIME (tanggal lahir, tanggal masuk, dsb)
            # -------------------------
            converted_date = parse_mixed_dates(series)
            if converted_date.notna().mean() > 0.8:
                df_clean[col] = converted_date
                cleaning_log.append(f"Kolom '{col}' dikonversi ke datetime (format tanggal yang tadinya bercampur diseragamkan)")
                continue

            if col not in no_numeric_cols:
                numeric_candidate = (
                    series
                    .astype(str)
                    .str.replace(r"[^\d\-,.]", "", regex=True)
                    .str.replace(",", "", regex=False)
                    .replace({"": None, "-": None})
                )
                numeric_converted = pd.to_numeric(numeric_candidate, errors="coerce")

                if numeric_converted.notna().mean() > 0.6:
                    non_null_numeric = numeric_converted.dropna()
                    is_whole_number = (
                        not non_null_numeric.empty
                        and (non_null_numeric % 1 == 0).all()
                    )
                    if is_whole_number:
                        # Semua nilai bulat (tanpa pecahan) -> simpan sebagai
                        # Int64 (integer yang tetap mendukung NaN), bukan
                        # float64, supaya tidak tampil ".000000" yang
                        # tidak menambah informasi apa pun (mis. jumlah
                        # karyawan, revenue, expense yang memang bilangan bulat).
                        df_clean[col] = numeric_converted.astype("Int64")
                    else:
                        df_clean[col] = numeric_converted
                    cleaning_log.append(f"Kolom '{col}' dinormalisasi sebagai numerik")
                    continue

            if col == email_like_col:
                df_clean[col] = series.str.lower()
                cleaning_log.append(f"Kolom '{col}' dinormalisasi ke huruf kecil (email)")
            elif col == phone_like_col:
                before_phone = series.copy()
                df_clean[col] = series.apply(normalize_phone)
                if not before_phone.dropna().equals(df_clean[col].dropna()):
                    cleaning_log.append(
                        f"Kolom '{col}' diseragamkan ke format '+62...' (0812.../62812... disatukan)"
                    )
            elif col in no_recase_cols:
                df_clean[col] = series  # hanya dirapikan spasinya, tanpa ubah kapitalisasi
            elif col == gender_like_col:
                normalized = series.str.lower().str.strip()
                mapped = normalized.map(GENDER_MAP)
                unmapped_count = int((normalized.notna() & mapped.isna()).sum())

                is_abbrev = normalized.notna() & mapped.notna() & ~normalized.isin(GENDER_FULL_WORDS)
                abbrev_count = int(is_abbrev.sum())

                df_clean[col] = mapped
                cleaning_log.append(
                    f"Kolom '{col}' diseragamkan menjadi 'Laki-laki'/'Perempuan' "
                    "(berbagai singkatan seperti L, P, Pria, Wanita disatukan)"
                )
                if unmapped_count > 0:
                    cleaning_log.append(
                        f"Kolom '{col}': {unmapped_count} nilai tidak dikenali sebagai jenis kelamin "
                        "→ dijadikan NaN, perlu ditinjau ke sumber data asli"
                    )
                if abbrev_count > 0:
                    flag_col_name = f"{col}_perlu_verifikasi"
                    df_clean[flag_col_name] = np.where(
                        is_abbrev, "Dari singkatan 1 huruf — cek ulang", ""
                    )
                    cleaning_log.append(
                        f"Kolom '{col}': {abbrev_count} nilai berasal dari singkatan 1 huruf (L/P/M/F/W) "
                        f"→ tetap dinormalisasi, tapi ditandai di kolom '{flag_col_name}' untuk verifikasi manual "
                        "(rawan salah ketik/salah pencet, bukan ditebak dari nama)"
                    )
            else:
                before_case = series.copy()
                titled = series.apply(smart_title)

                non_null_titled = titled.dropna()
                if not non_null_titled.empty:
                    lower_keys = non_null_titled.str.lower()
                    if non_null_titled.nunique() != lower_keys.nunique():

                        def _pick_canonical(s):
                            abbrev_like = [
                                v for v in s.unique()
                                if v.isalpha() and v.isupper() and 2 <= len(v) <= 5
                            ]
                            if abbrev_like:
                                if len(abbrev_like) == 1:
                                    return abbrev_like[0]
                                # lebih dari 1 bentuk all-caps berbeda (jarang) ->
                                # pilih yang paling sering di antara bentuk2 itu saja
                                sub_counts = s[s.isin(abbrev_like)].value_counts()
                                return sub_counts.idxmax()
                            return s.value_counts().idxmax()

                        canonical_by_lower = non_null_titled.groupby(lower_keys).agg(_pick_canonical)
                        titled = titled.map(
                            lambda v: canonical_by_lower.get(v.lower(), v) if isinstance(v, str) else v
                        )
                        cleaning_log.append(
                            f"Kolom '{col}': variasi kapitalisasi untuk kategori yang sama disatukan "
                            "(singkatan resmi yang sudah all-caps di data asli diprioritaskan, "
                            "kategori lain memakai bentuk yang paling sering muncul)"
                        )

                df_clean[col] = titled
                if not before_case.dropna().equals(df_clean[col].dropna()):
                    cleaning_log.append(
                        f"Kolom '{col}' dirapikan kapitalisasinya (Title Case, "
                        "singkatan resmi seperti IT/PT/SDM yang sudah kapital di data asli dipertahankan)"
                    )

        elif df_clean[col].dtype == "float64" and col not in no_numeric_cols:
            non_null_numeric = df_clean[col].dropna()
            if not non_null_numeric.empty and (non_null_numeric % 1 == 0).all():
                df_clean[col] = df_clean[col].astype("Int64")
                cleaning_log.append(
                    f"Kolom '{col}' dirapikan dari float ke integer (semua nilai memang bilangan bulat, tanpa pecahan)"
                )

        # =========================
        # B. MISSING VALUE — TIDAK DIIMPUTASI
        # =========================
        missing = df_clean[col].isnull().sum()

        if missing > 0:
            cleaning_log.append(
                f"Kolom '{col}': {missing} nilai kosong terdeteksi — dibiarkan NaN "
                "(tidak diisi otomatis, perlu verifikasi dari sumber data asli)"
            )

    # ======================================================
    # 4️⃣ RINGKASAN HASIL
    # ======================================================
    st.success("✅ Data karyawan dinormalisasi (nama kolom, format teks, tipe data) tanpa mengisi nilai kosong secara otomatis")

    render_stat_cards([
        {"value": df.shape[0], "label": "Baris Awal", "tone": "neutral"},
        {"value": df_clean.shape[0], "label": "Baris Setelah Cleaning", "tone": "neutral"},
        {"value": int(dup_id_count), "label": "ID Duplikat Terdeteksi",
         "tone": "danger" if dup_id_count else "success"},
    ])

    # ======================================================
    # LOG CLEANING
    # ======================================================
    st.markdown("### Data Cleaning Log")
    if cleaning_log:
        for log in cleaning_log:
            st.write("•", log)
    else:
        st.write("• Tidak ada perubahan signifikan yang diperlukan")

    # ======================================================
    # PREVIEW + DOWNLOAD
    # ======================================================
    header_left, header_right = st.columns([4, 1])

    with header_left:
        st.markdown("### Preview Data Setelah Cleaning")

    with header_right:
        csv = df_clean.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Clean Employee Data",
            data=csv,
            file_name="clean_employee_data.csv",
            mime="text/csv",
            use_container_width=True
        )

    styler = df_clean.style

    if "catatan_duplikat" in df_clean.columns and (df_clean["catatan_duplikat"] != "").any():
        st.caption("🔁 Baris dengan latar kuning menandakan ID Karyawan duplikat — perlu ditinjau manual.")

        def highlight_dup_rows(row):
            if row.get("catatan_duplikat", "") != "":
                return ["background-color: #fef9c3"] * len(row)
            return [""] * len(row)

        styler = styler.apply(highlight_dup_rows, axis=1)

    if (
        salary_like_col
        and salary_like_col in df_clean.columns
        and pd.api.types.is_numeric_dtype(df_clean[salary_like_col])
    ):
        styler = styler.format({salary_like_col: format_rupiah})
        st.caption(
            f"Kolom '{salary_like_col}' ditampilkan dengan format 'titik ribuan, koma desimal' "
            "hanya untuk tampilan — nilai aslinya tetap angka murni supaya validasi kewajaran gaji tetap akurat."
        )

    st.dataframe(styler, use_container_width=True, height=450)

    # ======================================================
    # SIMPAN KE SESSION
    # ======================================================
    st.session_state["clean_data"] = df_clean
    st.session_state["id_col"] = id_col
    st.session_state["dup_id_count"] = int(dup_id_count)
    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        if st.button("⬅️ Kembali ke Data Ingestion"):
            st.session_state.page = "Data Ingestion"
            st.rerun()

    with col2:
        if st.button("➡️ Lanjut ke Data Quality"):
            st.session_state.page = "Data Quality"
            st.rerun()


# =========================================================
# STEP 3 — DATA QUALITY (STRUKTUR, DUPLIKAT, MISSING)
# =========================================================
elif st.session_state.page == "Data Quality":

    st.subheader("Step 3 — Data Readiness & Quality Gate (Struktur, Duplikat, Missing)")

    if "clean_data" not in st.session_state:
        st.warning("Jalankan Data Cleaning terlebih dahulu (Step 2)")
        st.stop()

    df_clean = st.session_state["clean_data"]
    df_analysis = df_clean.drop(columns=["catatan_duplikat"], errors="ignore").copy()
    total_rows = len(df_analysis)
    id_col = st.session_state.get("id_col")
    dup_id_count = st.session_state.get("dup_id_count", 0)

    # ======================================================
    # 1️⃣ DETEKSI STRUKTUR KOLOM
    # ======================================================
    date_cols, numeric_cols, categorical_cols = [], [], []

    for col in df_analysis.columns:
        if pd.api.types.is_datetime64_any_dtype(df_analysis[col]):
            date_cols.append(col)
        elif pd.api.types.is_numeric_dtype(df_analysis[col]) and not pd.api.types.is_bool_dtype(df_analysis[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    st.markdown("### Struktur Data Karyawan")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Kolom Tanggal", len(date_cols))
    with c2:
        st.metric("Kolom Numerik", len(numeric_cols))
    with c3:
        st.metric("Kolom Kategori", len(categorical_cols))

    with st.expander("Detail kolom terdeteksi"):
        st.write("Tanggal:", date_cols or "-")
        st.write("Numerik:", numeric_cols or "-")
        st.write("🏷 Kategori:", categorical_cols or "-")

    # ======================================================
    # 2️⃣ CEK DUPLIKASI
    # ======================================================
    st.markdown("### 🔁 Pemeriksaan Duplikasi")

    full_dup = df_analysis.duplicated().sum()
    fuzzy_dup_count = st.session_state.get("fuzzy_dup_count", 0)
    contact_dup_count = st.session_state.get("contact_dup_count", 0)

    render_stat_cards([
        {"value": int(full_dup), "label": "Baris Duplikat (seluruh kolom)",
         "tone": "danger" if full_dup else "success"},
        {"value": int(dup_id_count) if id_col else "-", "label": "Duplikat ID Karyawan",
         "tone": "danger" if (id_col and dup_id_count) else "success"},
        {"value": fuzzy_dup_count, "label": "Nama Mirip (dugaan duplikat)",
         "tone": "warning" if fuzzy_dup_count else "success"},
        {"value": contact_dup_count, "label": "Kontak Sama, ID Berbeda",
         "tone": "danger" if contact_dup_count else "success"},
    ])
    st.caption(
        "Detail pasangan nama mirip dan kontak ganda dapat dilihat lengkap di Step 2 — Data Cleaning."
    )

    if id_col and dup_id_count > 0:
        st.warning(f"Ditemukan {dup_id_count} ID karyawan yang duplikat pada kolom '{id_col}'. "
                   "Ini berisiko menyebabkan penghitungan ganda pada data karyawan.")
        with st.expander("Lihat baris dengan ID duplikat"):
            st.dataframe(
                df_analysis[df_analysis[id_col].duplicated(keep=False)].sort_values(id_col),
                use_container_width=True
            )
    elif id_col:
        st.success(f"Tidak ada ID karyawan duplikat pada kolom '{id_col}'")
    else:
        st.info("Kolom ID karyawan tidak terdeteksi otomatis, sehingga pengecekan duplikasi hanya berdasarkan seluruh baris.")

    # ======================================================
    # 3️⃣ DATA QUALITY ASSESSMENT PER KOLOM (MISSING & STRUKTUR)
    # ======================================================
    quality_table = []

    for col in df_analysis.columns:
        missing_rate = df_analysis[col].isnull().mean()
        unique_ratio = df_analysis[col].nunique(dropna=True) / total_rows if total_rows else 0

        status = "Aman"

        if missing_rate > 0.30:
            status = "Missing Tinggi"
        elif missing_rate > 0.05:
            status = "Missing Sedang"
        elif unique_ratio < 0.05 and col in categorical_cols:
            status = "Variasi Rendah"
        elif id_col and col == id_col and unique_ratio < 1.0:
            status = "Duplikat ID"

        quality_table.append({
            "Kolom": col,
            "Missing (%)": round(missing_rate * 100, 2),
            "Unique Ratio": round(unique_ratio, 3),
            "Status": status
        })

    quality_df = pd.DataFrame(quality_table)

    st.markdown("### Indikator Kualitas Data (Missing & Struktur)")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Kolom Missing Tinggi (>30%)", int((quality_df["Status"] == "Missing Tinggi").sum()))
    with c2:
        st.metric("Kolom Missing Sedang (5–30%)", int((quality_df["Status"] == "Missing Sedang").sum()))
    with c3:
        st.metric("Kolom Variasi Rendah", int((quality_df["Status"] == "Variasi Rendah").sum()))

    def highlight_status(row):
        color_map = {
            "Missing Tinggi": "background-color: #fee2e2",
            "Missing Sedang": "background-color: #fef3c7",
            "Duplikat ID": "background-color: #fee2e2",
            "Variasi Rendah": "background-color: #e0e7ff",
            "Aman": "background-color: #dcfce7",
        }
        return [color_map.get(row["Status"], "")] * len(row)

    with st.expander("Detail kualitas per kolom", expanded=True):
        st.dataframe(
            quality_df.style.apply(highlight_status, axis=1),
            use_container_width=True
        )

    # ======================================================
    # 3️⃣b DETEKSI SINGKATAN / VARIASI PENULISAN (SEMUA KOLOM KATEGORI)
    # Berbeda dari cek format (email/telepon/dll) yang butuh tahu
    # arti kolomnya, cek ini murni membandingkan nilai-nilai DALAM
    # satu kolom apa pun untuk menduga mana yang kemungkinan
    # merujuk kategori yang sama tapi ditulis beda (singkatan/typo).
    # Berjalan otomatis untuk semua kolom kategori, tidak perlu
    # ditentukan manual satu per satu.
    # ======================================================
    st.markdown("### Deteksi Kemungkinan Singkatan / Variasi Penulisan")
    st.caption(
        "Pemeriksaan ini berjalan otomatis di **semua kolom kategori**, tanpa perlu ditentukan satu per satu. "
        "Hasilnya baru DUGAAN — silakan ditinjau, sistem tidak menggabungkan nilainya secara otomatis."
    )

    abbrev_findings = []
    for col in categorical_cols:
        if col == "catatan_duplikat":
            continue
        uniq_vals = df_analysis[col].dropna().unique().tolist()
        # Dibatasi supaya tidak membandingkan kolom teks bebas (nama, alamat, dsb)
        # yang isinya hampir semua unik — fokus ke kolom yang memang berupa kategori.
        if len(uniq_vals) < 2 or len(uniq_vals) > 40:
            continue

        pairs = find_possible_abbreviations(uniq_vals, ratio_threshold=st.session_state["thr_kategori_similarity"])
        for p in pairs:
            count_a = int((df_analysis[col] == p["nilai_a"]).sum())
            count_b = int((df_analysis[col] == p["nilai_b"]).sum())
            abbrev_findings.append({
                "Kolom": col,
                "Nilai 1": p["nilai_a"],
                "Jumlah Baris (1)": count_a,
                "Nilai 2": p["nilai_b"],
                "Jumlah Baris (2)": count_b,
                "Dugaan": p["alasan"],
            })

    if abbrev_findings:
        st.warning(
            f"Ditemukan {len(abbrev_findings)} pasang nilai di berbagai kolom yang "
            "kemungkinan merujuk kategori sama tapi ditulis berbeda."
        )
        st.dataframe(pd.DataFrame(abbrev_findings), use_container_width=True)
    else:
        st.success("Tidak ditemukan indikasi singkatan/variasi penulisan mencurigakan pada kolom kategori.")

    # ======================================================
    # 4️⃣ DATA READINESS SCORE (TRANSPARAN)
    # ======================================================
    score = 100
    missing_penalty_high = (quality_df["Status"] == "Missing Tinggi").sum() * 8
    missing_penalty_med = (quality_df["Status"] == "Missing Sedang").sum() * 3
    low_variance_penalty = (quality_df["Status"] == "Variasi Rendah").sum() * 2
    dup_row_penalty = min(full_dup, 10) * 1
    dup_id_penalty = min(dup_id_count, 10) * 2 if id_col else 0
    fuzzy_dup_penalty = min(fuzzy_dup_count, 10) * 1.5
    contact_dup_penalty = min(contact_dup_count, 10) * 2

    score -= (
        missing_penalty_high + missing_penalty_med + low_variance_penalty
        + dup_row_penalty + dup_id_penalty + fuzzy_dup_penalty + contact_dup_penalty
    )
    score = int(max(score, 30))

    st.markdown("### Data Readiness Score")
    st.metric("Skor Kesiapan Data", f"{score} / 100")

    if score >= 85:
        st.success("Struktur data karyawan sangat siap digunakan untuk analisis HR lebih lanjut.")
    elif score >= 70:
        st.warning("Struktur data cukup siap, namun beberapa kolom/baris perlu perhatian.")
    else:
        st.error("Struktur data belum layak untuk analisis HR yang kritikal — perlu perbaikan data terlebih dahulu.")

    # ======================================================
    # 5️⃣ RINGKASAN
    # ======================================================
    st.markdown("###  Ringkasan Kesiapan Struktur Data")
    summary = []

    if (quality_df["Status"] == "Missing Tinggi").any():
        summary.append("Terdapat kolom dengan tingkat missing value tinggi yang dapat mempengaruhi keakuratan pelaporan HR.")
    if full_dup > 0:
        summary.append(f"Ditemukan {full_dup} baris data yang identik sepenuhnya (duplikat).")
    if id_col and dup_id_count > 0:
        summary.append(f"Ditemukan {dup_id_count} ID karyawan yang duplikat pada kolom '{id_col}', berisiko duplikasi identitas.")
    if fuzzy_dup_count > 0:
        summary.append(f"Ditemukan {fuzzy_dup_count} pasangan nama yang sangat mirip — kemungkinan duplikat orang yang sama dengan ID berbeda.")
    if contact_dup_count > 0:
        summary.append(f"Ditemukan {contact_dup_count} baris dengan nomor telepon/email yang sama dipakai oleh ID karyawan berbeda.")
    if (quality_df["Status"] == "Variasi Rendah").any():
        summary.append("Beberapa kolom kategori memiliki variasi rendah dan mungkin kurang informatif.")
    if not summary:
        summary.append("Struktur, konsistensi, dan kelengkapan data karyawan secara umum sudah memadai.")

    for s in summary[:4]:
        st.write("•", s)

    st.session_state["quality_score"] = score
    st.session_state["quality_df"] = quality_df
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Kembali ke Data Cleaning"):
            st.session_state.page = "Data Cleaning"
            st.rerun()
    with col2:
        if st.button("➡️ Lanjut ke Data Accuracy"):
            st.session_state.page = "Data Accuracy"
            st.rerun()


# =========================================================
# STEP 4 — DATA ACCURACY
# =========================================================
elif st.session_state.page == "Data Accuracy":

    st.subheader("Step 4 — Pemeriksaan Akurasi Data Karyawan")

    if "clean_data" not in st.session_state:
        st.warning("Jalankan Data Cleaning terlebih dahulu (Step 2)")
        st.stop()

    df = st.session_state["clean_data"].drop(columns=["catatan_duplikat"], errors="ignore").copy()
    total_rows = len(df)
    cols = df.columns.tolist()

    # ======================================================
    # 1️⃣ DETEKSI KOLOM RELEVAN (FLEKSIBEL, BERBASIS KEYWORD)
    # ======================================================
    auto_detected = {
        "Email": find_column(cols, ["email", "e_mail"]),
        "Telepon": find_column(cols, ["telepon", "phone", "no_hp", "hp", "handphone"]),
        "Jenis Kelamin": find_column(cols, ["jenis_kelamin", "gender", "jk"]),
        "Tanggal Lahir": find_column(cols, ["tanggal_lahir", "tgl_lahir", "birth", "dob"]),
        "Tanggal Masuk Kerja": find_column(cols, ["tanggal_masuk", "tgl_masuk", "join", "hire", "tanggal_bergabung", "mulai_kerja"]),
        "Usia": find_column(cols, ["usia", "umur", "age"]),
        "Gaji": find_column(cols, ["gaji", "salary", "upah", "pendapatan"]),
        "Status Karyawan": find_column(cols, ["status_karyawan", "status_kerja", "employment_status", "status"]),
        "Nama": find_column(cols, ["nama", "name"]),
        "Departemen": find_column(cols, ["departemen", "department", "divisi", "bagian"]),
    }

    # ------------------------------------------------------
    # PANEL KONFIRMASI KOLOM (MANUAL OVERRIDE)
    # Karena nama kolom tiap perusahaan bisa berbeda-beda, deteksi
    # otomatis di atas bisa saja meleset. Panel ini memberi kesempatan
    # user mengoreksi kolom mana yang benar sebelum divalidasi.
    # ------------------------------------------------------
    st.markdown("### Konfirmasi Kolom yang Akan Divalidasi")
    st.caption(
        "Sistem mendeteksi kolom berikut secara otomatis berdasarkan nama kolom. "
        "Jika deteksinya salah atau kolom tidak relevan, silakan sesuaikan di bawah ini."
    )

    NONE_LABEL = "— (Tidak ada / lewati) —"
    col_options = [NONE_LABEL] + cols

    confirmed = {}
    with st.expander(" Sesuaikan Pemetaan Kolom", expanded=False):
        conf_c1, conf_c2 = st.columns(2)
        aspect_items = list(auto_detected.items())
        for i, (label, detected) in enumerate(aspect_items):
            default_index = col_options.index(detected) if detected in col_options else 0
            target_col_widget = conf_c1 if i % 2 == 0 else conf_c2
            confirmed[label] = target_col_widget.selectbox(
                label,
                options=col_options,
                index=default_index,
                key=f"map_{label}"
            )

    # Ringkasan singkat hasil pemetaan yang aktif dipakai
    active_map = {k: v for k, v in confirmed.items() if v != NONE_LABEL}
    if active_map:
        st.caption(
            " Aspek yang akan diperiksa: " +
            ", ".join([f"{k} → `{v}`" for k, v in active_map.items()])
        )
    else:
        st.info(" Tidak ada kolom spesifik yang dipetakan — pemeriksaan akurasi detail akan dilewati.")

    email_col = confirmed["Email"] if confirmed["Email"] != NONE_LABEL else None
    phone_col = confirmed["Telepon"] if confirmed["Telepon"] != NONE_LABEL else None
    gender_col = confirmed["Jenis Kelamin"] if confirmed["Jenis Kelamin"] != NONE_LABEL else None
    birth_col = confirmed["Tanggal Lahir"] if confirmed["Tanggal Lahir"] != NONE_LABEL else None
    join_col = confirmed["Tanggal Masuk Kerja"] if confirmed["Tanggal Masuk Kerja"] != NONE_LABEL else None
    age_col = confirmed["Usia"] if confirmed["Usia"] != NONE_LABEL else None
    salary_col = confirmed["Gaji"] if confirmed["Gaji"] != NONE_LABEL else None
    status_col = confirmed["Status Karyawan"] if confirmed["Status Karyawan"] != NONE_LABEL else None
    name_col_acc = confirmed["Nama"] if confirmed["Nama"] != NONE_LABEL else None
    dept_col_acc = confirmed["Departemen"] if confirmed["Departemen"] != NONE_LABEL else None

    st.divider()

    accuracy_checks = []  # setiap item: {"aspek", "jumlah_valid", "jumlah_error", "total_diperiksa", "catatan"}

    # ------------------------------------------------------
    # A. VALIDASI FORMAT EMAIL
    # ------------------------------------------------------
    if email_col:
        email_pattern = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
        non_null = df[email_col].dropna().astype(str)
        valid_mask = non_null.str.match(email_pattern)
        accuracy_checks.append({
            "Aspek": f"Format Email ('{email_col}')",
            "Diperiksa": len(non_null),
            "Valid": int(valid_mask.sum()),
            "Tidak Valid": int((~valid_mask).sum()),
            "invalid_rows": non_null[~valid_mask].index.tolist()
        })

    # ------------------------------------------------------
    # B. VALIDASI FORMAT NOMOR TELEPON
    # ------------------------------------------------------
    if phone_col:
        phone_pattern = re.compile(r"^(\+62|62|0)8[0-9]{8,12}$")
        non_null = df[phone_col].dropna().astype(str).str.replace(r"[\s\-]", "", regex=True)
        valid_mask = non_null.str.match(phone_pattern)
        accuracy_checks.append({
            "Aspek": f"Format Nomor Telepon ('{phone_col}')",
            "Diperiksa": len(non_null),
            "Valid": int(valid_mask.sum()),
            "Tidak Valid": int((~valid_mask).sum()),
            "invalid_rows": non_null[~valid_mask].index.tolist()
        })

    # ------------------------------------------------------
    # C. VALIDASI KONSISTENSI GENDER/KATEGORI
    # ------------------------------------------------------
    if gender_col:
        valid_values = {"laki-laki", "laki laki", "pria", "male", "l", "m",
                         "perempuan", "wanita", "female", "p", "f"}
        non_null = df[gender_col].dropna().astype(str).str.strip().str.lower()
        valid_mask = non_null.isin(valid_values)
        accuracy_checks.append({
            "Aspek": f"Konsistensi Jenis Kelamin ('{gender_col}')",
            "Diperiksa": len(non_null),
            "Valid": int(valid_mask.sum()),
            "Tidak Valid": int((~valid_mask).sum()),
            "invalid_rows": non_null[~valid_mask].index.tolist()
        })

    # ------------------------------------------------------
    # D. VALIDASI USIA (RENTANG WAJAR: 15–70 TAHUN)
    # ------------------------------------------------------
    if age_col and pd.api.types.is_numeric_dtype(df[age_col]):
        non_null = df[age_col].dropna()
        valid_mask = non_null.between(15, 70)
        accuracy_checks.append({
            "Aspek": f"Rentang Usia Wajar 15–70 ('{age_col}')",
            "Diperiksa": len(non_null),
            "Valid": int(valid_mask.sum()),
            "Tidak Valid": int((~valid_mask).sum()),
            "invalid_rows": non_null[~valid_mask].index.tolist()
        })

    # ------------------------------------------------------
    # E. VALIDASI TANGGAL LAHIR vs TANGGAL MASUK KERJA
    #    (karyawan harus berusia >= 15 tahun saat masuk kerja)
    # ------------------------------------------------------
    if birth_col and join_col and pd.api.types.is_datetime64_any_dtype(df[birth_col]) and pd.api.types.is_datetime64_any_dtype(df[join_col]):
        valid_pair = df[[birth_col, join_col]].dropna()
        age_at_join = (valid_pair[join_col] - valid_pair[birth_col]).dt.days / 365.25
        valid_mask = (age_at_join >= 15) & (valid_pair[join_col] >= valid_pair[birth_col])
        accuracy_checks.append({
            "Aspek": "Logika Tanggal Lahir vs Tanggal Masuk Kerja",
            "Diperiksa": len(valid_pair),
            "Valid": int(valid_mask.sum()),
            "Tidak Valid": int((~valid_mask).sum()),
            "invalid_rows": valid_pair[~valid_mask].index.tolist()
        })

    # ------------------------------------------------------
    # F. VALIDASI TANGGAL TIDAK DI MASA DEPAN
    # ------------------------------------------------------
    today = pd.Timestamp(datetime.now().date())
    for dcol in [birth_col, join_col]:
        if dcol and pd.api.types.is_datetime64_any_dtype(df[dcol]):
            non_null = df[dcol].dropna()
            valid_mask = non_null <= today
            if (~valid_mask).sum() > 0:
                accuracy_checks.append({
                    "Aspek": f"Tanggal Tidak Boleh di Masa Depan ('{dcol}')",
                    "Diperiksa": len(non_null),
                    "Valid": int(valid_mask.sum()),
                    "Tidak Valid": int((~valid_mask).sum()),
                    "invalid_rows": non_null[~valid_mask].index.tolist()
                })

    # ------------------------------------------------------
    # G. VALIDASI GAJI DIHAPUS — perusahaan menetapkan gaji bisa bervariasi
    # antar individu meski jabatan sama, sehingga deteksi outlier gaji
    # tidak relevan dan sengaja tidak disertakan di sini.
    # ------------------------------------------------------
    # H. CROSS-CHECK: USIA (KOLOM MANUAL) vs USIA DARI TANGGAL LAHIR
    # Kesalahan jenis ini tidak kelihatan dari format — kolom usia bisa
    # saja "valid" secara format tapi tidak konsisten dengan tanggal lahir.
    # ------------------------------------------------------
    if age_col and birth_col and pd.api.types.is_numeric_dtype(df[age_col]) and pd.api.types.is_datetime64_any_dtype(df[birth_col]):
        valid_pair = df[[age_col, birth_col]].dropna()
        computed_age = (today - valid_pair[birth_col]).dt.days / 365.25
        valid_mask = (computed_age - valid_pair[age_col]).abs() <= 1  # toleransi 1 tahun (pembulatan ulang tahun)
        accuracy_checks.append({
            "Aspek": f"Konsistensi Usia ('{age_col}') vs Tanggal Lahir ('{birth_col}')",
            "Diperiksa": len(valid_pair),
            "Valid": int(valid_mask.sum()),
            "Tidak Valid": int((~valid_mask).sum()),
            "invalid_rows": valid_pair[~valid_mask].index.tolist()
        })

    # ------------------------------------------------------
    # I. CROSS-CHECK: NAMA vs LOCAL-PART EMAIL
    # Menangkap indikasi baris "tertukar" (nama & email tidak berasal
    # dari orang yang sama) yang tidak terlihat dari format email semata.
    # ------------------------------------------------------
    if name_col_acc and email_col and name_col_acc in df.columns:
        valid_pair = df[[name_col_acc, email_col]].dropna()
        if not valid_pair.empty:
            def _name_email_match(row):
                name_clean = re.sub(r"[^a-z]", "", str(row[name_col_acc]).lower())
                local_part = str(row[email_col]).split("@")[0]
                local_clean = re.sub(r"[^a-z]", "", local_part.lower())
                if not name_clean or not local_clean:
                    return True  # tidak cukup info untuk disimpulkan -> jangan tandai salah
                ratio = difflib.SequenceMatcher(None, name_clean, local_clean).ratio()
                return ratio >= 0.5  # longgar, karena email sering hanya nama depan/inisial

            valid_mask = valid_pair.apply(_name_email_match, axis=1)
            accuracy_checks.append({
                "Aspek": f"Kecocokan Nama ('{name_col_acc}') vs Email ('{email_col}')",
                "Diperiksa": len(valid_pair),
                "Valid": int(valid_mask.sum()),
                "Tidak Valid": int((~valid_mask).sum()),
                "invalid_rows": valid_pair[~valid_mask].index.tolist()
            })

    # ======================================================
    # 2️⃣ TAMPILKAN HASIL PER ASPEK
    # ======================================================
    st.markdown("### 🔍 Hasil Pemeriksaan Akurasi per Aspek")

    if not accuracy_checks:
        st.info(
            "Kolom-kolom spesifik (email, telepon, jenis kelamin, usia, tanggal lahir/masuk, gaji) "
            "tidak terdeteksi secara otomatis pada data ini, sehingga pemeriksaan akurasi detail tidak dapat dijalankan. "
            "Anda tetap dapat melanjutkan ke ringkasan eksekutif berdasarkan skor kualitas struktur data."
        )
        accuracy_score = None
    else:
        display_rows = []
        for chk in accuracy_checks:
            akurasi_pct = (chk["Valid"] / chk["Diperiksa"] * 100) if chk["Diperiksa"] else 0
            display_rows.append({
                "Aspek Pemeriksaan": chk["Aspek"],
                "Diperiksa": chk["Diperiksa"],
                "Valid": chk["Valid"],
                "Tidak Valid": chk["Tidak Valid"],
                "Akurasi (%)": round(akurasi_pct, 2)
            })

        acc_display_df = pd.DataFrame(display_rows)

        def highlight_accuracy(row):
            if row["Akurasi (%)"] >= 95:
                color = "background-color: #dcfce7"
            elif row["Akurasi (%)"] >= 80:
                color = "background-color: #fef3c7"
            else:
                color = "background-color: #fee2e2"
            return [color] * len(row)

        st.dataframe(
            acc_display_df.style.apply(highlight_accuracy, axis=1),
            use_container_width=True
        )

        # Expander untuk lihat baris bermasalah
        with st.expander("🔎 Lihat baris yang tidak valid per aspek"):
            for chk in accuracy_checks:
                if chk["Tidak Valid"] > 0:
                    st.write(f"**{chk['Aspek']}** — {chk['Tidak Valid']} baris tidak valid")
                    idx = chk["invalid_rows"][:20]
                    if idx:
                        st.dataframe(df.loc[df.index.intersection(idx)], use_container_width=True)

        # ======================================================
        # 3️⃣ SKOR AKURASI KESELURUHAN
        # ======================================================
        total_checked = sum(c["Diperiksa"] for c in accuracy_checks)
        total_valid = sum(c["Valid"] for c in accuracy_checks)
        accuracy_score = round((total_valid / total_checked) * 100, 2) if total_checked else 0

        st.markdown("### ⭐ Skor Akurasi Data Keseluruhan")
        render_stat_cards([
            {"value": f"{accuracy_score:.1f}", "label": "Skor Akurasi / 100",
             "tone": "success" if accuracy_score >= 95 else ("warning" if accuracy_score >= 80 else "danger")},
            {"value": int(total_checked), "label": "Total Nilai Diperiksa", "tone": "neutral"},
            {"value": int(total_checked - total_valid), "label": "Total Nilai Tidak Valid",
             "tone": "danger" if (total_checked - total_valid) else "success"},
        ])

        if accuracy_score >= 95:
            st.success(" Akurasi data karyawan sangat baik — layak dijadikan dasar keputusan HR.")
        elif accuracy_score >= 80:
            st.warning("Akurasi data cukup baik, namun beberapa nilai perlu diverifikasi ulang ke sumber aslinya.")
        else:
            st.error(" Akurasi data rendah — disarankan verifikasi manual sebelum digunakan untuk pengambilan keputusan.")

    st.session_state["accuracy_score"] = accuracy_score
    st.session_state["accuracy_checks"] = accuracy_checks
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Kembali ke Data Quality"):
            st.session_state.page = "Data Quality"
            st.rerun()
    with col2:
        if st.button("➡️ Lanjut ke Ringkasan Eksekutif"):
            st.session_state.page = "Ringkasan Eksekutif"
            st.rerun()


# =========================================================
# STEP 5 — RINGKASAN EKSEKUTIF
# =========================================================
elif st.session_state.page == "Ringkasan Eksekutif":

    st.subheader("Step 5 — Ringkasan Eksekutif Kualitas & Akurasi Data Karyawan")

    if "quality_score" not in st.session_state:
        st.warning(" Jalankan Step 3 (Data Quality) terlebih dahulu")
        st.stop()

    quality_score = st.session_state.get("quality_score", 0)
    accuracy_score = st.session_state.get("accuracy_score")
    quality_df = st.session_state.get("quality_df")
    dup_id_count = st.session_state.get("dup_id_count", 0)
    id_col = st.session_state.get("id_col")

    # ======================================================
    # 1️⃣ SKOR GABUNGAN
    # ======================================================
    if accuracy_score is not None:
        overall_score = round((quality_score * 0.5) + (accuracy_score * 0.5), 1)
    else:
        overall_score = quality_score

    render_stat_cards([
        {"value": f"{quality_score}", "label": "Skor Kualitas Struktur / 100",
         "tone": "success" if quality_score >= 85 else ("warning" if quality_score >= 70 else "danger")},
        {"value": f"{accuracy_score:.1f}" if accuracy_score is not None else "N/A", "label": "Skor Akurasi Data / 100",
         "tone": "success" if (accuracy_score is not None and accuracy_score >= 85) else ("warning" if (accuracy_score is not None and accuracy_score >= 70) else ("danger" if accuracy_score is not None else "neutral"))},
        {"value": f"{overall_score}", "label": "Skor Keseluruhan / 100",
         "tone": "success" if overall_score >= 85 else ("warning" if overall_score >= 70 else "danger")},
    ])

    if overall_score >= 85:
        status = "🟢 Data Sangat Layak"
        tone = st.success
    elif overall_score >= 70:
        status = "🟡 Data Cukup Layak, Perlu Perbaikan Ringan"
        tone = st.warning
    else:
        status = "🔴 Data Belum Layak, Perlu Perbaikan Signifikan"
        tone = st.error

    tone(f"Status kesiapan data karyawan saat ini: **{status}**")

    # ======================================================
    # 2️⃣ TEMUAN UTAMA
    # ======================================================
    st.markdown("### Temuan Utama")

    findings = []

    if quality_df is not None:
        n_missing_high = int((quality_df["Status"] == "Missing Tinggi").sum())
        n_missing_med = int((quality_df["Status"] == "Missing Sedang").sum())
        if n_missing_high > 0:
            findings.append(f"Terdapat **{n_missing_high} kolom** dengan missing value tinggi (>30%) yang berisiko mendistorsi analisis HR.")
        if n_missing_med > 0:
            findings.append(f"Terdapat **{n_missing_med} kolom** dengan missing value sedang (5–30%) yang perlu dilengkapi.")

    if id_col and dup_id_count > 0:
        findings.append(f"Ditemukan **{dup_id_count} ID karyawan duplikat** pada kolom '{id_col}' — berisiko duplikasi identitas pegawai.")

    fuzzy_dup_count_summary = st.session_state.get("fuzzy_dup_count", 0)
    contact_dup_count_summary = st.session_state.get("contact_dup_count", 0)
    if fuzzy_dup_count_summary > 0:
        findings.append(f"Ditemukan **{fuzzy_dup_count_summary} pasangan nama yang sangat mirip** — kemungkinan orang yang sama tercatat dengan ID berbeda.")
    if contact_dup_count_summary > 0:
        findings.append(f"Ditemukan **{contact_dup_count_summary} baris** dengan nomor telepon/email yang sama dipakai oleh ID karyawan berbeda.")

    accuracy_checks = st.session_state.get("accuracy_checks", [])
    problematic_aspects = [c for c in accuracy_checks if c["Diperiksa"] and (c["Tidak Valid"] / c["Diperiksa"]) > 0.05]
    for c in problematic_aspects:
        pct = round((c["Tidak Valid"] / c["Diperiksa"]) * 100, 1)
        findings.append(f"Aspek **{c['Aspek']}** memiliki {pct}% nilai tidak valid dari total data yang diperiksa.")

    if not findings:
        findings.append("Tidak ditemukan masalah struktural maupun akurasi yang signifikan pada data karyawan.")

    for f in findings[:6]:
        st.write("•", f)

    # ======================================================
    # 3️⃣ REKOMENDASI TINDAKAN
    # ======================================================
    st.markdown("###  Rekomendasi Tindakan")

    recommendations = []

    if overall_score < 70:
        recommendations.append("Lakukan audit data karyawan secara menyeluruh sebelum digunakan untuk pelaporan atau pengambilan keputusan HR.")
    if id_col and dup_id_count > 0:
        recommendations.append(f"Tinjau dan konsolidasikan {dup_id_count} ID karyawan duplikat pada kolom '{id_col}' bersama tim HRIS.")
    if fuzzy_dup_count_summary > 0:
        recommendations.append(f"Verifikasi manual {fuzzy_dup_count_summary} pasangan nama mirip yang ditandai di Step 2 — pastikan bukan duplikat data pegawai yang sama.")
    if contact_dup_count_summary > 0:
        recommendations.append(f"Klarifikasi {contact_dup_count_summary} baris dengan kontak (HP/email) yang dipakai lebih dari satu ID karyawan.")
    if quality_df is not None and (quality_df["Status"] == "Missing Tinggi").any():
        recommendations.append("Lengkapi kolom dengan missing value tinggi melalui verifikasi ulang ke sumber data asli (bukan hanya imputasi otomatis).")
    if problematic_aspects:
        recommendations.append("Verifikasi ulang nilai-nilai yang tidak valid (format email/telepon, tanggal, rentang usia, atau gaji) langsung ke data sumber HRIS.")
    if not recommendations:
        recommendations.append("Data sudah dalam kondisi baik — lanjutkan proses monitoring data secara berkala (misalnya triwulanan).")

    for idx, r in enumerate(recommendations[:5], 1):
        st.write(f"{idx}. {r}")

    st.caption(
        "Ringkasan ini dihasilkan otomatis berdasarkan pemeriksaan struktur, duplikasi, missing value, "
        "dan akurasi data karyawan pada tahap-tahap sebelumnya."
    )

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Kembali ke Data Accuracy"):
            st.session_state.page = "Data Accuracy"
            st.rerun()
    with col2:
        if st.button("🔄 Mulai Analisis Baru"):
            st.session_state.clear()
            st.rerun()
