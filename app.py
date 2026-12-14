import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & STYLING
# ==============================================================================
st.set_page_config(
    page_title="Jaya Jaya Institut - Student Dropout Early Warning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(90deg, #1E3A8A 0%, #2563EB 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            color: white;
            margin-bottom: 1.5rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: white;
        }
        .main-header p {
            margin: 0.4rem 0 0 0;
            font-size: 0.98rem;
            color: #E0E7FF;
        }
        .risk-box-high {
            background-color: #FEF2F2;
            border-left: 6px solid #DC2626;
            padding: 1rem 1.25rem;
            border-radius: 8px;
            color: #7F1D1D;
        }
        .risk-box-medium {
            background-color: #FFFBEB;
            border-left: 6px solid #D97706;
            padding: 1rem 1.25rem;
            border-radius: 8px;
            color: #78350F;
        }
        .risk-box-low {
            background-color: #F0FDF4;
            border-left: 6px solid #16A34A;
            padding: 1rem 1.25rem;
            border-radius: 8px;
            color: #14532D;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# MAPPING LABEL & FEATURE ENGINEERING (IDENTIK DENGAN NOTEBOOK)
# ==============================================================================
COURSE_MAP = {
    33: "Biofuel Production Technologies",
    171: "Animation & Multimedia Design",
    8014: "Social Service (Evening)",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equinculture",
    9147: "Management",
    9238: "Social Service",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising & Marketing Mgmt",
    9773: "Journalism & Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}
COURSE_NAME_TO_CODE = {v: k for k, v in COURSE_MAP.items()}

MARITAL_MAP = {
    1: "Single",
    2: "Married",
    3: "Widower",
    4: "Divorced",
    5: "Facto Union",
    6: "Legally Separated",
}
MARITAL_NAME_TO_CODE = {v: k for k, v in MARITAL_MAP.items()}

RAW_FEATURES = [
    "Course",
    "Daytime_evening_attendance",
    "Marital_status",
    "Gender",
    "Age_at_enrollment",
    "Displaced",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Scholarship_holder",
    "Previous_qualification_grade",
    "Admission_grade",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering identik dengan tahap training di notebook.ipynb."""
    d = data[RAW_FEATURES].copy()

    d["Approval_rate_1st_sem"] = np.where(
        d["Curricular_units_1st_sem_enrolled"] > 0,
        d["Curricular_units_1st_sem_approved"] / d["Curricular_units_1st_sem_enrolled"],
        0.0,
    )
    d["Approval_rate_2nd_sem"] = np.where(
        d["Curricular_units_2nd_sem_enrolled"] > 0,
        d["Curricular_units_2nd_sem_approved"] / d["Curricular_units_2nd_sem_enrolled"],
        0.0,
    )
    d["Total_approved"] = (
        d["Curricular_units_1st_sem_approved"] + d["Curricular_units_2nd_sem_approved"]
    )
    d["Total_enrolled"] = (
        d["Curricular_units_1st_sem_enrolled"] + d["Curricular_units_2nd_sem_enrolled"]
    )
    d["Overall_approval_rate"] = np.where(
        d["Total_enrolled"] > 0,
        d["Total_approved"] / d["Total_enrolled"],
        0.0,
    )
    d["Grade_diff_2nd_1st"] = (
        d["Curricular_units_2nd_sem_grade"] - d["Curricular_units_1st_sem_grade"]
    )
    d["Avg_grade_2sem"] = (
        d["Curricular_units_1st_sem_grade"] + d["Curricular_units_2nd_sem_grade"]
    ) / 2.0
    d["Financial_risk"] = (
        (d["Tuition_fees_up_to_date"] == 0) | (d["Debtor"] == 1)
    ).astype(int)

    return d


@st.cache_resource
def load_artifact(path: str = "student_dropout_model.joblib"):
    if not os.path.exists(path):
        st.error(f"File model '{path}' tidak ditemukan di direktori aplikasi.")
        st.stop()
    return joblib.load(path)


@st.cache_data
def load_enrolled_data(path: str = "enrolled_predictions.csv"):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def make_gauge_chart(prob: float, threshold: float) -> go.Figure:
    """Membuat visualisasi gauge probabilitas risiko dropout."""
    prob_pct = prob * 100
    thr_pct = threshold * 100
    bar_color = "#DC2626" if prob >= threshold else ("#D97706" if prob >= 0.30 else "#16A34A")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 36}},
            title={"text": "Probabilitas Risiko Dropout", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 30], "color": "#DCFCE7"},
                    {"range": [30, thr_pct], "color": "#FEF3C7"},
                    {"range": [thr_pct, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 4},
                    "thickness": 0.75,
                    "value": thr_pct,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def generate_recommendations(row: dict, prob: float, threshold: float) -> list[str]:
    """Menyusun rekomendasi tindakan spesifik sesuai profil mahasiswa."""
    recs = []
    if row["Tuition_fees_up_to_date"] == 0 or row["Debtor"] == 1:
        recs.append(
            "**Intervensi Finansial Segera:** Hubungi mahasiswa untuk penjadwalan cicilan SPP, keringanan tunggakan, atau verifikasi kelayakan bantuan biaya kuliah."
        )
    if row["Scholarship_holder"] == 0 and prob >= threshold:
        recs.append(
            "**Evaluasi Akses Beasiswa:** Tawarkan informasi beasiswa internal/eksternal karena mahasiswa non-beasiswa memiliki risiko *dropout* 3x lebih tinggi."
        )

    tot_enr = row["Curricular_units_1st_sem_enrolled"] + row["Curricular_units_2nd_sem_enrolled"]
    tot_app = row["Curricular_units_1st_sem_approved"] + row["Curricular_units_2nd_sem_approved"]
    app_rate = (tot_app / tot_enr) if tot_enr > 0 else 0.0

    if app_rate < 0.60:
        recs.append(
            f"**Bimbingan Akademik Intensif:** Rasio kelulusan mata kuliah baru mencapai **{app_rate:.1%}** ({tot_app}/{tot_enr} MK). Jadwalkan sesi wajib bersama dosen pembimbing akademik dan program *peer tutoring*."
        )
    if row["Curricular_units_2nd_sem_grade"] < row["Curricular_units_1st_sem_grade"] - 1.5:
        recs.append(
            "**Pemantauan Tren Nilai Menurun:** Terjadi penurunan nilai signifikan dari Semester 1 ke Semester 2. Lakukan evaluasi beban SKS dan kendala belajar."
        )
    if row["Daytime_evening_attendance"] == 0 and prob >= 0.30:
        recs.append(
            "**Fleksibilitas Kelas Malam:** Sediakan akses rekaman materi/konsultasi daring bagi mahasiswa kelas malam yang berpotensi membagi waktu dengan pekerjaan."
        )
    if not recs:
        recs.append(
            "**Pertahankan Performa:** Performa akademik dan status finansial tergolong baik. Lanjutkan pemantauan rutin setiap akhir semester."
        )
    return recs


# ==============================================================================
# INISIALISASI SESSION STATE UNTUK PRESET 1-KLIK
# ==============================================================================
DEFAULT_INPUT = {
    "course_name": "Informatics Engineering",
    "attendance": "Daytime",
    "marital_name": "Single",
    "gender": "Male",
    "age": 20,
    "displaced": "Tidak",
    "debtor": "Tidak",
    "tuition": "Lancar (Yes)",
    "scholarship": "Non-Beasiswa",
    "prev_grade": 130.0,
    "adm_grade": 127.0,
    "sem1_enr": 6,
    "sem1_eval": 6,
    "sem1_app": 5,
    "sem1_grade": 12.5,
    "sem2_enr": 6,
    "sem2_eval": 6,
    "sem2_app": 5,
    "sem2_grade": 12.5,
}

for k, v in DEFAULT_INPUT.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset_high_risk():
    st.session_state.update(
        {
            "course_name": "Informatics Engineering",
            "attendance": "Evening",
            "marital_name": "Single",
            "gender": "Male",
            "age": 27,
            "displaced": "Tidak",
            "debtor": "Ya (Berutang)",
            "tuition": "Menunggak (No)",
            "scholarship": "Non-Beasiswa",
            "prev_grade": 120.0,
            "adm_grade": 118.0,
            "sem1_enr": 6,
            "sem1_eval": 6,
            "sem1_app": 2,
            "sem1_grade": 8.5,
            "sem2_enr": 6,
            "sem2_eval": 5,
            "sem2_app": 1,
            "sem2_grade": 6.0,
        }
    )


def apply_preset_safe():
    st.session_state.update(
        {
            "course_name": "Nursing",
            "attendance": "Daytime",
            "marital_name": "Single",
            "gender": "Female",
            "age": 19,
            "displaced": "Ya (Perantau)",
            "debtor": "Tidak",
            "tuition": "Lancar (Yes)",
            "scholarship": "Beasiswa",
            "prev_grade": 145.0,
            "adm_grade": 140.0,
            "sem1_enr": 6,
            "sem1_eval": 6,
            "sem1_app": 6,
            "sem1_grade": 14.2,
            "sem2_enr": 6,
            "sem2_eval": 6,
            "sem2_app": 6,
            "sem2_grade": 14.5,
        }
    )


# ==============================================================================
# MUAT MODEL & SIDEBAR
# ==============================================================================
artifact = load_artifact()
model = artifact["model"]
model_name = artifact.get("model_name", "Tuned Gradient Boosting")
threshold = float(artifact["threshold"])
metrics = artifact.get("metrics", {})

with st.sidebar:
    st.markdown("## 🎓 Jaya Jaya Institut")
    st.caption("Sistem Peringatan Dini Risiko Dropout Mahasiswa")
    st.divider()

    st.markdown("### Informasi Model ML")
    st.write(f"**Algoritma:** {model_name}")
    st.write(f"**Optimal Threshold:** `{threshold:.3f}`")
    if metrics:
        c1, c2 = st.columns(2)
        c1.metric("Test ROC-AUC", f"{metrics.get('test_roc_auc', 0):.4f}")
        c2.metric("Test Accuracy", f"{metrics.get('test_accuracy', 0)*100:.2f}%")
        c3, c4 = st.columns(2)
        c3.metric("Recall Dropout", f"{metrics.get('test_recall', 0)*100:.2f}%")
        c4.metric("F1-Score", f"{metrics.get('test_f1', 0):.4f}")

    st.divider()
    st.markdown("### Kategori Tingkat Risiko")
    st.markdown(
        f"""
        - 🟢 **Low Risk:** `< 30,0%`
        - 🟡 **Medium Risk:** `30,0% – {threshold*100:.1f}%`
        - 🔴 **High Risk (Dropout):** `≥ {threshold*100:.1f}%`
        """
    )

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>🎓 Student Dropout Early Warning System</h1>
        <p>Prototipe Prediksi Risiko Dropout & Monitoring Mahasiswa Aktif — Jaya Jaya Institut</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Prediksi Individu",
        "🚨 Early Warning Mahasiswa Aktif (Enrolled)",
        "📂 Prediksi Massal (Upload CSV)",
    ]
)

# ==============================================================================
# TAB 1: PREDIKSI INDIVIDU
# ==============================================================================
with tab1:
    st.subheader("Simulasi & Prediksi Risiko Dropout per Mahasiswa")
    st.write(
        "Masukkan profil mahasiswa di bawah ini atau gunakan tombol **contoh cepat** untuk menguji respons model secara langsung."
    )

    pcol1, pcol2, _ = st.columns([1.2, 1.2, 2.6])
    pcol1.button(
        "🔴 Isi Contoh: Risiko Tinggi",
        on_click=apply_preset_high_risk,
        use_container_width=True,
    )
    pcol2.button(
        "🟢 Isi Contoh: Potensi Lulus",
        on_click=apply_preset_safe,
        use_container_width=True,
    )

    with st.form("prediction_form"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("#### 1. Profil & Demografi")
            course_name = st.selectbox(
                "Program Studi (Course)",
                options=sorted(COURSE_NAME_TO_CODE.keys()),
                key="course_name",
            )
            attendance = st.selectbox(
                "Waktu Perkuliahan",
                options=["Daytime", "Evening"],
                key="attendance",
            )
            marital_name = st.selectbox(
                "Status Pernikahan",
                options=list(MARITAL_NAME_TO_CODE.keys()),
                key="marital_name",
            )
            gender = st.selectbox("Gender", options=["Female", "Male"], key="gender")
            age = st.number_input(
                "Usia Saat Mendaftar (Tahun)",
                min_value=17,
                max_value=70,
                step=1,
                key="age",
            )
            displaced = st.selectbox(
                "Status Perantau (Displaced)",
                options=["Tidak", "Ya (Perantau)"],
                key="displaced",
            )

        with col_b:
            st.markdown("#### 2. Finansial & Nilai Masuk")
            tuition = st.selectbox(
                "Status Pembayaran SPP",
                options=["Lancar (Yes)", "Menunggak (No)"],
                key="tuition",
            )
            debtor = st.selectbox(
                "Memiliki Tunggakan (Debtor)",
                options=["Tidak", "Ya (Berutang)"],
                key="debtor",
            )
            scholarship = st.selectbox(
                "Status Beasiswa",
                options=["Non-Beasiswa", "Beasiswa"],
                key="scholarship",
            )
            prev_grade = st.number_input(
                "Nilai Pendidikan Sebelumnya (0–200)",
                min_value=0.0,
                max_value=200.0,
                step=1.0,
                key="prev_grade",
            )
            adm_grade = st.number_input(
                "Nilai Masuk / Admission Grade (0–200)",
                min_value=0.0,
                max_value=200.0,
                step=1.0,
                key="adm_grade",
            )

        with col_c:
            st.markdown("#### 3. Akademik Semester 1 & 2")
            s1_1, s1_2 = st.columns(2)
            sem1_enr = s1_1.number_input(
                "MK Diambil Sem 1", min_value=0, max_value=30, step=1, key="sem1_enr"
            )
            sem1_eval = s1_2.number_input(
                "Evaluasi Sem 1", min_value=0, max_value=50, step=1, key="sem1_eval"
            )
            s1_3, s1_4 = st.columns(2)
            sem1_app = s1_3.number_input(
                "MK Lulus Sem 1", min_value=0, max_value=30, step=1, key="sem1_app"
            )
            sem1_grade = s1_4.number_input(
                "Nilai Sem 1 (0–20)",
                min_value=0.0,
                max_value=20.0,
                step=0.1,
                key="sem1_grade",
            )

            s2_1, s2_2 = st.columns(2)
            sem2_enr = s2_1.number_input(
                "MK Diambil Sem 2", min_value=0, max_value=30, step=1, key="sem2_enr"
            )
            sem2_eval = s2_2.number_input(
                "Evaluasi Sem 2", min_value=0, max_value=50, step=1, key="sem2_eval"
            )
            s2_3, s2_4 = st.columns(2)
            sem2_app = s2_3.number_input(
                "MK Lulus Sem 2", min_value=0, max_value=30, step=1, key="sem2_app"
            )
            sem2_grade = s2_4.number_input(
                "Nilai Sem 2 (0–20)",
                min_value=0.0,
                max_value=20.0,
                step=0.1,
                key="sem2_grade",
            )

        submitted = st.form_submit_button(
            "🚀 Jalankan Prediksi Risiko Dropout",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        input_row = {
            "Course": COURSE_NAME_TO_CODE[course_name],
            "Daytime_evening_attendance": 1 if attendance == "Daytime" else 0,
            "Marital_status": MARITAL_NAME_TO_CODE[marital_name],
            "Gender": 1 if gender == "Male" else 0,
            "Age_at_enrollment": int(age),
            "Displaced": 1 if displaced == "Ya (Perantau)" else 0,
            "Debtor": 1 if debtor == "Ya (Berutang)" else 0,
            "Tuition_fees_up_to_date": 1 if tuition == "Lancar (Yes)" else 0,
            "Scholarship_holder": 1 if scholarship == "Beasiswa" else 0,
            "Previous_qualification_grade": float(prev_grade),
            "Admission_grade": float(adm_grade),
            "Curricular_units_1st_sem_enrolled": int(sem1_enr),
            "Curricular_units_1st_sem_evaluations": int(sem1_eval),
            "Curricular_units_1st_sem_approved": int(min(sem1_app, sem1_enr)),
            "Curricular_units_1st_sem_grade": float(sem1_grade),
            "Curricular_units_2nd_sem_enrolled": int(sem2_enr),
            "Curricular_units_2nd_sem_evaluations": int(sem2_eval),
            "Curricular_units_2nd_sem_approved": int(min(sem2_app, sem2_enr)),
            "Curricular_units_2nd_sem_grade": float(sem2_grade),
        }

        input_df = pd.DataFrame([input_row])
        X_input = engineer_features(input_df)
        prob = float(model.predict_proba(X_input)[0, 1])

        st.divider()
        res_left, res_right = st.columns([1, 1.35])

        with res_left:
            st.plotly_chart(make_gauge_chart(prob, threshold), use_container_width=True)

        with res_right:
            if prob >= threshold:
                st.markdown(
                    f"""
                    <div class="risk-box-high">
                        <h3 style="margin-top:0;">🔴 PREDIKSI: RISIKO TINGGI DROPOUT</h3>
                        <p style="margin-bottom:0;">
                            Probabilitas dropout sebesar <b>{prob:.1%}</b> (melampaui batas threshold <b>{threshold:.1%}</b>).
                            Mahasiswa ini <b>perlu segera diprioritaskan</b> untuk menerima bimbingan akademik dan/atau pendampingan finansial.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif prob >= 0.30:
                st.markdown(
                    f"""
                    <div class="risk-box-medium">
                        <h3 style="margin-top:0;">🟡 PREDIKSI: RISIKO SEDANG (WASPADA)</h3>
                        <p style="margin-bottom:0;">
                            Probabilitas dropout sebesar <b>{prob:.1%}</b> (berada di zona waspada 30%–{threshold:.1%}).
                            Disarankan dilakukan pemantauan berkala dan sesi konsultasi preventif bersama dosen wali.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-box-low">
                        <h3 style="margin-top:0;">🟢 PREDIKSI: POTENSI LULUS (AMAN)</h3>
                        <p style="margin-bottom:0;">
                            Probabilitas dropout rendah sebesar <b>{prob:.1%}</b> (di bawah 30%).
                            Profil akademik dan finansial mahasiswa berada pada jalur yang sehat menuju kelulusan.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### Ringkasan Indikator Kunci")
            k1, k2, k3 = st.columns(3)
            k1.metric("Rasio Kelulusan MK", f"{X_input['Overall_approval_rate'].iloc[0]:.1%}")
            k2.metric("Rata-rata Nilai 2 Sem", f"{X_input['Avg_grade_2sem'].iloc[0]:.2f} / 20")
            fin_label = "Berisiko" if X_input["Financial_risk"].iloc[0] == 1 else "Aman"
            k3.metric("Status Finansial", fin_label)

            st.markdown("#### Rekomendasi Tindak Lanjut")
            for rec in generate_recommendations(input_row, prob, threshold):
                st.markdown(f"- {rec}")

# ==============================================================================
# TAB 2: EARLY WARNING 794 MAHASISWA AKTIF (ENROLLED)
# ==============================================================================
with tab2:
    st.subheader("Daftar Prioritas Bimbingan: 794 Mahasiswa Aktif (Enrolled)")
    enr_df = load_enrolled_data()

    if enr_df is None:
        st.warning(
            "Berkas `enrolled_predictions.csv` belum ditemukan di direktori aplikasi. "
            "Jalankan tahap ekspor pada `notebook.ipynb` lalu letakkan berkasnya di folder yang sama dengan `app.py`."
        )
    else:
        total_enr = len(enr_df)
        high_cnt = int((enr_df["Risk_Level"] == "High").sum())
        med_cnt = int((enr_df["Risk_Level"] == "Medium").sum())
        low_cnt = int((enr_df["Risk_Level"] == "Low").sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Mahasiswa Aktif", f"{total_enr:,}")
        m2.metric("🔴 Risiko Tinggi (High)", f"{high_cnt:,}", f"{high_cnt/total_enr:.1%}", delta_color="inverse")
        m3.metric("🟡 Risiko Sedang (Medium)", f"{med_cnt:,}", f"{med_cnt/total_enr:.1%}", delta_color="off")
        m4.metric("🟢 Risiko Rendah (Low)", f"{low_cnt:,}", f"{low_cnt/total_enr:.1%}")

        st.divider()
        fcol1, fcol2 = st.columns(2)
        selected_risks = fcol1.multiselect(
            "Filter Tingkat Risiko",
            options=["High", "Medium", "Low"],
            default=["High", "Medium"],
        )
        selected_courses = fcol2.multiselect(
            "Filter Program Studi (kosongkan untuk semua)",
            options=sorted(enr_df["Course_Label"].dropna().unique().tolist()),
            default=[],
        )

        filtered = enr_df[enr_df["Risk_Level"].isin(selected_risks)].copy()
        if selected_courses:
            filtered = filtered[filtered["Course_Label"].isin(selected_courses)]
        filtered = filtered.sort_values("Dropout_Probability", ascending=False)

        vcol1, vcol2 = st.columns([1, 1.4])
        with vcol1:
            risk_counts = (
                enr_df["Risk_Level"]
                .value_counts()
                .reindex(["High", "Medium", "Low"])
                .reset_index()
            )
            risk_counts.columns = ["Risk_Level", "Jumlah"]
            fig_pie = px.pie(
                risk_counts,
                names="Risk_Level",
                values="Jumlah",
                hole=0.5,
                color="Risk_Level",
                color_discrete_map={"High": "#DC2626", "Medium": "#F59E0B", "Low": "#16A34A"},
                title="Distribusi Risiko Mahasiswa Aktif",
            )
            fig_pie.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

        with vcol2:
            top_courses = (
                enr_df[enr_df["Risk_Level"] == "High"]
                .groupby("Course_Label")
                .size()
                .sort_values(ascending=False)
                .head(8)
                .reset_index(name="Jumlah_High_Risk")
            )
            fig_bar = px.bar(
                top_courses.sort_values("Jumlah_High_Risk"),
                x="Jumlah_High_Risk",
                y="Course_Label",
                orientation="h",
                color_discrete_sequence=["#DC2626"],
                title="Top 8 Prodi dengan Mahasiswa Aktif Risiko Tinggi Terbanyak",
                labels={"Jumlah_High_Risk": "Jumlah Mahasiswa", "Course_Label": ""},
            )
            fig_bar.update_layout(height=340, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown(f"#### Tabel Prioritas Intervensi ({len(filtered)} Mahasiswa Terpilih)")
        display_cols = [
            "Student_Index",
            "Course_Label",
            "Age_at_enrollment",
            "Tuition_fees_up_to_date",
            "Scholarship_holder",
            "Curricular_units_1st_sem_approved",
            "Curricular_units_2nd_sem_approved",
            "Curricular_units_2nd_sem_grade",
            "Dropout_Probability",
            "Risk_Level",
        ]
        st.dataframe(
            filtered[[c for c in display_cols if c in filtered.columns]],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="⬇️ Unduh Daftar Terfilter (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="enrolled_priority_intervention.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 3: PREDIKSI MASSAL (BATCH CSV UPLOAD)
# ==============================================================================
with tab3:
    st.subheader("Prediksi Massal Menggunakan File CSV")
    st.write(
        "Unggah file CSV data mahasiswa (format koma `,` atau titik koma `;` seperti `data.csv`) "
        "yang memuat 19 fitur utama untuk menghasilkan prediksi risiko secara otomatis."
    )

    uploaded = st.file_uploader("Unggah berkas CSV mahasiswa", type=["csv"])
    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            sample_text = raw_bytes[:1024].decode("utf-8-sig", errors="ignore")
            sep = ";" if sample_text.count(";") > sample_text.count(",") else ","
            batch_df = pd.read_csv(pd.io.common.BytesIO(raw_bytes), sep=sep, encoding="utf-8-sig")

            missing = [c for c in RAW_FEATURES if c not in batch_df.columns]
            if missing:
                st.error(f"Kolom wajib berikut tidak ditemukan di file CSV: {missing}")
            else:
                X_batch = engineer_features(batch_df)
                probs = model.predict_proba(X_batch)[:, 1]
                preds = (probs >= threshold).astype(int)

                out_df = batch_df.copy()
                out_df["Dropout_Probability"] = probs.round(4)
                out_df["Predicted_Status"] = pd.Series(preds).map(
                    {0: "Potensi Lulus (Aman)", 1: "Risiko Dropout"}
                )
                out_df["Risk_Level"] = pd.cut(
                    out_df["Dropout_Probability"],
                    bins=[-0.01, 0.30, threshold, 1.01],
                    labels=["Low", "Medium", "High"],
                )

                b1, b2, b3 = st.columns(3)
                b1.metric("Total Data Diproses", f"{len(out_df):,}")
                b2.metric("Terdeteksi Risiko Tinggi", f"{int((preds == 1).sum()):,}")
                b3.metric("Persentase Risiko Tinggi", f"{preds.mean():.1%}")

                st.dataframe(out_df.head(50), use_container_width=True, hide_index=True)
                st.download_button(
                    label="⬇️ Unduh Seluruh Hasil Prediksi (CSV)",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="batch_dropout_predictions.csv",
                    mime="text/csv",
                )
        except Exception as e:
            st.error(f"Gagal memproses berkas CSV: {e}")