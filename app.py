"""Dashboard BI Emisi Kapal EU MRV 2024 (Kelompok 11). Jalankan: streamlit run app.py"""
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="BI Emisi Kapal EU MRV 2024", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, "data")
BIRU, ORANYE, HIJAU = "#257de0", "#f47230", "#00b894"
KELAS_WARNA = {"Rendah": "#00b894", "Sedang": "#f2a600", "Tinggi": "#ec4647"}


@st.cache_data
def muat():
    f = pd.read_csv(os.path.join(D, "fact_kapal.csv"))
    j = pd.read_csv(os.path.join(D, "dim_jenis_kapal.csv"))
    p = pd.read_csv(os.path.join(D, "dim_perusahaan.csv"))
    v = pd.read_csv(os.path.join(D, "dim_verifier.csv"))
    e = pd.read_csv(os.path.join(D, "dim_efisiensi.csv"))
    k = pd.read_csv(os.path.join(D, "mrv_kamus_kolom.csv"), encoding="utf-8-sig")
    f = (f.merge(j, on="jenis_key").merge(p[["perusahaan_key", "perusahaan"]], on="perusahaan_key")
          .merge(v[["verifier_key", "negara_verifier"]], on="verifier_key").merge(e, on="efisiensi_key"))
    f["co2_per_jam_laut"] = f.co2_ton / f.jam_di_laut.where(f.jam_di_laut > 0)
    f["kelas_emisi"] = np.select([f.co2_ton < 5000, f.co2_ton < 25000], ["Rendah", "Sedang"], "Tinggi")
    return f, k


F, KAMUS = muat()


def fmt(x, d=0):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ---- Penyaring (F8)
st.sidebar.title("Penyaring")
sel_jenis = st.sidebar.multiselect("Jenis kapal", sorted(F.jenis_kapal.unique()))
sel_efis = st.sidebar.multiselect("Standar efisiensi", sorted(F.efisiensi.unique()))
sel_es = st.sidebar.multiselect("Kelas es", ["Ya", "Tidak"])
sel_neg = st.sidebar.multiselect("Negara verifier", sorted(F.negara_verifier.dropna().unique()))
halaman = st.sidebar.radio("Halaman", ["Ikhtisar", "Konsentrasi", "Efisiensi dan benchmark", "Kualitas data", "Kamus data"])

X = F.copy()
for kol, sel in [("jenis_kapal", sel_jenis), ("efisiensi", sel_efis), ("kelas_es", sel_es), ("negara_verifier", sel_neg)]:
    if sel:
        X = X[X[kol].isin(sel)]
st.sidebar.caption(f"{fmt(len(X))} dari {fmt(len(F))} kapal terpilih")

st.title("Emisi CO2 Kapal di Pelabuhan Uni Eropa, 2024")
st.caption("Sumber: EU MRV, laporan penuh (14.187 kapal di atas 5.000 GT). Data tahunan, bukan realtime; tidak mewakili seluruh pelayaran dunia.")
if X.empty:
    st.warning("Tidak ada kapal yang cocok dengan penyaring.")
    st.stop()

total = X.co2_ton.sum()

if halaman == "Ikhtisar":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total emisi CO2 (ton)", fmt(total))
    c2.metric("Jumlah kapal", fmt(X.imo_number.nunique()))
    c3.metric("CO2 per kapal (ton)", f"rata-rata {fmt(X.co2_ton.mean())}", f"median {fmt(X.co2_ton.median())}", delta_color="off")
    c4.metric("Pangsa CO2 di pelabuhan", f"{fmt(X.co2_di_pelabuhan_ton.sum() / total * 100, 2)}%")
    a, b = st.columns([2, 1])
    g = X.groupby("jenis_kapal", as_index=False).co2_ton.sum().sort_values("co2_ton")
    g["pangsa"] = g.co2_ton / total * 100
    fig = px.bar(g, x="co2_ton", y="jenis_kapal", orientation="h", color_discrete_sequence=[BIRU],
                 labels={"co2_ton": "CO2 (ton)", "jenis_kapal": ""}, title="Emisi per jenis kapal", hover_data={"pangsa": ":.1f"})
    a.plotly_chart(fig, width="stretch")
    k = X.groupby("kelas_emisi", as_index=False).imo_number.nunique()
    fig = px.pie(k, names="kelas_emisi", values="imo_number", hole=0.55, color="kelas_emisi",
                 color_discrete_map=KELAS_WARNA, title="Kapal menurut kelas emisi")
    b.plotly_chart(fig, width="stretch")
    st.caption("Kelas emisi: Rendah di bawah 5.000 ton, Sedang 5.000 sampai di bawah 25.000 ton, Tinggi 25.000 ton ke atas.")

elif halaman == "Konsentrasi":
    a, b = st.columns(2)
    t10 = (X.groupby("perusahaan").agg(co2=("co2_ton", "sum"), kapal=("imo_number", "nunique"))
             .sort_values("co2", ascending=False).head(10).reset_index())
    t10["pangsa_%"] = (t10.co2 / total * 100).round(1)
    fig = px.bar(t10.sort_values("co2"), x="co2", y="perusahaan", orientation="h", color_discrete_sequence=[BIRU],
                 labels={"co2": "CO2 (ton)", "perusahaan": ""}, title="10 perusahaan dengan emisi terbesar")
    a.plotly_chart(fig, width="stretch")
    b.markdown("**Kapal dengan emisi sangat tinggi (100.000 ton ke atas)**")
    tk = X[X.co2_ton >= 100000][["imo_number", "nama_kapal", "kelompok", "co2_ton"]].sort_values("co2_ton", ascending=False)
    b.dataframe(tk.rename(columns={"imo_number": "IMO", "nama_kapal": "Kapal", "kelompok": "Kelompok", "co2_ton": "CO2 (ton)"}),
                width="stretch", hide_index=True)
    s = X.co2_ton.sort_values(ascending=False).reset_index(drop=True)
    kum = pd.DataFrame({"persen_kapal": (s.index + 1) / len(s) * 100, "persen_emisi": s.cumsum() / s.sum() * 100})
    fig = px.line(kum.iloc[::max(1, len(kum) // 400)], x="persen_kapal", y="persen_emisi",
                  labels={"persen_kapal": "Persen kapal (urut dari emisi terbesar)", "persen_emisi": "Persen emisi kumulatif"},
                  title="Kurva konsentrasi emisi")
    fig.update_traces(line_color=ORANYE)
    st.plotly_chart(fig, width="stretch")
    n1, n10 = max(1, int(len(s) * .01)), max(1, int(len(s) * .1))
    st.caption(f"1% kapal teratas menyumbang {fmt(s.head(n1).sum() / s.sum() * 100, 1)}% emisi; 10% teratas {fmt(s.head(n10).sum() / s.sum() * 100, 1)}%.")

elif halaman == "Efisiensi dan benchmark":
    a, b = st.columns(2)
    e = X.groupby("efisiensi", as_index=False).agg(kapal=("imo_number", "nunique"), co2=("co2_ton", "sum"), rata=("co2_ton", "mean"))
    fig = px.bar(e, x="efisiensi", y="rata", color_discrete_sequence=[BIRU], text=e.rata.round(0),
                 labels={"rata": "Rata-rata CO2 per kapal (ton)", "efisiensi": "Standar efisiensi"}, title="CO2 rata-rata menurut standar efisiensi")
    a.plotly_chart(fig, width="stretch")
    ok = X[(X.co2_ton > 0) & X.co2_per_jam_laut.notna()]
    h = ok.groupby("jenis_kapal", as_index=False)[["co2_ton", "jam_di_laut"]].sum()
    h["ton_per_jam"] = h.co2_ton / h.jam_di_laut
    h = h.sort_values("ton_per_jam")
    fig = px.bar(h, x="ton_per_jam", y="jenis_kapal", orientation="h", color_discrete_sequence=[ORANYE],
                 labels={"ton_per_jam": "CO2 per jam di laut (ton)", "jenis_kapal": ""}, title="Intensitas per jenis kapal")
    b.plotly_chart(fig, width="stretch")
    sm = ok.sample(min(3000, len(ok)), random_state=1)
    fig = px.scatter(sm, x="jam_di_laut", y="co2_ton", color="kelompok", opacity=.6, hover_name="nama_kapal",
                     labels={"jam_di_laut": "Jam di laut", "co2_ton": "CO2 (ton)"}, title="Jam di laut lawan CO2 (sampel 3.000 kapal)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Intensitas dihitung dari kapal ber-CO2 lebih dari nol dan jam laut lebih dari nol. Rata-rata antar-standar tidak dikendalikan per jenis kapal, jadi bukan bukti satu standar lebih boros.")

elif halaman == "Kualitas data":
    st.subheader("Hasil pengecekan data (14.187 kapal)")
    q = pd.DataFrame([
        ["CO2 bernilai nol", int((F.co2_ton == 0).sum()), "Dipertahankan; dikecualikan dari ukuran intensitas"],
        ["Jam di laut nol", int((F.jam_di_laut == 0).sum()), "CO2 per jam laut dikosongkan"],
        ["CO2 per jarak kosong", int(F.co2_per_jarak_kg_nm.isna().sum()), "Dari teks 'Division by zero!' di sumber, diubah menjadi kosong"],
        ["CO2 per kerja massa kosong", int(F.co2_per_kerja_massa.isna().sum()), "Dibiarkan kosong"],
        ["Pelabuhan registrasi kosong", int(F.pelabuhan_registrasi.isna().sum()), "Dibiarkan kosong"],
        ["Nomor IMO kapal tidak unik", int(F.imo_number.duplicated().sum()), "Tidak ada pelanggaran"],
        ["CO2 negatif", int((F.co2_ton < 0).sum()), "Tidak ada pelanggaran"],
    ], columns=["Pengecekan", "Jumlah kapal", "Penanganan"])
    st.dataframe(q, width="stretch", hide_index=True)
    st.caption("Catatan lain: nama perusahaan tidak seragam sehingga peringkat perusahaan bisa terpecah; sheet Partial (1.027 kapal) tidak dianalisis.")

else:
    META = os.path.join(D, "Metadata_Repository_EU_MRV.xlsx")
    t1, t2, t3, t4, t5 = st.tabs(["Elemen model", "Indikator DAX", "Aturan kualitas", "Peta BI Roadmap", "Kolom sumber"])
    if os.path.exists(META):
        with t1:
            st.dataframe(pd.read_excel(META, sheet_name="Metadata_Elemen").fillna(""), width="stretch", hide_index=True)
        with t2:
            st.dataframe(pd.read_excel(META, sheet_name="Indikator_DAX").fillna(""), width="stretch", hide_index=True)
        with t3:
            st.dataframe(pd.read_excel(META, sheet_name="Aturan_Kualitas").fillna(""), width="stretch", hide_index=True)
        with t4:
            st.dataframe(pd.read_excel(META, sheet_name="Roadmap_16_Langkah").fillna(""), width="stretch", hide_index=True)
    else:
        st.info("Berkas Metadata_Repository_EU_MRV.xlsx belum ada di folder data.")
    with t5:
        cari = st.text_input("Cari kolom")
        kd = KAMUS if not cari else KAMUS[KAMUS.apply(lambda r: cari.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
        st.dataframe(kd, width="stretch", hide_index=True)
