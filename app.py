"""Dashboard BI Emisi Kapal EU MRV 2024 (Kelompok 11). Jalankan: streamlit run app.py"""
import html
import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="BI Emisi Kapal EU MRV 2024", layout="wide")
BASE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(BASE, "data")
BIRU, ORANYE = "#257de0", "#f47230"
ABU = "#9aa5b1"
KELAS = ["Rendah", "Sedang", "Tinggi"]
SEMUA_JENIS = "Semua jenis kapal"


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
    # Penanda intensitas janggal (Langkah 13): selisih lebih dari 3 simpangan baku
    # pada skala log, dibandingkan dengan kapal sejenis di seluruh data.
    log_i = np.log(f.co2_per_jam_laut.where(f.co2_per_jam_laut > 0))
    per_jenis = log_i.groupby(f.jenis_kapal)
    f["median_jenis"] = f.co2_per_jam_laut.where(f.co2_per_jam_laut > 0).groupby(f.jenis_kapal).transform("median")
    f["intensitas_janggal"] = (log_i - per_jenis.transform("mean")).abs() > 3 * per_jenis.transform("std")
    return f, k


F, KAMUS = muat()


def fmt(x, d=0):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tampil(fig):
    """Menampilkan grafik dengan format angka Indonesia."""
    fig.update_layout(separators=",.")
    return fig


def tabel(df, desimal):
    """Tabel dengan format angka Indonesia; pengurutan kolom tetap numerik."""
    return df.style.format({kol: (lambda x, d=d: fmt(x, d)) for kol, d in desimal.items()}, na_rep="-")


def persen(bagian, seluruh, d=1):
    return f"{fmt(bagian / seluruh * 100, d)}%" if seluruh else "0%"


def insight(kolom, judul, *butir):
    """Kotak insight. Tiap butir berupa (label, teks); teks dihitung dari data yang sedang disaring."""
    isi = "".join(f"<p style='margin:0 0 .7rem 0'><b>{html.escape(l)}:</b> {html.escape(t)}</p>" for l, t in butir if t)
    kolom.markdown(
        "<div style='background:#ffe9a8;color:#2b2b2b;border:1px solid #e0b93c;border-radius:8px;"
        "padding:1rem 1.1rem .4rem 1.1rem;margin-top:.5rem;font-size:.95rem;line-height:1.5'>"
        f"<p style='margin:0 0 .7rem 0;font-size:1.05rem'><b>Insight {html.escape(judul)}</b></p>{isi}</div>",
        unsafe_allow_html=True)


def baris():
    """Satu baris berisi visual (kiri) dan kotak insight (kanan)."""
    return st.columns([5, 3], gap="medium")


st.sidebar.title("Halaman")
halaman = st.sidebar.radio("Halaman", ["Ikhtisar", "Konsentrasi", "Efisiensi dan benchmark", "Kualitas data", "Kamus data"],
                           label_visibility="collapsed")

# ---- Penyaring (F8)
st.sidebar.title("Penyaring")
sel_jenis = st.sidebar.multiselect("Jenis kapal", sorted(F.jenis_kapal.unique()), placeholder="Semua")
sel_efis = st.sidebar.multiselect("Standar efisiensi", sorted(F.efisiensi.unique()), placeholder="Semua")
sel_es = st.sidebar.multiselect("Kelas es", ["Ya", "Tidak"], placeholder="Semua")
sel_neg = st.sidebar.multiselect("Negara verifier", sorted(F.negara_verifier.dropna().unique()), placeholder="Semua")

X = F.copy()
for kol, sel in [("jenis_kapal", sel_jenis), ("efisiensi", sel_efis), ("kelas_es", sel_es), ("negara_verifier", sel_neg)]:
    if sel:
        X = X[X[kol].isin(sel)]
st.sidebar.caption(f"{fmt(len(X))} dari {fmt(len(F))} kapal terpilih")

st.title("Emisi CO2 Kapal dalam Pelaporan EU MRV 2024")
st.caption("Sumber: EU MRV, laporan penuh (14.187 kapal di atas 5.000 GT). Emisi mencakup pelayaran dari, ke, dan antar pelabuhan UE serta saat di pelabuhan. Data tahunan, bukan realtime; tidak mewakili seluruh pelayaran dunia.")
if X.empty:
    st.warning("Tidak ada kapal yang cocok dengan penyaring.")
    st.stop()

total = X.co2_ton.sum()

if halaman == "Ikhtisar":
    with st.container(horizontal=True, gap="medium"):
        for label, nilai in [
            ("Total emisi CO2 (ton)", fmt(total)),
            ("Jumlah kapal", fmt(X.imo_number.nunique())),
            ("Rata-rata per kapal (ton)", fmt(X.co2_ton.mean())),
            ("Median per kapal (ton)", fmt(X.co2_ton.median())),
            ("Pangsa CO2 di pelabuhan", f"{fmt(X.co2_di_pelabuhan_ton.sum() / total * 100, 2)}%" if total else "-"),
        ]:
            st.metric(label, nilai, width="content")

    g = (X.groupby("jenis_kapal").agg(co2=("co2_ton", "sum"), kapal=("imo_number", "nunique"))
          .sort_values("co2").reset_index())
    g["juta_ton"] = g.co2 / 1e6
    g["pangsa"] = g.co2 / total * 100 if total else 0.0
    g["label"] = [f"{fmt(p, 1)}%" for p in g.pangsa]
    fig = px.bar(g, x="juta_ton", y="jenis_kapal", orientation="h", color_discrete_sequence=[BIRU], text="label",
                 labels={"juta_ton": "CO2 (juta ton)", "jenis_kapal": "", "kapal": "Jumlah kapal", "label": "Pangsa CO2"},
                 title="Emisi dan pangsa CO2 per jenis kapal", hover_data={"kapal": ":,", "juta_ton": ":.2f"}, height=520)
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, max(g.juta_ton.max() * 1.25, 1e-6)])
    a, b = baris()
    a.plotly_chart(tampil(fig), width="stretch")
    urut = g.sort_values("co2", ascending=False)
    atas, banyak = urut.iloc[0], g.loc[g.kapal.idxmax()]
    n_kapal = g.kapal.sum()
    if len(g) == 1:
        insight(b, "Jenis Kapal", ("Terpilih", f"Hanya {atas.jenis_kapal}, {fmt(atas.kapal)} kapal dengan total {fmt(atas.co2)} ton CO2."),
                ("Tipikal", f"Median {fmt(X.co2_ton.median())} ton per kapal, sedangkan rata-ratanya {fmt(X.co2_ton.mean())} ton."))
    else:
        insight(b, "Jenis Kapal",
                ("Terbesar", f"{atas.jenis_kapal} menyumbang {persen(atas.co2, total)} emisi dengan {persen(atas.kapal, n_kapal)} dari jumlah kapal terpilih."),
                ("Jumlah bukan penentu", f"{banyak.jenis_kapal} paling banyak ({fmt(banyak.kapal)} kapal, {persen(banyak.kapal, n_kapal)}), tetapi emisinya {persen(banyak.co2, total)}."
                 if banyak.jenis_kapal != atas.jenis_kapal else ""),
                ("Tiga teratas", f"{', '.join(urut.jenis_kapal.head(3))} bersama-sama mencakup {persen(urut.co2.head(3).sum(), total)} emisi." if len(g) > 3 else ""),
                ("Tipikal", f"Median hanya {fmt(X.co2_ton.median())} ton per kapal, di bawah rata-rata {fmt(X.co2_ton.mean())} ton, karena sebagian kecil kapal beremisi sangat besar."
                 if X.co2_ton.median() < X.co2_ton.mean() else ""))

    a, b = baris()
    k = X.groupby("kelas_emisi").agg(kapal=("imo_number", "nunique"), co2=("co2_ton", "sum")).reindex(KELAS, fill_value=0)
    pk = pd.DataFrame({"Persen jumlah kapal": k.kapal / k.kapal.sum() * 100,
                       "Persen emisi CO2": k.co2 / total * 100 if total else 0.0})
    pk = pk.rename_axis("kelas").reset_index().melt("kelas", var_name="ukuran", value_name="persen")
    pk["label"] = [f"{fmt(p, 1)}%" for p in pk.persen]
    fig = px.bar(pk, x="kelas", y="persen", color="ukuran", barmode="group", text="label",
                 color_discrete_map={"Persen jumlah kapal": ABU, "Persen emisi CO2": BIRU},
                 labels={"kelas": "Kelas emisi", "persen": "Persen", "ukuran": "", "label": "Nilai"},
                 title="Jumlah kapal dan emisi per kelas")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(legend={"orientation": "h", "y": -0.25})
    a.plotly_chart(tampil(fig), width="stretch")
    tinggi, rendah = k.loc["Tinggi"], k.loc["Rendah"]
    insight(b, "Kelas Emisi",
            ("Tinggi", f"{persen(tinggi.kapal, k.kapal.sum())} kapal menyumbang {persen(tinggi.co2, total)} emisi." if tinggi.kapal else "Tidak ada kapal kelas Tinggi."),
            ("Rendah", f"{persen(rendah.kapal, k.kapal.sum())} kapal hanya menyumbang {persen(rendah.co2, total)} emisi."
             if rendah.kapal and total and rendah.kapal / k.kapal.sum() > rendah.co2 / total else ""),
            ("Artinya", "Pengawasan yang difokuskan pada kapal kelas Tinggi menjangkau porsi emisi yang jauh lebih besar daripada porsi jumlah kapalnya."
             if total and tinggi.co2 / total > 2 * tinggi.kapal / k.kapal.sum() else ""),
            ("Batas kelas", "Rendah di bawah 5.000 ton, Sedang 5.000 sampai di bawah 25.000 ton, Tinggi 25.000 ton ke atas."))

    a, b = baris()
    m = pd.crosstab(X.kelompok, X.kelas_emisi).reindex(columns=KELAS, fill_value=0)
    m = m.loc[m.sum(axis=1).sort_values(ascending=False).index]
    fig = px.imshow(m.div(m.sum(axis=1), axis=0) * 100, color_continuous_scale="Blues", zmin=0, zmax=100, aspect="auto",
                    labels={"x": "Kelas emisi", "y": "", "color": "% kapal dalam kelompok"},
                    title="Jumlah kapal per kelompok dan kelas emisi")
    fig.update_traces(text=[[fmt(v) for v in baris] for baris in m.values], texttemplate="%{text}",
                      hovertemplate="%{y}, %{x}<br>%{text} kapal (%{z:.1f}% dari kelompoknya)<extra></extra>")
    fig.update_coloraxes(showscale=False)
    a.plotly_chart(tampil(fig), width="stretch")
    besar = m[m.sum(axis=1) >= 30]
    porsi = besar.div(besar.sum(axis=1), axis=0)
    if porsi.empty:
        insight(b, "Kelompok Kapal", ("Catatan", "Jumlah kapal per kelompok terlalu sedikit (di bawah 30) untuk dibandingkan."))
    else:
        pt, pr = porsi.Tinggi.idxmax(), porsi.Rendah.idxmax()
        insight(b, "Kelompok Kapal",
                ("Porsi kelas Tinggi terbesar", f"{pt}, {fmt(besar.Tinggi[pt])} dari {fmt(besar.loc[pt].sum())} kapal ({fmt(porsi.Tinggi[pt] * 100, 1)}%)." if besar.Tinggi[pt] else "Tidak ada."),
                ("Porsi kelas Rendah terbesar", f"{pr}, {fmt(porsi.Rendah[pr] * 100, 1)}% kapalnya di bawah 5.000 ton." if besar.Rendah[pr] else ""),
                ("Cara baca", "Angka adalah jumlah kapal. Warna lebih gelap berarti porsinya lebih besar di dalam kelompok itu. Kesimpulan hanya memakai kelompok dengan minimal 30 kapal."))

elif halaman == "Konsentrasi":
    a, b = baris()
    t10 = (X.groupby("perusahaan").agg(co2=("co2_ton", "sum"), kapal=("imo_number", "nunique"))
             .sort_values("co2", ascending=False).head(10).reset_index())
    t10["juta_ton"] = t10.co2 / 1e6
    t10["label"] = [f"{fmt(p, 1)}%" for p in (t10.co2 / total * 100 if total else t10.co2)]
    t10["nama"] = [n if len(n) <= 28 else n[:27] + "…" for n in t10.perusahaan]
    fig = px.bar(t10.sort_values("co2"), x="juta_ton", y="nama", orientation="h", color_discrete_sequence=[BIRU], text="label",
                 hover_name="perusahaan", hover_data={"nama": False, "kapal": ":,", "juta_ton": ":.2f"},
                 labels={"juta_ton": "CO2 (juta ton)", "nama": "", "kapal": "Jumlah kapal", "label": "Pangsa CO2"},
                 title="10 perusahaan dengan emisi terbesar")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, max(t10.juta_ton.max() * 1.35, 1e-6)])
    a.plotly_chart(tampil(fig), width="stretch")
    n_pt = X.perusahaan.nunique()
    p1 = t10.iloc[0]
    insight(b, "Perusahaan",
            ("Terbesar", f"{p1.perusahaan} dengan {fmt(p1.kapal)} kapal menyumbang {persen(p1.co2, total)} emisi."),
            ("Sepuluh teratas", f"Mencakup {persen(t10.co2.sum(), total)} emisi, dari {fmt(n_pt)} perusahaan yang terpilih." if n_pt > 10 else ""),
            ("Catatan", "Satu grup usaha bisa muncul dengan beberapa nama perusahaan, sehingga konsentrasi sebenarnya bisa lebih tinggi."))

    a, b = baris()
    a.markdown("**Kapal dengan emisi sangat tinggi (100.000 ton ke atas)**")
    tk = X[X.co2_ton >= 100000][["imo_number", "nama_kapal", "kelompok", "co2_ton"]].sort_values("co2_ton", ascending=False)
    tk = tk.rename(columns={"imo_number": "IMO", "nama_kapal": "Kapal", "kelompok": "Kelompok", "co2_ton": "CO2 (ton)"})
    if tk.empty:
        a.info("Tidak ada kapal 100.000 ton ke atas pada penyaring ini.")
    else:
        a.dataframe(tabel(tk[["Kapal", "CO2 (ton)", "Kelompok", "IMO"]].astype({"IMO": str}), {"CO2 (ton)": 0}),
                    width="stretch", hide_index=True)
        kel = tk.Kelompok.value_counts()
        insight(b, "Kapal Beremisi Sangat Tinggi",
                ("Jumlah", f"{fmt(len(tk))} kapal ({persen(len(tk), len(X), 2)}) menyumbang {persen(tk['CO2 (ton)'].sum(), total)} emisi."),
                ("Tertinggi", f"{tk.Kapal.iloc[0]}, {fmt(tk['CO2 (ton)'].iloc[0])} ton, setara {fmt(tk['CO2 (ton)'].iloc[0] / X.co2_ton.median())} kali kapal median." if X.co2_ton.median() else ""),
                ("Kelompok", "Terdiri dari " + ", ".join(f"{n} {fmt(v)} kapal" for n, v in kel.items()) + "."))
    s = X.co2_ton.sort_values(ascending=False).reset_index(drop=True)
    kum = pd.DataFrame({"persen_kapal": (s.index + 1) / len(s) * 100, "persen_emisi": s.cumsum() / s.sum() * 100})
    fig = px.line(kum.iloc[::max(1, len(kum) // 400)], x="persen_kapal", y="persen_emisi",
                  labels={"persen_kapal": "Persen kapal (urut dari emisi terbesar)", "persen_emisi": "Persen emisi kumulatif"},
                  title="Kurva konsentrasi emisi")
    fig.update_traces(line_color=ORANYE)
    a, b = baris()
    a.plotly_chart(tampil(fig), width="stretch")
    n1, n10 = max(1, int(len(s) * .01)), max(1, int(len(s) * .1))
    if total:
        n50 = int((s.cumsum() < total / 2).sum()) + 1
        insight(b, "Konsentrasi",
                ("Separuh emisi", f"Berasal dari {fmt(n50)} kapal, atau {persen(n50, len(s))} dari {fmt(len(s))} kapal."),
                ("Kapal teratas", f"1% kapal teratas menyumbang {persen(s.head(n1).sum(), total)} emisi, dan 10% teratas {persen(s.head(n10).sum(), total)}." if len(s) >= 100 else ""),
                ("Cara baca", "Semakin cepat kurva naik di sisi kiri, semakin terpusat emisinya pada sedikit kapal."))

elif halaman == "Efisiensi dan benchmark":
    pilih = st.selectbox("Bandingkan standar efisiensi untuk", [SEMUA_JENIS] + sorted(X.jenis_kapal.unique()))
    E = X if pilih == SEMUA_JENIS else X[X.jenis_kapal == pilih]
    e = E.groupby("efisiensi", as_index=False).agg(kapal=("imo_number", "nunique"), rata=("co2_ton", "mean"))
    e["label"] = [f"{fmt(r)}<br>({fmt(n)} kapal)" for r, n in zip(e.rata, e.kapal)]
    fig = px.bar(e, x="efisiensi", y="rata", color_discrete_sequence=[BIRU], text="label",
                 labels={"rata": "Rata-rata CO2 per kapal (ton)", "efisiensi": "Standar efisiensi", "kapal": "Jumlah kapal", "label": "Nilai"},
                 hover_data={"kapal": ":,", "rata": ":,.0f", "label": False}, title="CO2 rata-rata menurut standar efisiensi")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[0, max(e.rata.max() * 1.2, 1)])
    a, b = baris()
    a.plotly_chart(tampil(fig), width="stretch")
    cukup = e[(e.kapal >= 10) & (e.efisiensi != "Tidak berlaku")].sort_values("rata", ascending=False)
    if len(cukup) >= 2 and cukup.rata.iloc[-1] > 0:
        t, w = cukup.iloc[0], cukup.iloc[-1]
        temuan = (f"{t.efisiensi} tertinggi ({fmt(t.rata)} ton per kapal), {fmt(t.rata / w.rata, 2)} kali {w.efisiensi} ({fmt(w.rata)} ton). Kelompok Tidak berlaku tidak ikut dibandingkan.")
    else:
        temuan = "Kapal per standar terlalu sedikit (di bawah 10) untuk dibandingkan."
    insight(b, "Standar Efisiensi", (pilih, temuan),
            ("Hati-hati", "Angka gabungan bercampur dengan perbedaan jenis kapal. Pilih satu jenis kapal di atas agar perbandingannya lebih setara."
             if pilih == SEMUA_JENIS else "Ukuran dan jarak tempuh kapal belum diperhitungkan, jadi ini bukan bukti bahwa satu standar lebih boros."))

    ok = X[(X.co2_ton > 0) & X.co2_per_jam_laut.notna()]
    h = ok.groupby("jenis_kapal", as_index=False)[["co2_ton", "jam_di_laut"]].sum()
    h["ton_per_jam"] = h.co2_ton / h.jam_di_laut
    h = h.sort_values("ton_per_jam")
    fig = px.bar(h, x="ton_per_jam", y="jenis_kapal", orientation="h", color_discrete_sequence=[ORANYE],
                 labels={"ton_per_jam": "Ton CO2 per jam", "jenis_kapal": ""}, title="Intensitas per jenis kapal", height=520)
    a, b = baris()
    a.plotly_chart(tampil(fig), width="stretch")
    jml = ok.jenis_kapal.value_counts()
    hh = h[h.jenis_kapal.map(jml) >= 30]
    if len(hh) >= 2:
        t, w = hh.iloc[-1], hh.iloc[0]
        insight(b, "Intensitas",
                ("Tertinggi", f"{t.jenis_kapal}, {fmt(t.ton_per_jam, 1)} ton CO2 per jam di laut."),
                ("Terendah", f"{w.jenis_kapal}, {fmt(w.ton_per_jam, 1)} ton per jam. Selisihnya {fmt(t.ton_per_jam / w.ton_per_jam, 1)} kali."),
                ("Cakupan", "Dihitung dari kapal dengan CO2 dan jam di laut lebih dari nol. Kesimpulan hanya memakai jenis dengan minimal 30 kapal."))
    elif len(h):
        insight(b, "Intensitas", ("Terpilih", "; ".join(f"{x.jenis_kapal} {fmt(x.ton_per_jam, 1)} ton per jam" for x in h.itertuples()) + "."),
                ("Catatan", "Belum ada dua jenis kapal dengan minimal 30 kapal untuk dibandingkan."))
    sm = ok.sample(min(3000, len(ok)), random_state=1)
    fig = px.scatter(sm, x="jam_di_laut", y="co2_ton", color="kelompok", opacity=.6, hover_name="nama_kapal",
                     labels={"jam_di_laut": "Jam di laut", "co2_ton": "CO2 (ton)", "kelompok": "Kelompok"}, title=f"Jam di laut lawan CO2 ({fmt(len(sm))} dari {fmt(len(ok))} kapal)")
    fig.update_yaxes(tickformat=",.0f")
    a, b = baris()
    a.plotly_chart(tampil(fig), width="stretch")
    if len(ok) >= 30:
        rho = ok.jam_di_laut.rank().corr(ok.co2_ton.rank())
        kuat = "kuat" if rho >= .7 else "sedang" if rho >= .4 else "lemah"
        med = ok.groupby("kelompok").co2_per_jam_laut.agg(["median", "size"]).query("size >= 30")["median"].sort_values()
        insight(b, "Jam di Laut",
                ("Hubungan", f"Korelasi peringkat jam di laut dengan CO2 {fmt(rho, 2)} ({kuat})."),
                ("Pembeda", f"Median emisi per jam berlayar kelompok {med.index[-1]} adalah {fmt(med.iloc[-1], 1)} ton, sedangkan {med.index[0]} {fmt(med.iloc[0], 1)} ton. "
                            "Jadi lama berlayar bukan satu-satunya penentu emisi." if len(med) >= 2 else ""))
    else:
        insight(b, "Jam di Laut", ("Catatan", "Kapal terpilih kurang dari 30, terlalu sedikit untuk menyimpulkan hubungan."))

    jg = X[X.intensitas_janggal].copy()
    st.subheader(f"Kapal dengan intensitas tidak wajar ({fmt(len(jg))} kapal)")
    if jg.empty:
        st.info("Tidak ada kapal dengan intensitas tidak wajar pada penyaring ini.")
    else:
        lebih = int((jg.co2_per_jam_laut > jg.median_jenis).sum())
        jg["kali"] = jg.co2_per_jam_laut / jg.median_jenis
        jg = jg.sort_values("kali", ascending=False)[["nama_kapal", "jenis_kapal", "co2_per_jam_laut", "median_jenis", "kali", "co2_ton", "jam_di_laut"]]
        jg.columns = ["Kapal", "Jenis kapal", "Ton per jam", "Median jenisnya", "Kali median", "CO2 (ton)", "Jam di laut"]
        p = jg.iloc[0]
        a, b = baris()
        a.dataframe(tabel(jg, {"Ton per jam": 2, "Median jenisnya": 2, "Kali median": 2, "CO2 (ton)": 0, "Jam di laut": 2}),
                    width="stretch", hide_index=True)
        insight(b, "Kapal Tidak Wajar",
                ("Sebaran", f"{fmt(lebih)} kapal jauh di atas dan {fmt(len(jg) - lebih)} kapal jauh di bawah kapal sejenisnya."),
                ("Paling ekstrem", f"{p.Kapal}, {fmt(p['Ton per jam'])} ton per jam ({fmt(p['Kali median'])} kali median jenisnya) karena jam di lautnya hanya {fmt(p['Jam di laut'], 2)} jam."
                 if p["Jam di laut"] < 100 and p["Kali median"] > 1 else ""),
                ("Tindak lanjut", "Periksa ulang jam di laut dan CO2 yang dilaporkan. Kapal ini hanya ditandai dan tetap ikut dihitung."),
                ("Aturan", "Selisih lebih dari 3 simpangan baku (skala log) dari kapal sejenis di seluruh data."))

elif halaman == "Kualitas data":
    st.subheader(f"Hasil pengecekan data ({fmt(len(F))} kapal)")
    st.caption("Halaman ini selalu memeriksa seluruh data, sehingga penyaring di samping tidak berpengaruh.")
    q = pd.DataFrame([
        ["CO2 bernilai nol", int((F.co2_ton == 0).sum()), "Dipertahankan; dikecualikan dari ukuran intensitas"],
        ["Jam di laut nol", int((F.jam_di_laut == 0).sum()), "CO2 per jam laut dikosongkan"],
        ["Intensitas tidak wajar", int(F.intensitas_janggal.sum()), "Ditandai di halaman Efisiensi dan benchmark"],
        ["CO2 per jarak kosong", int(F.co2_per_jarak_kg_nm.isna().sum()), "Dari teks 'Division by zero!' di sumber, diubah menjadi kosong"],
        ["CO2 per kerja massa kosong", int(F.co2_per_kerja_massa.isna().sum()), "Dibiarkan kosong"],
        ["Pelabuhan registrasi kosong", int(F.pelabuhan_registrasi.isna().sum()), "Dibiarkan kosong"],
        ["Nomor IMO kapal tidak unik", int(F.imo_number.duplicated().sum()), "Tidak ada pelanggaran"],
        ["CO2 negatif", int((F.co2_ton < 0).sum()), "Tidak ada pelanggaran"],
    ], columns=["Pengecekan", "Jumlah kapal", "Penanganan"])
    a, b = baris()
    a.dataframe(tabel(q, {"Jumlah kapal": 0}), width="stretch", hide_index=True)
    nol, tanpa_massa = int((F.co2_ton == 0).sum()), int(F.co2_per_kerja_massa.isna().sum())
    insight(b, "Kualitas Data",
            ("Bisa dipakai", "Nomor IMO unik dan tidak ada CO2 negatif, jadi total emisi tidak terhitung ganda."
             if not F.imo_number.duplicated().any() and not (F.co2_ton < 0).any() else ""),
            ("CO2 nol", f"{fmt(nol)} kapal ({persen(nol, len(F))}) melaporkan nol. Kapal ini menurunkan rata-rata dan median, tetapi tidak mengubah total."),
            ("Paling tidak lengkap", f"CO2 per kerja massa kosong pada {fmt(tanpa_massa)} kapal ({persen(tanpa_massa, len(F))}), sehingga belum layak menjadi ukuran utama."))
    st.caption("Catatan lain: nama perusahaan tidak seragam sehingga peringkat perusahaan bisa terpecah; sheet Partial (1.027 kapal) tidak dianalisis.")

else:
    META = os.path.join(D, "Metadata_Repository_EU_MRV.xlsx")
    t1, t2, t3, t4, t5, t6 = st.tabs(["Elemen model", "Indikator DAX", "Aturan kualitas", "Peta pertanyaan", "Peta BI Roadmap", "Kolom sumber"])
    if os.path.exists(META):
        with t1:
            st.dataframe(pd.read_excel(META, sheet_name="Metadata_Elemen").fillna(""), width="stretch", hide_index=True)
        with t2:
            st.dataframe(pd.read_excel(META, sheet_name="Indikator_DAX").fillna(""), width="stretch", hide_index=True)
        with t3:
            st.dataframe(pd.read_excel(META, sheet_name="Aturan_Kualitas").fillna(""), width="stretch", hide_index=True)
        with t4:
            st.dataframe(pd.read_excel(META, sheet_name="Peta_Pertanyaan").fillna(""), width="stretch", hide_index=True)
        with t5:
            st.dataframe(pd.read_excel(META, sheet_name="Roadmap_16_Langkah").fillna(""), width="stretch", hide_index=True)
    else:
        st.info("Berkas Metadata_Repository_EU_MRV.xlsx belum ada di folder data.")
    with t6:
        cari = st.text_input("Cari kolom")
        kd = KAMUS if not cari else KAMUS[KAMUS.apply(lambda r: cari.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
        st.dataframe(kd, width="stretch", hide_index=True)
