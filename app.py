"""Dashboard BI Emisi Kapal EU MRV 2024 (Kelompok 11). Jalankan: streamlit run app.py"""
import html
import os
from contextlib import contextmanager

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Emisi Kapal EU MRV 2024", page_icon="🚢", layout="wide")
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REDUP, TEGAS, ORANYE = "#b7c6d6", "#1757ac", "#f47230"   # latar, sorotan utama, pembanding
KELAS = ["Rendah", "Sedang", "Tinggi"]
SEMUA = "Semua jenis kapal"
HALAMAN = {
    "Ikhtisar": "Dari mana emisi CO2 kapal berasal?",
    "Konsentrasi": "Seberapa terpusat emisi pada sedikit kapal?",
    "Perusahaan": "Bagaimana posisi satu perusahaan?",
    "Efisiensi": "Kapal mana yang boros untuk jenisnya?",
    "Data dan istilah": "Seberapa andal datanya, dan apa arti istilahnya?",
}
JENIS = {   # nama pada data EU MRV -> nama pada dashboard
    "Bulk carrier": "Kargo curah", "Chemical tanker": "Tanker kimia", "Combination carrier": "Kargo kombinasi",
    "Container ship": "Kontainer", "Container/ro-ro cargo ship": "Kontainer/ro-ro", "Gas carrier": "Tanker gas",
    "General cargo ship": "Kargo umum", "LNG carrier": "Tanker LNG", "Oil tanker": "Tanker minyak",
    "Other ship types": "Jenis lain", "Other ship types (Offshore)": "Jenis lain (lepas pantai)",
    "Passenger ship": "Penumpang", "Passenger ship (Cruise Passenger ship)": "Penumpang (kategori pesiar)",
    "Refrigerated cargo carrier": "Kargo berpendingin", "Ro-pax ship": "Ro-pax", "Ro-ro ship": "Ro-ro",
    "Vehicle carrier": "Pengangkut kendaraan",
}
ISTILAH = [
    ("EU MRV", "Aturan Uni Eropa yang mewajibkan kapal di atas 5.000 GT memantau, melaporkan, dan memverifikasi emisinya."),
    ("EU ETS", "Sistem perdagangan emisi Uni Eropa. Sejak 2024 perusahaan pelayaran harus menyerahkan izin emisi untuk sebagian emisinya."),
    ("Emisi wajib lapor ETS", "Bagian emisi yang masuk EU ETS: 100% untuk pelayaran antarpelabuhan UE dan saat di pelabuhan UE, 50% untuk pelayaran dari atau ke luar UE."),
    ("Kelas emisi", "Rendah di bawah 5.000 ton CO2 setahun, Sedang 5.000 sampai di bawah 25.000 ton, Tinggi 25.000 ton ke atas."),
    ("Median", "Nilai tengah. Separuh kapal berada di bawahnya. Lebih mewakili kapal pada umumnya karena rata-rata tertarik oleh kapal beremisi sangat besar."),
    ("Intensitas", "Ton CO2 dibagi jam berlayar di laut."),
    ("EEDI", "Energy Efficiency Design Index: indeks efisiensi rancangan untuk kapal baru."),
    ("EEXI", "Energy Efficiency Existing Ship Index: indeks efisiensi untuk kapal yang sudah beroperasi."),
    ("EIV", "Estimated Index Value: perkiraan indeks untuk kapal yang tidak punya nilai EEDI."),
    ("Verifier", "Lembaga terakreditasi yang memeriksa laporan emisi kapal."),
    ("Kelas es", "Kapal yang dirancang untuk berlayar di perairan ber-es."),
    ("Ro-ro dan ro-pax", "Ro-ro mengangkut kendaraan yang masuk dengan dikemudikan. Ro-pax mengangkut kendaraan sekaligus penumpang."),
    ("Nomor IMO", "Nomor identitas kapal yang tetap walaupun nama atau pemiliknya berganti."),
]

st.markdown("""<style>
.block-container{padding-top:3.4rem;padding-bottom:3rem;max-width:1500px}
[data-testid="stSidebar"]{border-right:1px solid #dde3e9}
.judul{font-size:1.85rem;font-weight:700;line-height:1.2;margin:.2rem 0 .1rem;color:#16242f}
.sub{color:#5a6b7a;font-size:.92rem;margin:0 0 .5rem}
[class*="st-key-kartu"]{background:#fff;border-radius:10px}
.kpi{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.9rem;margin:.1rem 0 1rem}
.kpi>div{background:#fff;border:1px solid #dde3e9;border-radius:10px;padding:.85rem 1rem}
.kpi>div.utama{background:#12395f;border-color:#12395f}
.kpi .l{font-size:.85rem;color:#5a6b7a;line-height:1.3}
.kpi .n{font-size:1.75rem;font-weight:700;line-height:1.25;color:#16242f}
.kpi .n span{white-space:nowrap}
.kpi .n small{font-size:.9rem;font-weight:500;white-space:nowrap}
.kpi .k{font-size:.85rem;color:#5a6b7a;line-height:1.35}
.kpi .utama .l,.kpi .utama .k{color:#cfdded}.kpi .utama .n{color:#fff}
@media(max-width:1300px){.kpi .n{font-size:1.35rem}.kpi>div{padding:.75rem .85rem}}
@media(max-width:1000px){.kpi{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:480px){.kpi .n{font-size:1.35rem}}
.kt{font-size:.88rem;color:#5a6b7a;margin:0}
.kv{font-size:1.06rem;font-weight:600;line-height:1.35;margin:.1rem 0 .2rem;color:#16242f}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data
def muat():
    f = pd.read_csv(os.path.join(D, "fact_kapal.csv"))
    n = len(f)
    j = pd.read_csv(os.path.join(D, "dim_jenis_kapal.csv"))
    j["jenis"] = j.jenis_kapal.map(JENIS).fillna(j.jenis_kapal)
    p = pd.read_csv(os.path.join(D, "dim_perusahaan.csv"))
    v = pd.read_csv(os.path.join(D, "dim_verifier.csv"))
    e = pd.read_csv(os.path.join(D, "dim_efisiensi.csv"))
    ets = pd.read_csv(os.path.join(D, "ets_kapal.csv"))
    f = (f.merge(j, on="jenis_key").merge(p[["perusahaan_key", "perusahaan"]], on="perusahaan_key")
          .merge(v[["verifier_key", "negara_verifier"]], on="verifier_key").merge(e, on="efisiensi_key")
          .merge(ets, on="imo_number", validate="1:1"))
    assert len(f) == n, "Jumlah kapal berubah setelah penggabungan tabel"
    f["intensitas"] = f.co2_ton / f.jam_di_laut.where((f.jam_di_laut > 0) & (f.co2_ton > 0))
    f["kelas"] = np.select([f.co2_ton < 5000, f.co2_ton < 25000], ["Rendah", "Sedang"], "Tinggi")
    # Penanda intensitas tidak wajar (Langkah 13): selisih lebih dari 3 simpangan baku
    # pada skala log, dibandingkan dengan kapal sejenis di seluruh data.
    log_i = np.log(f.intensitas)
    per_jenis = log_i.groupby(f.jenis)
    f["median_jenis"] = f.intensitas.groupby(f.jenis).transform("median")
    f["kali_median"] = f.intensitas / f.median_jenis
    f["janggal"] = (log_i - per_jenis.transform("mean")).abs() > 3 * per_jenis.transform("std")
    kamus = pd.read_csv(os.path.join(D, "mrv_kamus_kolom.csv"), encoding="utf-8-sig")
    return f, kamus


F, KAMUS = muat()


# ------------------------------------------------------------------ alat bantu
def fmt(x, d=0):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def singkat(x):
    return f"{fmt(x / 1e6, 1)} juta" if x >= 1e6 else f"{fmt(x / 1e3, 1)} ribu" if x >= 1e5 else fmt(x)


def persen(bagian, seluruh, d=1):
    return f"{fmt(bagian / seluruh * 100, d)}%" if seluruh else "0%"


def aman(teks):
    return html.escape(str(teks))


def kpi(*kartu_kpi):
    """Baris kartu angka: (label, angka, satuan, keterangan, utama)."""
    isi = "".join(
        f"<div class='{'utama' if utama else ''}'><div class='l'>{aman(l)}</div><div class='n'><span>{aman(n)}</span> <small>{aman(s)}</small></div>"
        f"<div class='k'>{aman(k)}</div></div>" for l, n, s, k, utama in kartu_kpi)
    st.markdown(f"<div class='kpi'>{isi}</div>", unsafe_allow_html=True)


@contextmanager
def kartu(kolom, judul, temuan, *rincian):
    """Satu visual: judul kecil, satu kesimpulan, isi, lalu rincian yang bisa dibuka."""
    kunci = "kartu_" + "".join(c if c.isalnum() else "_" for c in judul.lower())
    with kolom.container(border=True, key=kunci):
        st.markdown(f"<div class='kt'>{aman(judul)}</div><div class='kv'>{aman(temuan)}</div>", unsafe_allow_html=True)
        yield
        rincian = [r for r in rincian if r]
        if rincian:
            with st.expander("Penjelasan"):
                st.markdown("".join(f"<p style='margin:0 0 .5rem'>{aman(r)}</p>" for r in rincian), unsafe_allow_html=True)


def tampil(fig, tinggi=330, **atur):
    fig.update_layout(separators=",.", height=tinggi, margin={"l": 8, "r": 8, "t": 10, "b": 8}, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", **atur)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def batang(df, x, y, label, sorot, judul_x, info, tinggi=330, ruang=1.3):
    """Batang mendatar; hanya kategori pada `sorot` yang diberi warna tegas."""
    d = df.assign(_w=[TEGAS if s in sorot else REDUP for s in df[y]])
    fig = px.bar(d, x=x, y=y, orientation="h", text=label, custom_data=[info])
    fig.update_traces(marker_color=d._w, textposition="outside", cliponaxis=False, hovertemplate="%{y}<br>%{customdata[0]}<extra></extra>")
    fig.update_xaxes(title=judul_x, range=[0, max(d[x].max() * ruang, 1e-9)], tickformat=",.0f" if d[x].max() >= 10 else None, nticks=5)
    fig.update_yaxes(title="", ticklabelstandoff=6)
    tampil(fig, tinggi)


def tabel(df, desimal, tinggi=None):
    """Tabel berformat angka Indonesia; pengurutan kolom tetap numerik."""
    gaya = df.style.format({k: (lambda x, d=d: fmt(x, d)) for k, d in desimal.items()}, na_rep="-")
    st.dataframe(gaya, width="stretch", hide_index=True, **({"height": tinggi} if tinggi else {}))


def unduh(df, nama, label, kunci):
    st.download_button(label, df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), nama, "text/csv", key=kunci,
                       icon=":material/download:", help="Berkas CSV yang bisa langsung dibuka di Excel")


def daftar_kapal(d):
    d = d.sort_values("co2_ton", ascending=False)
    t = d[["nama_kapal", "jenis", "perusahaan", "co2_ton", "kali_median", "co2_ets_ton", "jam_di_laut", "intensitas"]].copy()
    t.insert(8, "imo", d.imo_number.astype(str))
    t.columns = ["Kapal", "Jenis", "Perusahaan", "CO2 (ton)", "Kali median sejenis", "Wajib lapor ETS (ton)", "Jam di laut", "Ton per jam", "IMO"]
    return t


ANGKA_KAPAL = {"CO2 (ton)": 0, "Wajib lapor ETS (ton)": 0, "Jam di laut": 0, "Ton per jam": 1, "Kali median sejenis": 1}


# ------------------------------------------------------------------ penyaring (F8)
SARING = {
    "jenis": ("Jenis kapal", sorted(F.jenis.unique()), None),
    "efisiensi": ("Standar efisiensi", sorted(F.efisiensi.unique()),
                  "EEDI: indeks rancangan kapal baru. EEXI: indeks kapal yang sudah beroperasi. EIV: nilai perkiraan bila EEDI tidak ada."),
    "kelas_es": ("Kelas es", ["Ya", "Tidak"], "Kapal yang dirancang untuk perairan ber-es."),
    "negara_verifier": ("Negara verifier", sorted(F.negara_verifier.dropna().unique()), "Negara lembaga yang memeriksa laporan emisi kapal."),
}


def hapus_penyaring():
    for k in SARING:
        st.session_state[f"s_{k}"] = []


st.sidebar.markdown("### Penyaring")
X = F
for kol, (label, pilihan, bantuan) in SARING.items():
    dipilih = st.sidebar.multiselect(label, pilihan, key=f"s_{kol}", placeholder="Semua", help=bantuan)
    if dipilih:
        X = X[X[kol].isin(dipilih)]
aktif = len(X) < len(F) or any(st.session_state[f"s_{k}"] for k in SARING)
st.sidebar.markdown(f"**{fmt(len(X))}** dari {fmt(len(F))} kapal ditampilkan")
st.sidebar.button("Hapus semua penyaring", on_click=hapus_penyaring, disabled=not aktif, width="stretch")

# ------------------------------------------------------------------ navigasi dan judul
def jaga_halaman():
    """Mengklik tab yang sedang aktif tidak boleh mengosongkan pilihan."""
    if not st.session_state["halaman"]:
        st.session_state["halaman"] = st.session_state.get("halaman_terakhir", "Ikhtisar")


st.session_state.setdefault("halaman", "Ikhtisar")
halaman = st.segmented_control("Halaman", list(HALAMAN), key="halaman", label_visibility="collapsed", on_change=jaga_halaman) or "Ikhtisar"
st.session_state["halaman_terakhir"] = halaman
st.markdown(f"<div class='judul'>{HALAMAN[halaman]}</div><div class='sub'>Emisi kapal di atas 5.000 GT dalam pelaporan EU MRV 2024"
            f"{' · penyaring aktif' if aktif else ''}</div>", unsafe_allow_html=True)

if X.empty and halaman != "Data dan istilah":
    st.warning("Tidak ada kapal yang cocok dengan penyaring. Kurangi atau hapus penyaring di sebelah kiri.")
    st.stop()

total, N = X.co2_ton.sum(), len(X)

# ================================================================== IKHTISAR
if halaman == "Ikhtisar":
    k = X.groupby("kelas").agg(kapal=("imo_number", "size"), co2=("co2_ton", "sum")).reindex(KELAS, fill_value=0)
    t = k.loc["Tinggi"]
    kpi(("Kapal beremisi tinggi menyumbang", persen(t.co2, total), "dari emisi", f"padahal hanya {persen(t.kapal, N)} dari jumlah kapal"
         if total and t.kapal and t.co2 / total > t.kapal / N else f"{persen(t.kapal, N)} dari jumlah kapal", True),
        ("Total emisi", singkat(total), "ton CO2", f"dari {fmt(N)} kapal", False),
        ("Emisi kapal pada umumnya", fmt(X.co2_ton.median()), "ton CO2", f"median setahun; rata-ratanya {fmt(X.co2_ton.mean())} ton", False),
        ("Wajib lapor EU ETS", singkat(X.co2_ets_ton.sum()), "ton CO2", f"{persen(X.co2_ets_ton.sum(), total)} dari total emisi", False))

    a, b = st.columns([3, 2], gap="small")
    g = X.groupby("jenis").agg(co2=("co2_ton", "sum"), kapal=("imo_number", "size")).sort_values("co2", ascending=False).reset_index()
    atas, banyak = g.iloc[0], g.loc[g.kapal.idxmax()]
    lebih = g.iloc[8:] if len(g) > 9 else g.iloc[:0]
    gg = pd.concat([g.iloc[:8], pd.DataFrame([{"jenis": f"{len(lebih)} jenis lainnya", "co2": lebih.co2.sum(), "kapal": lebih.kapal.sum()}])]) if len(lebih) else g
    gg = gg.assign(juta=gg.co2 / 1e6, label=[persen(c, total) for c in gg.co2],
                   info=[f"{fmt(c)} ton CO2<br>{persen(c, total)} emisi, {persen(n, N)} jumlah kapal ({fmt(n)})" for c, n in zip(gg.co2, gg.kapal)])[::-1]
    temuan = (f"{atas.jenis} menyumbang {persen(atas.co2, total)} emisi dengan {persen(atas.kapal, N)} dari jumlah kapal"
              if len(g) > 1 else f"Hanya {atas.jenis} yang ditampilkan")
    with kartu(a, "Emisi menurut jenis kapal", temuan,
               f"{banyak.jenis} paling banyak jumlahnya ({fmt(banyak.kapal)} kapal, {persen(banyak.kapal, N)}), tetapi emisinya {persen(banyak.co2, total)}."
               if banyak.jenis != atas.jenis else "",
               f"Tiga jenis teratas, yaitu {', '.join(g.jenis.head(3))}, mencakup {persen(g.co2.head(3).sum(), total)} emisi." if len(g) > 3 else "",
               "Persentase di ujung batang adalah pangsa terhadap total emisi yang sedang ditampilkan."):
        batang(gg, "juta", "jenis", "label", [atas.jenis], "CO2 (juta ton)", "info")

    pk = pd.DataFrame({"kelas": KELAS * 2, "ukuran": ["Jumlah kapal"] * 3 + ["Emisi CO2"] * 3,
                       "persen": [*(k.kapal / N * 100), *(k.co2 / total * 100 if total else k.co2 * 0)]})
    pk["label"] = [f"{fmt(p, 1)}%" for p in pk.persen]
    with kartu(b, "Jumlah kapal dibanding emisinya",
               f"{persen(t.kapal, N)} kapal menghasilkan {persen(t.co2, total)} emisi" if t.kapal else "Tidak ada kapal kelas Tinggi pada pilihan ini",
               "Kelas Rendah di bawah 5.000 ton setahun, Sedang 5.000 sampai di bawah 25.000 ton, Tinggi 25.000 ton ke atas.",
               "Pengawasan pada kapal kelas Tinggi menjangkau porsi emisi yang jauh lebih besar daripada porsi jumlah kapalnya."
               if total and t.co2 / total > 2 * t.kapal / N else ""):
        fig = px.bar(pk, x="kelas", y="persen", color="ukuran", barmode="group", text="label",
                     color_discrete_map={"Jumlah kapal": REDUP, "Emisi CO2": TEGAS})
        fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{x}<br>%{text}<extra>%{fullData.name}</extra>")
        fig.update_yaxes(visible=False, range=[0, max(pk.persen.max() * 1.18, 1)])
        fig.update_xaxes(title="")
        tampil(fig, legend={"orientation": "h", "y": 1.12, "x": 0, "title": ""})

    a, b = st.columns([3, 2], gap="small")
    m = pd.crosstab(X.kelompok, X.kelas).reindex(columns=KELAS, fill_value=0)
    m = m.loc[m.sum(axis=1).sort_values(ascending=False).index]
    besar = m[m.sum(axis=1) >= 30]
    if len(besar):
        porsi = besar.Tinggi / besar.sum(axis=1)
        pt = porsi.idxmax()
        temuan = f"{pt}: {fmt(porsi[pt] * 100, 1)}% kapalnya beremisi tinggi" if porsi[pt] else "Tidak ada kelompok dengan kapal kelas Tinggi"
    else:
        temuan = "Jumlah kapal terlalu sedikit untuk dibandingkan"
    with kartu(a, "Kelompok kapal menurut kelas emisi", temuan, "Angka menunjukkan jumlah kapal. Warna lebih gelap berarti porsinya lebih besar di dalam kelompok itu.",
               "Kesimpulan hanya memakai kelompok dengan minimal 30 kapal."):
        fig = px.imshow(m.div(m.sum(axis=1), axis=0) * 100, color_continuous_scale=["#f3f7fb", "#9dc3ea", "#1757ac"], zmin=0, zmax=100, aspect="auto")
        fig.update_traces(text=[[fmt(v) for v in r] for r in m.values], texttemplate="%{text}", xgap=3, ygap=3,
                          hovertemplate="%{y}, kelas %{x}<br>%{text} kapal (%{z:.1f}% dari kelompoknya)<extra></extra>")
        fig.update_xaxes(title="", side="top")
        fig.update_yaxes(title="")
        fig.update_coloraxes(showscale=False)
        tampil(fig)

    q = X.groupby("kelompok").agg(co2=("co2_ton", "sum"), pel=("co2_di_pelabuhan_ton", "sum"), kapal=("imo_number", "size"))
    q = q[(q.kapal >= 30) & (q.co2 > 0)] if (q.kapal >= 30).any() else q[q.co2 > 0]
    q = q.assign(p=q.pel / q.co2 * 100).sort_values("p").reset_index()
    q["label"] = [f"{fmt(p, 1)}%" for p in q.p]
    q["info"] = [f"{fmt(p)} dari {fmt(c)} ton CO2" for p, c in zip(q.pel, q.co2)]
    seluruh = persen(X.co2_di_pelabuhan_ton.sum(), total, 2)
    with kartu(b, "Porsi emisi saat kapal di pelabuhan", f"Hanya {seluruh} emisi terjadi di pelabuhan" + (f", tertinggi pada {q.kelompok.iloc[-1]}" if len(q) > 1 else ""),
               "Sisanya terjadi saat berlayar.", "Hanya kelompok dengan minimal 30 kapal yang ditampilkan bila tersedia."):
        if len(q):
            batang(q, "p", "kelompok", "label", [q.kelompok.iloc[-1]], "% dari emisi kelompok", "info")
        else:
            st.info("Tidak ada emisi tercatat pada pilihan ini.")

# ================================================================== KONSENTRASI
elif halaman == "Konsentrasi":
    s = X.co2_ton.sort_values(ascending=False).reset_index(drop=True)
    n50 = int((s.cumsum() < total / 2).sum()) + 1 if total else 0
    n10 = max(1, int(N * .1))
    p = X.groupby("perusahaan").agg(co2=("co2_ton", "sum"), kapal=("imo_number", "size")).sort_values("co2", ascending=False).reset_index()
    a, b = st.columns(2, gap="small")
    with kartu(a, "Kurva konsentrasi emisi", f"Separuh emisi berasal dari {fmt(n50)} kapal, atau {persen(n50, N)} kapal terpilih" if total else "Tidak ada emisi tercatat",
               f"10% kapal teratas menyumbang {persen(s.head(n10).sum(), total)} emisi." if N >= 100 else "",
               "Semakin cepat kurva naik di sisi kiri, semakin terpusat emisinya pada sedikit kapal."):
        if total:
            kum = pd.DataFrame({"x": (s.index + 1) / N * 100, "y": s.cumsum() / total * 100})
            kum = kum.iloc[np.unique(np.linspace(0, N - 1, min(N, 400)).astype(int))]
            fig = px.area(kum, x="x", y="y")
            fig.update_traces(line_color=TEGAS, fillcolor="rgba(23,87,172,.10)", hovertemplate="%{x:.1f}% kapal teratas<br>%{y:.1f}% emisi<extra></extra>")
            fig.add_scatter(x=[n50 / N * 100], y=[50], mode="markers+text", marker={"color": ORANYE, "size": 11}, text=["  separuh emisi"],
                            textposition="middle right", showlegend=False, hoverinfo="skip")
            fig.update_xaxes(title="Persen kapal, urut dari emisi terbesar", range=[0, 100])
            fig.update_yaxes(title="Persen emisi", range=[0, 102])
            tampil(fig, 360)
    t10 = p.head(10).copy()
    t10["nama"] = [f"{n[:25]}…" if len(n) > 26 else n for n in t10.perusahaan]
    t10["nama"] = [n if (t10.nama == n).sum() == 1 else f"{n} ({i + 1})" for i, n in enumerate(t10.nama)]
    t10["juta"], t10["label"] = t10.co2 / 1e6, [persen(c, total) for c in t10.co2]
    t10["info"] = [f"{aman(n)}<br>{fmt(c)} ton CO2, {fmt(k)} kapal" for n, c, k in zip(t10.perusahaan, t10.co2, t10.kapal)]
    with kartu(b, "10 perusahaan dengan emisi terbesar", f"Sepuluh perusahaan teratas menyumbang {persen(t10.co2.sum(), total)} emisi" if len(p) > 10 else f"{fmt(len(p))} perusahaan ditampilkan",
               f"Terdapat {fmt(len(p))} perusahaan pada pilihan ini. Yang terbesar adalah {p.perusahaan[0]} dengan {fmt(p.kapal[0])} kapal.",
               "Satu grup usaha bisa muncul dengan beberapa nama, sehingga konsentrasi sebenarnya bisa lebih tinggi.",
               "Untuk mencari perusahaan lain, buka halaman Perusahaan."):
        batang(t10[::-1], "juta", "nama", "label", [t10.nama.iloc[0]], "CO2 (juta ton)", "info", 360)

    batas = {"Sangat tinggi (100.000 ton ke atas)": 100000, "Seluruh kelas Tinggi (25.000 ton ke atas)": 25000}
    pilih = st.session_state.get("batas_prioritas") or list(batas)[0]
    d = X[X.co2_ton >= batas[pilih]]
    with kartu(st, "Daftar kapal prioritas", f"{fmt(len(d))} kapal ({persen(len(d), N, 2)}) menyumbang {persen(d.co2_ton.sum(), total)} emisi",
               "Kali median sejenis membandingkan CO2 per jam kapal itu dengan median kapal sejenis. Nilai 2 berarti dua kali lipat.",
               "Nilai yang sangat besar bisa berasal dari salah lapor. Periksa halaman Efisiensi."):
        a, b = st.columns([4, 1], vertical_alignment="bottom")
        a.segmented_control("Batas emisi", list(batas), default=list(batas)[0], key="batas_prioritas", label_visibility="collapsed")
        t = daftar_kapal(d)
        with b:
            unduh(t, "kapal_prioritas_eu_mrv_2024.csv", "Unduh daftar", "unduh_prioritas")
        if len(t):
            tabel(t, ANGKA_KAPAL, 360)
        else:
            st.info("Tidak ada kapal pada batas ini. Coba pilih batas yang lebih rendah.")

# ================================================================== PERUSAHAAN
elif halaman == "Perusahaan":
    p = X.groupby("perusahaan").agg(co2=("co2_ton", "sum"), kapal=("imo_number", "size")).sort_values("co2", ascending=False)
    if st.session_state.get("cari_perusahaan") not in p.index:
        st.session_state["cari_perusahaan"] = p.index[0]
    nama = st.selectbox("Cari perusahaan", sorted(p.index), key="cari_perusahaan", help="Klik, lalu ketik sebagian nama perusahaan.")
    d, r = X[X.perusahaan == nama], int(p.co2.rank(ascending=False, method="min")[nama])
    c = d[d.kali_median.notna()]
    boros = int((c.kali_median > 1).sum())
    kpi(("Peringkat emisi", f"ke-{fmt(r)}", f"dari {fmt(len(p))}", "perusahaan, urut dari emisi terbesar", True),
        ("Total emisi", singkat(d.co2_ton.sum()), "ton CO2", f"{persen(d.co2_ton.sum(), total, 2)} dari emisi yang ditampilkan", False),
        ("Wajib lapor EU ETS", singkat(d.co2_ets_ton.sum()), "ton CO2", f"{persen(d.co2_ets_ton.sum(), d.co2_ton.sum())} dari emisinya", False),
        ("Lebih boros dari kapal sejenis", fmt(boros), f"dari {fmt(len(c))} kapal", "CO2 per jam di atas median jenisnya", False))
    a, b = st.columns([2, 3], gap="small")
    g = d.groupby("jenis").agg(co2=("co2_ton", "sum"), kapal=("imo_number", "size")).sort_values("co2").reset_index()
    g["label"] = [persen(x, d.co2_ton.sum()) for x in g.co2]
    g["ribu"] = g.co2 / 1e3
    g["info"] = [f"{fmt(x)} ton CO2, {fmt(n)} kapal" for x, n in zip(g.co2, g.kapal)]
    with kartu(a, "Emisi armada menurut jenis kapal", f"Terbesar dari {g.jenis.iloc[-1]}, {g.label.iloc[-1]} dari emisi perusahaan"):
        batang(g, "ribu", "jenis", "label", [g.jenis.iloc[-1]], "CO2 (ribu ton)", "info", 390 if len(g) > 4 else 300, 1.4)
    with kartu(b, "Kapal dalam armada", f"{fmt(len(d))} kapal, median {fmt(d.co2_ton.median())} ton CO2 per kapal",
               "Kali median sejenis di atas 1 berarti CO2 per jam lebih tinggi daripada kapal sejenis pada umumnya. Ukuran kapal belum diperhitungkan.",
               "Satu grup usaha bisa tercatat dengan beberapa nama perusahaan. Coba cari variasi namanya."):
        t = daftar_kapal(d).drop(columns="Perusahaan")
        tabel(t, ANGKA_KAPAL, 320)
        unduh(t, "armada_eu_mrv_2024.csv", "Unduh daftar armada", "unduh_armada")

# ================================================================== EFISIENSI
elif halaman == "Efisiensi":
    ok = X[X.intensitas.notna()]
    a, b = st.columns(2, gap="small")
    jenis_ada = [SEMUA] + sorted(X.jenis.unique())
    if st.session_state.get("banding_jenis") not in jenis_ada:
        st.session_state["banding_jenis"] = SEMUA
    pilih = st.session_state["banding_jenis"]
    E = X if pilih == SEMUA else X[X.jenis == pilih]
    e = E.groupby("efisiensi", as_index=False).agg(kapal=("imo_number", "size"), rata=("co2_ton", "mean"))
    cukup = e[(e.kapal >= 10) & (e.efisiensi != "Tidak berlaku")].sort_values("rata", ascending=False)
    if len(cukup) >= 2 and cukup.rata.iloc[-1] > 0:
        t, w = cukup.iloc[0], cukup.iloc[-1]
        temuan = f"Rata-rata {t.efisiensi} {fmt(t.rata / w.rata, 2)} kali {w.efisiensi}"
        sorot = [t.efisiensi]
    else:
        temuan, sorot = "Kapal per standar terlalu sedikit untuk dibandingkan", []
    with kartu(a, "CO2 per kapal menurut standar efisiensi", temuan,
               "Angka gabungan bercampur dengan perbedaan jenis kapal. Pilih satu jenis kapal agar perbandingannya lebih setara." if pilih == SEMUA
               else "Ukuran dan jarak tempuh kapal belum diperhitungkan, jadi ini bukan bukti bahwa satu standar lebih boros.",
               "EEDI adalah indeks rancangan kapal baru, EEXI untuk kapal yang sudah beroperasi, EIV nilai perkiraan. Kelompok Tidak berlaku tidak ikut dibandingkan."):
        st.selectbox("Bandingkan untuk", jenis_ada, key="banding_jenis")
        e["label"] = [f"{fmt(r)} ton<br>{fmt(n)} kapal" for r, n in zip(e.rata, e.kapal)]
        fig = px.bar(e, x="efisiensi", y="rata", text="label")
        fig.update_traces(marker_color=[TEGAS if x in sorot else REDUP for x in e.efisiensi], textposition="outside", cliponaxis=False,
                          hovertemplate="%{x}<br>%{text}<extra></extra>")
        fig.update_yaxes(visible=False, range=[0, max(e.rata.max() * 1.25, 1)])
        fig.update_xaxes(title="")
        tampil(fig, 300)

    h = ok.groupby("jenis").agg(co2=("co2_ton", "sum"), jam=("jam_di_laut", "sum"), kapal=("imo_number", "size"))
    h = h[h.kapal >= 30] if (h.kapal >= 30).any() else h
    h = h.assign(i=h.co2 / h.jam).sort_values("i").reset_index()
    h["label"], h["info"] = [fmt(x, 1) for x in h.i], [f"{fmt(x, 2)} ton per jam, {fmt(n)} kapal" for x, n in zip(h.i, h.kapal)]
    temuan = (f"{h.jenis.iloc[-1]} paling intensif, {fmt(h.i.iloc[-1] / h.i.iloc[0], 1)} kali {h.jenis.iloc[0]}" if len(h) > 1
              else f"{h.jenis.iloc[0]}: {h.label.iloc[0]} ton CO2 per jam" if len(h) else "Tidak ada kapal dengan jam berlayar")
    with kartu(b, "Intensitas: ton CO2 per jam berlayar", temuan, "Dihitung dari kapal dengan CO2 dan jam di laut lebih dari nol.",
               "Hanya jenis dengan minimal 30 kapal yang ditampilkan bila tersedia."):
        if len(h):
            batang(h, "i", "jenis", "label", [h.jenis.iloc[-1]], "Ton CO2 per jam", "info", 385, 1.2)

    a, b = st.columns([2, 3], gap="small")
    if len(ok) >= 30:
        rho = ok.jam_di_laut.rank().corr(ok.co2_ton.rank())
        kuat = "erat" if rho >= .7 else "cukup erat" if rho >= .4 else "lemah"
        temuan = f"Lama berlayar dan emisi berhubungan {kuat} (korelasi peringkat {fmt(rho, 2)})"
    else:
        temuan = "Kapal terlalu sedikit untuk menyimpulkan hubungan"
    with kartu(a, "Jam di laut dan emisi", temuan, "Kapal dengan jam berlayar sama tetap bisa berbeda jauh emisinya, jadi lama berlayar bukan satu-satunya penentu.",
               f"Grafik memuat {fmt(min(3000, len(ok)))} dari {fmt(len(ok))} kapal, dipilih acak. Tiga kelompok beremisi terbesar diberi warna."):
        sm = ok.sample(min(3000, len(ok)), random_state=1)
        utama = ok.groupby("kelompok").co2_ton.sum().nlargest(3).index.tolist()
        sm = sm.assign(warna=np.where(sm.kelompok.isin(utama), sm.kelompok, "Lainnya"))
        fig = px.scatter(sm, x="jam_di_laut", y="co2_ton", color="warna", hover_name="nama_kapal", opacity=.6, category_orders={"warna": ["Lainnya"] + utama},
                         color_discrete_map={"Lainnya": "#cdd5dd", **dict(zip(utama, [TEGAS, ORANYE, "#00b894"]))})
        fig.update_traces(marker_size=5, hovertemplate="%{hovertext}<br>%{x:,.0f} jam di laut<br>%{y:,.0f} ton CO2<extra></extra>")
        fig.update_xaxes(title="Jam di laut", tickformat=",.0f")
        fig.update_yaxes(title="CO2 (ton)", tickformat=",.0f")
        tampil(fig, 380, legend={"orientation": "h", "y": 1.14, "x": 0, "title": ""})

    jg = X[X.janggal].sort_values("kali_median", ascending=False)
    naik = int((jg.kali_median > 1).sum())
    with kartu(b, "Kapal dengan intensitas tidak wajar", f"{fmt(len(jg))} kapal perlu diperiksa, {fmt(naik)} di antaranya jauh terlalu tinggi" if len(jg) else "Tidak ada kapal yang ditandai",
               "Ditandai bila berbeda lebih dari 3 simpangan baku (skala log) dari kapal sejenis di seluruh data.",
               "Nilai ekstrem sering berasal dari jam di laut yang sangat kecil atau salah lapor. Kapal ini hanya ditandai dan tetap ikut dihitung."):
        if len(jg):
            t = jg[["nama_kapal", "jenis", "intensitas", "kali_median", "co2_ton", "jam_di_laut"]].copy()
            t["imo"] = jg.imo_number.astype(str)
            t.columns = ["Kapal", "Jenis", "Ton per jam", "Kali median sejenis", "CO2 (ton)", "Jam di laut", "IMO"]
            tabel(t, {"Ton per jam": 2, "Kali median sejenis": 2, "CO2 (ton)": 0, "Jam di laut": 1}, 330)
            unduh(t, "kapal_intensitas_tidak_wajar.csv", "Unduh daftar", "unduh_janggal")

# ================================================================== DATA DAN ISTILAH
else:
    META = os.path.join(D, "Metadata_Repository_EU_MRV.xlsx")
    tab = st.tabs(["Istilah", "Kualitas data", "Elemen model", "Indikator DAX", "Aturan kualitas", "Peta pertanyaan", "Peta BI Roadmap", "Kolom sumber"])
    with tab[0]:
        a, b = st.columns(2, gap="medium")
        for i, (nama, arti) in enumerate(ISTILAH):
            (a if i < (len(ISTILAH) + 1) // 2 else b).markdown(f"**{nama}**  \n{arti}")
        with st.expander("Nama jenis kapal pada data asli"):
            st.dataframe(pd.DataFrame(sorted((v, k) for k, v in JENIS.items()), columns=["Nama di dashboard", "Nama pada data EU MRV"]), hide_index=True, width="stretch")
        st.caption("Data tahunan 2024, bukan realtime, dan hanya mencakup kapal yang singgah di pelabuhan Uni Eropa, sehingga tidak mewakili seluruh pelayaran dunia.")
    with tab[1]:
        nol, tanpa = int((F.co2_ton == 0).sum()), int(F.co2_per_kerja_massa.isna().sum())
        with kartu(st, f"Hasil pengecekan {fmt(len(F))} kapal", "Total emisi bisa dipakai: nomor IMO unik dan tidak ada CO2 negatif"
                   if not F.imo_number.duplicated().any() and not (F.co2_ton < 0).any() else "Ada pelanggaran yang perlu diperiksa",
                   f"{fmt(nol)} kapal ({persen(nol, len(F))}) melaporkan CO2 nol. Kapal ini menurunkan rata-rata dan median, tetapi tidak mengubah total.",
                   f"CO2 per kerja massa kosong pada {persen(tanpa, len(F))} kapal, sehingga belum layak menjadi ukuran utama.",
                   "Nama perusahaan tidak seragam sehingga peringkat bisa terpecah. Laporan parsial (1.027 kapal) tidak dianalisis.",
                   "Tab ini selalu memeriksa seluruh data, sehingga penyaring tidak berpengaruh."):
            tabel(pd.DataFrame([
                ["CO2 bernilai nol", nol, "Dipertahankan; dikecualikan dari ukuran intensitas"],
                ["Jam di laut nol", int((F.jam_di_laut == 0).sum()), "Intensitas dikosongkan"],
                ["Intensitas tidak wajar", int(F.janggal.sum()), "Ditandai di halaman Efisiensi"],
                ["CO2 per jarak kosong", int(F.co2_per_jarak_kg_nm.isna().sum()), "Teks 'Division by zero!' di sumber diubah menjadi kosong"],
                ["CO2 per kerja massa kosong", tanpa, "Dibiarkan kosong"],
                ["Pelabuhan registrasi kosong", int(F.pelabuhan_registrasi.isna().sum()), "Dibiarkan kosong"],
                ["Nomor IMO kapal tidak unik", int(F.imo_number.duplicated().sum()), "Tidak ada pelanggaran"],
                ["CO2 negatif", int((F.co2_ton < 0).sum()), "Tidak ada pelanggaran"],
            ], columns=["Pengecekan", "Jumlah kapal", "Penanganan"]), {"Jumlah kapal": 0})
    for t, lembar in zip(tab[2:7], ["Metadata_Elemen", "Indikator_DAX", "Aturan_Kualitas", "Peta_Pertanyaan", "Roadmap_16_Langkah"]):
        with t:
            st.dataframe(pd.read_excel(META, sheet_name=lembar).fillna("").astype(str), width="stretch", hide_index=True)
    with tab[7]:
        cari = st.text_input("Cari kolom", placeholder="Misalnya: distance")
        kd = KAMUS if not cari else KAMUS[KAMUS.apply(lambda r: cari.lower() in " ".join(map(str, r.values)).lower(), axis=1)]
        st.dataframe(kd, width="stretch", hide_index=True)
