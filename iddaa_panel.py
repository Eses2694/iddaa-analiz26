import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson
import io
import os
import json

st.set_page_config(page_title="Pro İddaa Analiz Stüdyosu", page_icon="⚽", layout="wide")

st.markdown("""
<style>
    @import url('https://googleapis.com');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding-top: 1.2rem; padding-bottom: 2.5rem; max-width: 1400px; }

    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #065f46 100%);
        padding: 22px 28px;
        border-radius: 16px;
        color: white;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 18px;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero-title { font-size: 1.75rem; font-weight: 800; margin: 0; letter-spacing: -0.5px; }
    .hero-sub { font-size: 0.9rem; color: #cbd5e1; margin-top: 4px; }
    .hero-badge {
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid #10b981;
        color: #6ee7b7;
        padding: 8px 16px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        text-align: center;
    }

    .top-card {
        background: linear-gradient(180deg, rgba(255,255,255,0.04) 0%, rgba(255,255,255,0.01) 100%);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-top: 4px solid #10b981;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        margin-bottom: 10px;
    }
    .top-card-lig { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.6px; color: #64748b; font-weight: 700; }
    .top-card-val { font-size: 1.45rem; font-weight: 800; color: #10b981; margin: 4px 0; }
    .top-card-mac { font-size: 0.92rem; font-weight: 600; opacity: 0.9; }

    .badge-ms { background-color: rgba(16, 185, 129, 0.16); color: #10b981; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.85rem; }
    .badge-gol { background-color: rgba(245, 158, 11, 0.16); color: #f59e0b; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.85rem; }
    .badge-kombo { background-color: rgba(139, 92, 246, 0.18); color: #a78bfa; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.85rem; }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(148, 163, 184, 0.25);
        padding: 12px 16px;
        border-radius: 12px;
    }
    @media (max-width: 768px) {
        .hero-banner { flex-direction: column; align-items: flex-start; gap: 12px; padding: 18px; }
        .hero-title { font-size: 1.35rem; }
    }
</style>
""", unsafe_allow_html=True)

LIG_SOZLUGU = {
    'E0': 'İngiltere - Premier Lig', 'E1': 'İngiltere - Championship', 'E2': 'İngiltere - League 1', 'E3': 'İngiltere - League 2',
    'D1': 'Almanya - Bundesliga', 'D2': 'Almanya - 2. Bundesliga',
    'I1': 'İtalya - Serie A', 'I2': 'İtalya - Serie B',
    'SP1': 'İspanya - La Liga', 'SP2': 'İspanya - La Liga 2',
    'F1': 'Fransa - Ligue 1', 'F2': 'Fransa - Ligue 2',
    'N1': 'Hollanda - Eredivisie', 'B1': 'Belçika - Pro League',
    'P1': 'Portekiz - Liga Portugal', 'T1': 'Türkiye - Süper Lig',
    'G1': 'Yunanistan - Super League', 'SC0': 'İskoçya - Premiership', 'SC1': 'İskoçya - Championship'
}

def lig_adi_duzelt(row):
    kod = str(row['Lig']).strip()
    if kod in LIG_SOZLUGU:
        return LIG_SOZLUGU[kod]
    ulke = str(row['Ulke']).strip() if pd.notna(row.get('Ulke')) and str(row.get('Ulke')) != 'nan' else ''
    return f"{ulke} - {kod}" if ulke else kod

@st.cache_data
def veri_ve_elo_hazirla():
    df = pd.read_csv("birlesik_veri.csv", low_memory=False)
    df['Lig_Tam'] = df.apply(lig_adi_duzelt, axis=1)
    df['Toplam_Gol'] = df['Ev_Gol'] + df['Dep_Gol']
    df['KG_Var'] = np.where((df['Ev_Gol'] > 0) & (df['Dep_Gol'] > 0), 1, 0)
    df['Ust_25'] = np.where(df['Toplam_Gol'] > 2.5, 1, 0)
    df['IY_Toplam'] = df['IY_Ev_Gol'] + df['IY_Dep_Gol']

    elo = {}
    k_faktor, ev_avantaj = 24, 55
    for _, r in df.iterrows():
        ev, dep, res = r['Ev_Sahibi'], r['Deplasman'], r['Sonuc']
        if pd.isna(ev) or pd.isna(dep) or res not in ['H', 'D', 'A']:
            continue
        r_ev, r_dep = elo.get(ev, 1500.0), elo.get(dep, 1500.0)
        beklenen_ev = 1.0 / (1.0 + 10.0 ** ((r_dep - (r_ev + ev_avantaj)) / 400.0))
        skor_ev = 1.0 if res == 'H' else (0.5 if res == 'D' else 0.0)
        gol_farki = abs(r['Ev_Gol'] - r['Dep_Gol']) if pd.notna(r['Ev_Gol']) else 1
        degisim = k_faktor * (1.0 + (0.15 * max(0, gol_farki - 1))) * (skor_ev - beklenen_ev)
        elo[ev], elo[dep] = r_ev + degisim, r_dep - degisim
    return df, elo

df, elo_sozluk = veri_ve_elo_hazirla()
def takim_form_getir(takim, son_n=5):
    maclar = df[(df['Ev_Sahibi'] == takim) | (df['Deplasman'] == takim)].tail(son_n)
    if maclar.empty:
        return "-", 0.0
    seri, puan = [], 0
    for _, r in maclar.iterrows():
        if r['Ev_Sahibi'] == takim:
            if r['Sonuc'] == 'H': seri.append('G'); puan += 3
            elif r['Sonuc'] == 'D': seri.append('B'); puan += 1
            else: seri.append('M')
        else:
            if r['Sonuc'] == 'A': seri.append('G'); puan += 3
            elif r['Sonuc'] == 'D': seri.append('B'); puan += 1
            else: seri.append('M')
    return "-".join(seri), round(puan / len(maclar), 2)

def agirlikli_ort(seri, n=8):
    s = seri.dropna().tail(n)
    return np.average(s, weights=np.linspace(0.4, 1.6, len(s))) if len(s) > 0 else np.nan

def ensemble_mac_analizi(lig_tam, ev, dep, o1=np.nan, ox=np.nan, o2=np.nan):
    lig_df = df[df['Lig_Tam'].str.lower() == str(lig_tam).lower()]
    if len(lig_df) < 20:
        lig_df = df

    elo_ev, elo_dep = elo_sozluk.get(ev, 1500.0), elo_sozluk.get(dep, 1500.0)
    elo_fark = (elo_ev + 55) - elo_dep
    elo_p1 = 1.0 / (1.0 + 10.0 ** (-elo_fark / 400.0))
    elo_px = 0.27 * np.exp(-((elo_fark / 280.0) ** 2))
    elo_p1_net = elo_p1 * (1 - elo_px * 0.5)
    elo_p2_net = max(0.02, 1.0 - elo_p1_net - elo_px)

    ev_seri, ev_ppg = takim_form_getir(ev, 5)
    dep_seri, dep_ppg = takim_form_getir(dep, 5)
    toplam_ppg = ev_ppg + dep_ppg if (ev_ppg + dep_ppg) > 0 else 3.0
    form_p1 = (ev_ppg / toplam_ppg) * 0.78
    form_p2 = (dep_ppg / toplam_ppg) * 0.72
    form_px = max(0.15, 1.0 - form_p1 - form_p2)

    lig_ev_ort = max(1.1, lig_df['Ev_Gol'].mean())
    lig_dep_ort = max(0.9, lig_df['Dep_Gol'].mean())
    ev_ic, dep_dis = lig_df[lig_df['Ev_Sahibi'] == ev], lig_df[lig_df['Deplasman'] == dep]

    ev_atilan = agirlikli_ort(ev_ic['Ev_Gol'], 8) if len(ev_ic) >= 2 else lig_ev_ort
    ev_yenilen = agirlikli_ort(ev_ic['Dep_Gol'], 8) if len(ev_ic) >= 2 else lig_dep_ort
    dep_atilan = agirlikli_ort(dep_dis['Dep_Gol'], 8) if len(dep_dis) >= 2 else lig_dep_ort
    dep_yenilen = agirlikli_ort(dep_dis['Ev_Gol'], 8) if len(dep_dis) >= 2 else lig_ev_ort

    ev_isabet = agirlikli_ort(ev_ic['Ev_Isabetli_Sut'], 8)
    dep_isabet = agirlikli_ort(dep_dis['Dep_Isabetli_Sut'], 8)
    ev_korner = agirlikli_ort(ev_ic['Ev_Korner'], 8)
    dep_korner = agirlikli_ort(dep_dis['Dep_Korner'], 8)

    b_ev = (ev_atilan / lig_ev_ort) * (dep_yenilen / lig_ev_ort) * lig_ev_ort
    b_dep = (dep_atilan / lig_dep_ort) * (ev_yenilen / lig_dep_ort) * lig_dep_ort

    if pd.notna(ev_isabet) and pd.notna(dep_isabet):
        b_ev = (b_ev * 0.65) + ((ev_isabet * 0.31) * 0.35)
        b_dep = (b_dep * 0.65) + ((dep_isabet * 0.31) * 0.35)

    elo_carpan = np.clip(elo_fark / 600.0, -0.35, 0.35)
    b_ev = np.clip(b_ev * (1 + elo_carpan), 0.35, 3.80)
    b_dep = np.clip(b_dep * (1 - elo_carpan), 0.30, 3.50)

    ev_iy_gol, dep_iy_gol = agirlikli_ort(ev_ic['IY_Toplam'], 8), agirlikli_ort(dep_dis['IY_Toplam'], 8)
    beklenen_iy_gol = (ev_iy_gol + dep_iy_gol) / 2 if (pd.notna(ev_iy_gol) and pd.notna(dep_iy_gol)) else (b_ev + b_dep) * 0.44
    iy_05_ust_prob = (1 - poisson.pmf(0, max(0.2, beklenen_iy_gol))) * 100

    matris = np.outer(poisson.pmf(range(12), b_ev), poisson.pmf(range(12), b_dep))
    pois_p1, pois_px, pois_p2 = np.sum(np.tril(matris, -1)), np.sum(np.diag(matris)), np.sum(np.triu(matris, 1))

    if pd.notna(o1) and pd.notna(ox) and pd.notna(o2) and o1 > 1 and o2 > 1:
        h1, hx, h2 = 1/o1, 1/ox, 1/o2
        th = h1 + hx + h2
        piy_p1, piy_px, piy_p2 = h1/th, hx/th, h2/th
        final_p1 = (elo_p1_net * 0.30) + (pois_p1 * 0.25) + (form_p1 * 0.20) + (piy_p1 * 0.25)
        final_px = (elo_px * 0.30) + (pois_px * 0.25) + (form_px * 0.20) + (piy_px * 0.25)
        final_p2 = (elo_p2_net * 0.30) + (pois_p2 * 0.25) + (form_p2 * 0.20) + (piy_p2 * 0.25)
    else:
        final_p1 = (elo_p1_net * 0.40) + (pois_p1 * 0.35) + (form_p1 * 0.25)
        final_px = (elo_px * 0.40) + (pois_px * 0.35) + (form_px * 0.25)
        final_p2 = (elo_p2_net * 0.40) + (pois_p2 * 0.35) + (form_p2 * 0.25)

    toplam_p = final_p1 + final_px + final_p2
    ms1, msx, ms2 = (final_p1 / toplam_p) * 100, (final_px / toplam_p) * 100, (final_p2 / toplam_p) * 100
    p_alt = sum(matris[i, j] * 100 for i in range(12) for j in range(12) if i + j < 2.5)
    p_ust = 100 - p_alt
    p_kg = sum(matris[i, j] * 100 for i in range(1, 12) for j in range(1, 12))
    en_olasi_skor = f"{int(round(b_ev))}-{int(round(b_dep))}"

    ms1_ust25 = sum(matris[i, j] * 100 for i in range(12) for j in range(12) if i > j and (i + j) >= 3)
    ms2_ust25 = sum(matris[i, j] * 100 for i in range(12) for j in range(12) if j > i and (i + j) >= 3)
    kg_ust25 = sum(matris[i, j] * 100 for i in range(1, 12) for j in range(1, 12) if (i + j) >= 3)
    kg_alt25 = matris[1, 1] * 100
    gol_6_arti = sum(matris[i, j] * 100 for i in range(12) for j in range(12) if (i + j) >= 6)

    secenekler = {'MS 1': ms1, 'MS 2': ms2, '2.5 ÜST': p_ust, '2.5 ALT': p_alt, 'KG VAR': p_kg, 'İY 0.5 ÜST': iy_05_ust_prob}
    en_guclu = max(secenekler, key=secenekler.get)
    guven = secenekler[en_guclu]

    return {
        'Elo_Ev': int(round(elo_ev)), 'Elo_Dep': int(round(elo_dep)),
        'Form_Ev': f"{ev_seri} ({ev_ppg})", 'Form_Dep': f"{dep_seri} ({dep_ppg})",
        'MS1_%': round(ms1, 1), 'MSX_%': round(msx, 1), 'MS2_%': round(ms2, 1),
        'UST_25_%': round(p_ust, 1), 'KG_%': round(p_kg, 1), 'IY_05_UST_%': round(iy_05_ust_prob, 1),
        'MS1_UST_%': round(ms1_ust25, 1), 'MS2_UST_%': round(ms2_ust25, 1),
        'KG_UST_%': round(kg_ust25, 1), 'KG_ALT_%': round(kg_alt25, 1), 'GOL_6_%': round(gol_6_arti, 1),
        'Skor': en_olasi_skor, 'One_Cikan': f"⭐ {en_guclu} (%{guven:.0f})", 'Guven': round(guven, 1),
        'B_Ev': round(b_ev, 2), 'B_Dep': round(b_dep, 2),
        'Korner_Ort': round(ev_korner + dep_korner, 1) if pd.notna(ev_korner) and pd.notna(dep_korner) else None
    }
KAYITLI_BULTEN = "fixtures.xlsx"
KAYITLI_DUNYA = "dunya_fixtures.xlsx"
KAYITLI_MANUEL = "aktif_manuel.json"

if 'manuel_maclar' not in st.session_state:
    if os.path.exists(KAYITLI_MANUEL):
        with open(KAYITLI_MANUEL, "r", encoding="utf-8") as f:
            st.session_state['manuel_maclar'] = json.load(f)
    else:
        st.session_state['manuel_maclar'] = []

st.markdown(f"""
<div class="hero-banner">
    <div>
        <div class="hero-title">⚽ PRO İDDAA ANALİZ STÜDYOSU</div>
        <div class="hero-sub">4 Katmanlı Ensemble Yapay Zeka Motoru • Dinamik Elo • xG Şut Baskısı • Oran Kalibrasyonu</div>
    </div>
    <div class="hero-badge">📊 {len(df):,} Maçlık Veri Havuzu</div>
</div>
""", unsafe_allow_html=True)

tab_dosya, tab_manuel = st.tabs(["📂 Haftalık Fikstürler (Otomatik)", "➕ Tekil Maç Ekle / Sil"])

with tab_dosya:
    c_ana, c_dunya = st.columns(2)
    with c_ana:
        yuklenen_ana = st.file_uploader("Ana Ligler Fikstürü (.xlsx):", type=["xlsx", "xls"], key="up_ana")
        if yuklenen_ana is not None:
            with open(KAYITLI_BULTEN, "wb") as f: f.write(yuklenen_ana.getbuffer())
            st.success("✅ Ana bülten güncellendi!")
        elif os.path.exists(KAYITLI_BULTEN):
            st.caption("📌 'fixtures.xlsx' (Ana Ligler) otomatik yüklü.")
    with c_dunya:
        yuklenen_dunya = st.file_uploader("Diğer Dünya Ligleri Fikstürü (.xlsx):", type=["xlsx", "xls"], key="up_dunya")
        if yuklenen_dunya is not None:
            with open(KAYITLI_DUNYA, "wb") as f: f.write(yuklenen_dunya.getbuffer())
            st.success("✅ Dünya ligleri bülteni güncellendi!")
        elif os.path.exists(KAYITLI_DUNYA):
            st.caption("📌 'dunya_fixtures.xlsx' (Diğer Ligler) otomatik yüklü.")

with tab_manuel:
    c_lig, c_ev, c_dep, c_btn = st.columns([2, 2, 2, 1.5])
    tum_ligler_tam = sorted(df['Lig_Tam'].dropna().unique().tolist())
    with c_lig:
        sec_lig = st.selectbox("Lig:", tum_ligler_tam, index=tum_ligler_tam.index("Turkey - Super Lig") if "Turkey - Super Lig" in tum_ligler_tam else 0)
    lig_takimlari = sorted(list(set(df[df['Lig_Tam'] == sec_lig]['Ev_Sahibi'].dropna()).union(set(df[df['Lig_Tam'] == sec_lig]['Deplasman'].dropna()))))
    with c_ev:
        sec_ev = st.selectbox("Ev Sahibi:", lig_takimlari, key="m_ev")
    with c_dep:
        sec_dep = st.selectbox("Deplasman:", lig_takimlari, index=1 if len(lig_takimlari) > 1 else 0, key="m_dep")
    with c_btn:
        st.write("")
        st.write("")
        b_ekle, b_sil = st.columns(2)
        with b_ekle:
            if st.button("➕ Ekle", use_container_width=True) and sec_ev != sec_dep:
                st.session_state['manuel_maclar'].append({'Lig_Tam': sec_lig, 'HomeTeam': sec_ev, 'AwayTeam': sec_dep})
                with open(KAYITLI_MANUEL, "w", encoding="utf-8") as f:
                    json.dump(st.session_state['manuel_maclar'], f, ensure_ascii=False)
                st.rerun()
        with b_sil:
            if st.button("🗑️ Tümü", use_container_width=True, help="Tüm özel maçları sil"):
                st.session_state['manuel_maclar'] = []
                if os.path.exists(KAYITLI_MANUEL): os.remove(KAYITLI_MANUEL)
                st.rerun()

    if st.session_state['manuel_maclar']:
        st.markdown("**📌 Eklenen Tekil Maçlar (İstemediğinizi tek tıkla çıkarabilirsiniz):**")
        sil_cols = st.columns(min(4, len(st.session_state['manuel_maclar'])))
        for idx_m, mac_item in enumerate(st.session_state['manuel_maclar']):
            with sil_cols[idx_m % 4]:
                if st.button(f"❌ {mac_item['HomeTeam']} - {mac_item['AwayTeam']}", key=f"del_m_{idx_m}", use_container_width=True):
                    st.session_state['manuel_maclar'].pop(idx_m)
                    with open(KAYITLI_MANUEL, "w", encoding="utf-8") as f:
                        json.dump(st.session_state['manuel_maclar'], f, ensure_ascii=False)
                    st.rerun()

analiz_listesi_df = pd.DataFrame()
if st.session_state['manuel_maclar']:
    m_df = pd.DataFrame(st.session_state['manuel_maclar'])
    m_df['Date'], m_df['Time'] = 'Özel Seçim', '-'
    m_df['Ozel_Isaret'] = True
    analiz_listesi_df = pd.concat([analiz_listesi_df, m_df], ignore_index=True)

if os.path.exists(KAYITLI_BULTEN):
    fikstur_sekmeler = pd.read_excel(KAYITLI_BULTEN, sheet_name=None)
    f_df = pd.concat(fikstur_sekmeler.values(), ignore_index=True).dropna(subset=['HomeTeam', 'AwayTeam'])
    f_df['Lig_Tam'] = f_df['Div'].map(LIG_SOZLUGU).fillna(f_df['Div'])
    f_df['Ozel_Isaret'] = False
    analiz_listesi_df = pd.concat([analiz_listesi_df, f_df], ignore_index=True)

if os.path.exists(KAYITLI_DUNYA):
    dunya_sekmeler = pd.read_excel(KAYITLI_DUNYA, sheet_name=None)
    d_df = pd.concat(dunya_sekmeler.values(), ignore_index=True)
    d_df = d_df.rename(columns={'Home': 'HomeTeam', 'Away': 'AwayTeam'})
    d_df = d_df.dropna(subset=['HomeTeam', 'AwayTeam'])
    if 'Country' in d_df.columns and 'League' in d_df.columns:
        d_df['Lig_Tam'] = d_df['Country'].astype(str).str.strip() + " - " + d_df['League'].astype(str).str.strip()
    elif 'Div' in d_df.columns:
        d_df['Lig_Tam'] = d_df['Div'].map(LIG_SOZLUGU).fillna(d_df['Div'])
    else:
        d_df['Lig_Tam'] = 'Diğer Ligler'
    d_df['Ozel_Isaret'] = True
    analiz_listesi_df = pd.concat([analiz_listesi_df, d_df], ignore_index=True)
if not analiz_listesi_df.empty:
    gun_sozlugu = {0: 'Pazartesi', 1: 'Salı', 2: 'Çarşamba', 3: 'Perşembe', 4: 'Cuma', 5: 'Cumartesi', 6: 'Pazar'}
    sonuclar = []
    for _, r in analiz_listesi_df.iterrows():
        o1, ox, o2 = r.get('B365H', np.nan), r.get('B365D', np.nan), r.get('B365A', np.nan)
        oust = r.get('B365>2.5', np.nan)
        a = ensemble_mac_analizi(r['Lig_Tam'], r['HomeTeam'], r['AwayTeam'], o1, ox, o2)
        tarih_ham = r.get('Date', '')
        tarih_str = str(tarih_ham)[:10]

        if tarih_str == 'Özel Seçim':
            gun_adi = 'Özel Seçim'
            kisa_tarih = 'Özel'
            tarih_dt = pd.NaT
        else:
            dt = pd.to_datetime(tarih_ham, dayfirst=True, errors='coerce')
            tarih_dt = dt.normalize() if pd.notna(dt) else pd.NaT
            gun_adi = gun_sozlugu[dt.dayofweek] if pd.notna(dt) else 'Diğer'
            kisa_tarih = f"{dt.strftime('%d.%m')} {gun_adi[:3]}" if pd.notna(dt) else tarih_str

        sonuclar.append({
            'Tarih': tarih_str,
            'Tarih_DT': tarih_dt,
            'Kisa_Tarih': kisa_tarih,
            'Gün': gun_adi,
            'Saat': str(r.get('Time', ''))[:5],
            'Lig': r['Lig_Tam'],
            'Maç': f"{r['HomeTeam']}  vs  {r['AwayTeam']}",
            'Ev Sahibi': r['HomeTeam'],
            'Deplasman': r['AwayTeam'],
            'Ozel_Mi': bool(r.get('Ozel_Isaret', False)),
            'MS1 %': a['MS1_%'], 'MSX %': a['MSX_%'], 'MS2 %': a['MS2_%'],
            'İY 0.5 Üst %': a['IY_05_UST_%'],
            '2.5 Üst %': a['UST_25_%'], 'KG Var %': a['KG_%'],
            'MS1+2.5Üst %': a['MS1_UST_%'], 'MS2+2.5Üst %': a['MS2_UST_%'],
            'KG+2.5Üst %': a['KG_UST_%'], 'KG+2.5Alt %': a['KG_ALT_%'], '+6 Gol %': a['GOL_6_%'],
            'Skor': a['Skor'],
            'Öne Çıkan Tercih': a['One_Cikan'],
            'Oran_1': o1, 'Oran_2': o2, 'Oran_Ust': oust,
            'Elo Güç': f"{a['Elo_Ev']} - {a['Elo_Dep']}",
            'Form (Ev | Dep)': f"{a['Form_Ev']} | {a['Form_Dep']}",
            'Guven': a['Guven'], 'B_Ev': a['B_Ev'], 'B_Dep': a['B_Dep'], 'Korner_Ort': a['Korner_Ort']
        })

    sonuc_df = pd.DataFrame(sonuclar)

    v_baslik_col, v_secim_col = st.columns([2.2, 1.3])
    with v_baslik_col:
        st.subheader("🏆 Günün En Yüksek Güvenli 3 Analizi")

    bugun_dt = pd.Timestamp.now().normalize()
    gun_sirasi_v = ['Pazartesi', 'Salı', 'Çarşamba', 'Perşembe', 'Cuma', 'Cumartesi', 'Pazar']
    bulten_gunleri = [g for g in gun_sirasi_v if g in sonuc_df['Gün'].unique()]

    with v_secim_col:
        vitrin_gun_secim = st.selectbox(
            "Vitrin Günü:",
            ["📅 Bugün (Otomatik)"] + bulten_gunleri + ["🌍 Tüm Bülten"],
            label_visibility="collapsed"
        )

    if vitrin_gun_secim == "📅 Bugün (Otomatik)":
        vitrin_havuz = sonuc_df[sonuc_df['Tarih_DT'] == bugun_dt]
        if vitrin_havuz.empty:
            gelecek_maclar = sonuc_df[sonuc_df['Tarih_DT'] >= bugun_dt].sort_values(by='Tarih_DT')
            if not gelecek_maclar.empty:
                en_yakin_tarih = gelecek_maclar.iloc[0]['Tarih_DT']
                vitrin_havuz = sonuc_df[sonuc_df['Tarih_DT'] == en_yakin_tarih]
            else:
                vitrin_havuz = sonuc_df
    elif vitrin_gun_secim == "🌍 Tüm Bülten":
        vitrin_havuz = sonuc_df
    else:
        vitrin_havuz = sonuc_df[sonuc_df['Gün'] == vitrin_gun_secim]

    top3 = vitrin_havuz.sort_values(by="Guven", ascending=False).head(3)
    v_cols = st.columns(3)
    serit_renkleri = ["#f59e0b", "#10b981", "#3b82f6"]
    for idx_v, (_, row_v) in enumerate(top3.iterrows()):
        with v_cols[idx_v]:
            renk = serit_renkleri[idx_v]
            st.markdown(f"""
            <div class="top-card" style="border-top-color: {renk};">
                <div class="top-card-lig">{row_v['Lig']} • {row_v['Kisa_Tarih']}</div>
                <div class="top-card-val" style="color: {renk};">{row_v['Öne Çıkan Tercih']}</div>
                <div class="top-card-mac">⚽ {row_v['Maç']} &nbsp;•&nbsp; Skor: <b>{row_v['Skor']}</b></div>
            </div>
            """, unsafe_allow_html=True)

    st.subheader("🧾 Otomatik Analiz Kombinasyonları")
    sol_kolon, orta_kombo, sag_pideci = st.columns([1, 1.15, 1.3])

    with sol_kolon:
        with st.container(border=True):
            st.markdown("#### 🛡️ İdeal Taraf (MS 1 / MS 2)")
            taraf_df = sonuc_df.copy()
            taraf_df['Max_Taraf'] = taraf_df[['MS1 %', 'MS2 %']].max(axis=1)
            for _, r in taraf_df.sort_values(by='Max_Taraf', ascending=False).head(7).iterrows():
                secim = f"MS 1 (%{r['MS1 %']})" if r['MS1 %'] >= r['MS2 %'] else f"MS 2 (%{r['MS2 %']})"
                oran_b = f" • <b>{r['Oran_1'] if r['MS1 %'] >= r['MS2 %'] else r['Oran_2']}</b>" if pd.notna(
                    r['Oran_1']) else ""
                st.markdown(
                    f"• **{r['Maç']}** <small style='color:#64748b;'>({r['Kisa_Tarih']})</small> → <span class='badge-ms'>{secim}</span>{oran_b}",
                    unsafe_allow_html=True)

    with orta_kombo:
        with st.container(border=True):
            st.markdown("#### ⚡ Kombo & +6 Gol Adayları")
            k_tab_tum, k_tab_ozel = st.tabs(["🌍 Tüm Bülten", "➕ Diğer Ligler & Özel"])

            with k_tab_tum:
                kombo_df = sonuc_df.copy()
                kombo_df['Max_Kombo'] = kombo_df[['MS1+2.5Üst %', 'MS2+2.5Üst %', 'KG+2.5Üst %']].max(axis=1)
                for _, r in kombo_df.sort_values(by='Max_Kombo', ascending=False).head(4).iterrows():
                    en_iyi_k = max(
                        [('MS1 & 2.5 ÜST', r['MS1+2.5Üst %']), ('MS2 & 2.5 ÜST', r['MS2+2.5Üst %']),
                         ('KG & 2.5 ÜST', r['KG+2.5Üst %'])],
                        key=lambda x: x[1]
                    )
                    st.markdown(
                        f"• **{r['Maç']}** <small style='color:#64748b;'>({r['Kisa_Tarih']})</small> → <span class='badge-kombo'>{en_iyi_k[0]} (%{en_iyi_k[1]})</span>",
                        unsafe_allow_html=True)
                st.markdown("---")
                st.markdown("**🚀 En Yüksek +6 Gol Adayları**")
                for _, r in sonuc_df.sort_values(by='+6 Gol %', ascending=False).head(2).iterrows():
                    st.markdown(
                        f"• **{r['Maç']}** <small style='color:#64748b;'>({r['Kisa_Tarih']})</small> → <span class='badge-gol'>+6 Gol: %{r['+6 Gol %']}</span>",
                        unsafe_allow_html=True)

            with k_tab_ozel:
                ozel_df = sonuc_df[sonuc_df['Ozel_Mi'] == True].copy()
                if ozel_df.empty:
                    st.info("Henüz diğer liglerden bülten veya özel maç eklemediniz.")
                else:
                    ozel_df['Max_K'] = ozel_df[['MS1+2.5Üst %', 'MS2+2.5Üst %', 'KG+2.5Üst %']].max(axis=1)
                    for _, r in ozel_df.sort_values(by='Max_K', ascending=False).head(6).iterrows():
                        en_iyi_k = max(
                            [('MS1+2.5Üst', r['MS1+2.5Üst %']), ('MS2+2.5Üst', r['MS2+2.5Üst %']),
                             ('KG+2.5Üst', r['KG+2.5Üst %']), ('KG+2.5Alt', r['KG+2.5Alt %'])],
                            key=lambda x: x[1]
                        )
                        st.markdown(
                            f"• **{r['Maç']}** <small style='color:#64748b;'>({r['Kisa_Tarih']})</small><br><span class='badge-kombo'>{en_iyi_k[0]} (%{en_iyi_k[1]})</span> &nbsp; <span class='badge-gol'>+6: %{r['+6 Gol %']}</span>",
                            unsafe_allow_html=True)

    with sag_pideci:
        with st.container(border=True):
            p_baslik, p_ayar = st.columns([2, 1])
            with p_baslik:
                st.markdown("#### 🔥 Tam Pideci Kombinesi")
            with p_ayar:
                pideci_adet = st.slider("Maç Sayısı:", 8, 20, 14, label_visibility="collapsed")

            havuz = sonuc_df.sort_values(by='Guven', ascending=False).head(pideci_adet)
            toplam_oran = 1.0
            oran_sayaci = 0

            for idx_p, (_, r) in enumerate(havuz.iterrows(), 1):
                if r['MS1 %'] >= 58:
                    tercih = f"MS 1 (%{r['MS1 %']})"
                    rozet_sinif = "badge-ms"
                    m_oran = r['Oran_1']
                elif r['MS2 %'] >= 55:
                    tercih = f"MS 2 (%{r['MS2 %']})"
                    rozet_sinif = "badge-ms"
                    m_oran = r['Oran_2']
                elif r['2.5 Üst %'] >= 62:
                    tercih = f"2.5 ÜST (%{r['2.5 Üst %']})"
                    rozet_sinif = "badge-gol"
                    m_oran = r['Oran_Ust']
                else:
                    tercih = f"İY 0.5 ÜST (%{r['İY 0.5 Üst %']})"
                    rozet_sinif = "badge-kombo"
                    m_oran = np.nan

                oran_txt = ""
                if pd.notna(m_oran) and m_oran > 1:
                    toplam_oran *= m_oran
                    oran_sayaci += 1
                    oran_txt = f" • <b>{m_oran}</b>"

                st.markdown(
                    f"**{idx_p}.** {r['Maç']} <small style='color:#64748b;'>({r['Kisa_Tarih']})</small> → <span class='{rozet_sinif}'>{tercih}</span>{oran_txt}",
                    unsafe_allow_html=True)

            if oran_sayaci > 0:
                st.info(f"🧾 **{len(havuz)} Maç** | Oranı belli olan {oran_sayaci} maçın oranı: **{toplam_oran:.2f}**")
    st.divider()

    gun_sirasi = ['Pazartesi', 'Salı', 'Çarşamba', 'Perşembe', 'Cuma', 'Cumartesi', 'Pazar', 'Özel Seçim', 'Diğer']
    mevcut_gunler = [g for g in gun_sirasi if g in sonuc_df['Gün'].unique()]
    secili_gun = st.radio("📅 Gün Seçin:", ["Tüm Günler"] + mevcut_gunler, horizontal=True)

    f1, f2, f3, f4, f5 = st.columns([2, 1.3, 1.3, 1.3, 1])
    with f1:
        secili_ligler = st.multiselect("Lig Filtrele:", sorted(sonuc_df['Lig'].unique()), placeholder="Tüm ligler...")
    with f2:
        min_guven = st.slider("Minimum Güven (%):", 0, 85, 0)
    with f3:
        st.write("")
        st.write("")
        sadece_ozel = st.checkbox("➕ Sadece Diğer Ligler & Özel", value=False)
    with f4:
        st.write("")
        st.write("")
        mobil_mod = st.checkbox("📱 Mobil Özet Tablo", value=False)
    with f5:
        st.write("")
        buffer = io.BytesIO()
        tam_sutunlar = ['Tarih', 'Gün', 'Saat', 'Lig', 'Maç', 'MS1 %', 'MSX %', 'MS2 %', 'İY 0.5 Üst %', '2.5 Üst %', 'KG Var %', 'MS1+2.5Üst %', 'MS2+2.5Üst %', 'KG+2.5Üst %', 'KG+2.5Alt %', '+6 Gol %', 'Skor', 'Öne Çıkan Tercih']
        sonuc_df[tam_sutunlar].to_excel(buffer, index=False)
        st.download_button("📥 Excel İndir", data=buffer.getvalue(), file_name="bulten_analizi.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

    filtrelenmis = sonuc_df[sonuc_df['Guven'] >= min_guven]
    if secili_gun != "Tüm Günler":
        filtrelenmis = filtrelenmis[filtrelenmis['Gün'] == secili_gun]
    if secili_ligler:
        filtrelenmis = filtrelenmis[filtrelenmis['Lig'].isin(secili_ligler)]
    if sadece_ozel:
        filtrelenmis = filtrelenmis[filtrelenmis['Ozel_Mi'] == True]

    aktif_sutunlar = ['Maç', 'Skor', 'Öne Çıkan Tercih', 'KG+2.5Üst %', '+6 Gol %'] if mobil_mod else tam_sutunlar

    st.dataframe(
        filtrelenmis[aktif_sutunlar],
        use_container_width=True,
        hide_index=True,
        column_config={
            "MS1 %": st.column_config.ProgressColumn("MS 1 %", format="%.1f%%", min_value=0, max_value=100),
            "MSX %": st.column_config.ProgressColumn("MS X %", format="%.1f%%", min_value=0, max_value=100),
            "MS2 %": st.column_config.ProgressColumn("MS 2 %", format="%.1f%%", min_value=0, max_value=100),
            "İY 0.5 Üst %": st.column_config.ProgressColumn("İY 0.5 Üst", format="%.1f%%", min_value=0, max_value=100),
            "2.5 Üst %": st.column_config.ProgressColumn("2.5 Üst", format="%.1f%%", min_value=0, max_value=100),
            "KG Var %": st.column_config.ProgressColumn("KG Var", format="%.1f%%", min_value=0, max_value=100),
        }
    )

    st.divider()

    st.subheader("🔍 Maç Detay İncelemesi")
    mac_listesi = [f"{r['Maç']}  ({r['Lig']})" for _, r in sonuc_df.iterrows()]
    secilen_mac_str = st.selectbox("İncelemek istediğiniz maçı seçin:", mac_listesi, label_visibility="collapsed")
    m = sonuc_df.iloc[mac_listesi.index(secilen_mac_str)]
    ev, dep = m['Ev Sahibi'], m['Deplasman']

    t_ozet, t_kombo, t_form, t_h2h = st.tabs(["📊 Güç & xG Özeti", "⚡ Kombo & +6 Gol İhtimalleri", "📅 Son 6 Maç", "⚔️ H2H Geçmişi"])

    with t_ozet:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Elo Güç Puanı", m['Elo Güç'], "Ev - Deplasman")
        k2.metric("Beklenen Gol (xG)", f"{m['B_Ev']} - {m['B_Dep']}", f"Tahmini Skor: {m['Skor']}")
        k3.metric("Son 5 Maç Formu", m['Form (Ev | Dep)'], "G: Galibiyet, B: Beraberlik")
        k4.metric("Maç Korner Ort.", f"{m['Korner_Ort']} Korner" if pd.notna(m['Korner_Ort']) else "Veri Yok", "Ana Lig İstatistiği")

    with t_kombo:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("MS 1 & 2.5 Üst", f"%{m['MS1+2.5Üst %']}")
        c2.metric("MS 2 & 2.5 Üst", f"%{m['MS2+2.5Üst %']}")
        c3.metric("KG Var & 2.5 Üst", f"%{m['KG+2.5Üst %']}")
        c4.metric("KG Var & 2.5 Alt (1-1)", f"%{m['KG+2.5Alt %']}")
        c5.metric("+6 Gol (5.5 Üst)", f"%{m['+6 Gol %']}")

    with t_form:
        col_sol, col_sag = st.columns(2)
        with col_sol:
            st.markdown(f"**🏠 {ev}**")
            ev_son = df[(df['Ev_Sahibi'] == ev) | (df['Deplasman'] == ev)].tail(6).iloc[::-1]
            st.dataframe(ev_son[['Tarih', 'Ev_Sahibi', 'Deplasman', 'Ev_Gol', 'Dep_Gol']], use_container_width=True, hide_index=True)
        with col_sag:
            st.markdown(f"**✈️ {dep}**")
            dep_son = df[(df['Ev_Sahibi'] == dep) | (df['Deplasman'] == dep)].tail(6).iloc[::-1]
            st.dataframe(dep_son[['Tarih', 'Ev_Sahibi', 'Deplasman', 'Ev_Gol', 'Dep_Gol']], use_container_width=True, hide_index=True)

    with t_h2h:
        h2h = df[((df['Ev_Sahibi'] == ev) & (df['Deplasman'] == dep)) | ((df['Ev_Sahibi'] == dep) & (df['Deplasman'] == ev))].iloc[::-1]
        if not h2h.empty:
            st.dataframe(h2h[['Tarih', 'Lig_Tam', 'Ev_Sahibi', 'Deplasman', 'Ev_Gol', 'Dep_Gol']], use_container_width=True, hide_index=True)
        else:
            st.info("Bu iki takım arasında geçmiş veri tabanında karşılaşma bulunamadı.")
else:
    st.info("👆 Yukarıdaki sekmelerden haftalık fikstür dosyanızı yükleyin veya dünya liglerinden tekil maç ekleyerek analizi başlatın.")
