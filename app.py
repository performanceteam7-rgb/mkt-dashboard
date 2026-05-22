"""마케팅 캠페인 대시보드 — 4탭 드릴다운 구조."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ── 경로·상수 ────────────────────────────────────────────────────────
_BASE = Path(__file__).parent
CH_DIR = _BASE / "data" / "channel"
AF_DIR = _BASE / "data" / "appsflyer"

CHANNEL_MAP = {
    "googleadwords_int": "구글",
    "Facebook Ads": "메타",
    "naver_search": "네이버",
}
JOIN_KEYS     = ["일", "채널", "캠페인", "그룹", "소재"]
SHARED_COLS   = ["클릭", "회원가입", "구매", "구매매출"]
CH_COLORS     = {"구글": "#4A90D9", "메타": "#7B5EA7", "네이버": "#27AE60"}
CH_ICONS      = {"구글": "🔵", "메타": "🟣", "네이버": "🟢"}


# ── 데이터 로드 ──────────────────────────────────────────────────────

def _read_file(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    pq = path.with_suffix(".parquet")
    if pq.exists() and pq.stat().st_mtime >= path.stat().st_mtime:
        return pd.read_parquet(pq)
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            df = pd.read_csv(path, encoding=enc)
            try:
                df.to_parquet(pq, index=False)  # 자동 parquet 캐시
            except Exception:
                pass
            return df
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"인코딩 판별 실패: {path}")


def _dedupe(paths: list[Path]) -> list[Path]:
    seen: dict[str, Path] = {}
    for p in paths:
        stem = re.sub(r"\s*\(\d+\)$", "", p.stem)
        if stem not in seen or p.stat().st_mtime > seen[stem].stat().st_mtime:
            seen[stem] = p
    return sorted(seen.values())


def _scan_key(directory: Path, pattern: str) -> tuple:
    found = []
    for p in sorted(directory.glob(pattern)):
        target = p.with_suffix(".parquet") if p.suffix == ".csv" and p.with_suffix(".parquet").exists() else p
        found.append((str(target), target.stat().st_mtime))
    return tuple(found)


@st.cache_data(show_spinner=False)
def _load_concat(directory: Path, pattern: str, cache_key: tuple) -> pd.DataFrame:
    paths = _dedupe(list(directory.glob(pattern)))
    if not paths:
        return pd.DataFrame()
    frames = [_read_file(p).assign(_src=p.name) for p in paths]
    return pd.concat(frames, ignore_index=True)


def _best_pattern(directory: Path) -> str:
    if any(directory.glob("*.csv")):
        return "*.csv"
    return "*.parquet"


def load_channel() -> pd.DataFrame:
    pat = _best_pattern(CH_DIR)
    return _load_concat(CH_DIR, pat, _scan_key(CH_DIR, pat))


def load_appsflyer() -> pd.DataFrame:
    pat = _best_pattern(AF_DIR)
    df = _load_concat(AF_DIR, pat, _scan_key(AF_DIR, pat))
    if not df.empty:
        df["채널"] = df["미디어소스"].map(CHANNEL_MAP).fillna(df["미디어소스"])
    return df


def join_data(ch: pd.DataFrame, af: pd.DataFrame) -> pd.DataFrame:
    ch = ch.copy()
    ch["일"] = pd.to_datetime(ch["일"])
    for col in ["노출", "클릭", "비용", "회원가입", "구매", "구매매출"]:
        if col in ch.columns:
            ch[col] = pd.to_numeric(ch[col], errors="coerce")
    if af.empty:
        return ch
    af = af.copy()
    af["일"] = pd.to_datetime(af["일"])
    for col in SHARED_COLS:
        if col in af.columns:
            af[col] = pd.to_numeric(af[col], errors="coerce")
    return ch.merge(af[JOIN_KEYS + SHARED_COLS], on=JOIN_KEYS, how="left", suffixes=("_ch", "_af"))


# ── KPI 헬퍼 ────────────────────────────────────────────────────────

def _clk(df): return "클릭_ch" if "클릭_ch" in df.columns else "클릭"
def _pur(df): return "구매_ch" if "구매_ch" in df.columns else "구매"
def _rev(df): return "구매매출_ch" if "구매매출_ch" in df.columns else "구매매출"


def kpi_of(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    cost = df["비용"].sum()
    imp  = df["노출"].sum()
    clk  = df[_clk(df)].sum()
    pur  = df[_pur(df)].sum()
    rev  = df[_rev(df)].sum()
    return {
        "비용": cost, "노출": imp, "클릭": clk, "구매": pur, "매출": rev,
        "CTR":  clk / imp  if imp  else np.nan,
        "CVR":  pur / clk  if clk  else np.nan,
        "ROAS": rev / cost if cost else np.nan,
        "CPC":  cost / clk if clk  else np.nan,
        "CPA":  cost / pur if pur  else np.nan,
    }


def camp_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("캠페인", as_index=False).agg(
        비용=("비용", "sum"), 노출=("노출", "sum"),
        클릭=(_clk(df), "sum"), 구매=(_pur(df), "sum"), 매출=(_rev(df), "sum"),
    )
    g["ROAS"] = g["매출"] / g["비용"].replace(0, np.nan)
    g["CVR"]  = g["구매"] / g["클릭"].replace(0, np.nan)
    g["CPA"]  = g["비용"] / g["구매"].replace(0, np.nan)
    g["CTR"]  = g["클릭"] / g["노출"].replace(0, np.nan)
    g["CPC"]  = g["비용"] / g["클릭"].replace(0, np.nan)
    return g


def anomalies(df: pd.DataFrame, thresh: float) -> list[dict]:
    dates = sorted(df["일"].dt.date.unique())
    if len(dates) < 2:
        return []
    d1, d0 = dates[-1], dates[-2]
    def _day(d):
        g = df[df["일"].dt.date == d].groupby("캠페인", as_index=False).agg(
            비용=("비용","sum"), 클릭=(_clk(df),"sum"),
            구매=(_pur(df),"sum"), 매출=(_rev(df),"sum"),
        )
        g["CPC"]  = g["비용"] / g["클릭"].replace(0, np.nan)
        g["ROAS"] = g["매출"] / g["비용"].replace(0, np.nan)
        g["CVR"]  = g["구매"] / g["클릭"].replace(0, np.nan)
        return g.set_index("캠페인")
    now, prev = _day(d1), _day(d0)
    alerts = []
    for camp in now.index.intersection(prev.index):
        for metric, good_up in [("CPC", False), ("ROAS", True), ("CVR", True)]:
            vn, vp = now.at[camp, metric], prev.at[camp, metric]
            if pd.isna(vn) or pd.isna(vp) or vp == 0:
                continue
            pct = (vn - vp) / abs(vp)
            if abs(pct) < thresh:
                continue
            is_bad = (pct > 0) != good_up
            alerts.append({"캠페인": camp, "지표": metric,
                            "전일": vp, "당일": vn, "변화율": pct, "bad": is_bad})
    return alerts


# ── 포맷 ────────────────────────────────────────────────────────────

def _m(v):  return "—" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"₩{int(v):,}"
def _mc(v):  # compact: M/K 단위
    if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
    if abs(v) >= 1_000_000: return f"₩{v/1_000_000:.1f}M"
    if abs(v) >= 1_000:     return f"₩{v/1_000:.0f}K"
    return f"₩{int(v):,}"
def _n(v):  return "—" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{int(v):,}"
def _p(v):  return "—" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v*100:.2f}%"
def _x(v):  return "—" if (v is None or (isinstance(v, float) and np.isnan(v))) else f"{v:.2f}x"

def _delta_str(v_now, v_prev, good_up: bool = True):
    """전일 대비 % 변화율 문자열. st.metric delta 용."""
    if v_prev is None or v_now is None:
        return None
    try:
        if np.isnan(v_prev) or np.isnan(v_now) or v_prev == 0:
            return None
        pct = (v_now - v_prev) / abs(v_prev) * 100
        arrow = "▲" if pct > 0 else "▼"
        return f"{arrow}{abs(pct):.0f}%"
    except Exception:
        return None


# ════════════════════════════════════════════════════════════════════
# 앱 시작
# ════════════════════════════════════════════════════════════════════

st.set_page_config(page_title="마케팅 대시보드", layout="wide", page_icon="📊")
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #F8F9FA; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
div[data-testid="metric-container"] > div { font-size: 13px; }
</style>
""", unsafe_allow_html=True)

st.title("📊 마케팅 대시보드")

ch_raw = load_channel()
af_raw = load_appsflyer()

if ch_raw.empty:
    st.error(f"채널 데이터 없음 — `{CH_DIR}\\*_channel.csv` 를 확인하세요.")
    st.stop()

joined = join_data(ch_raw, af_raw)

# ── 사이드바 ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("필터")
    dmin, dmax = joined["일"].min(), joined["일"].max()
    dr = st.date_input("날짜 범위", value=(dmin.date(), dmax.date()),
                       min_value=dmin.date(), max_value=dmax.date())
    d_from, d_to = (dr if isinstance(dr, tuple) and len(dr) == 2
                    else (dr[0], dr[0]) if isinstance(dr, tuple) else (dr, dr))

    all_ch = sorted(joined["채널"].dropna().unique())
    sel_ch = st.multiselect("채널", all_ch, default=all_ch)

    all_camp = sorted(joined[joined["채널"].isin(sel_ch)]["캠페인"].dropna().unique())
    sel_camp = st.multiselect("캠페인", all_camp, default=all_camp)

    cre_q = st.text_input("소재 검색", "")

    st.divider()
    anomaly_pct = st.slider("이상 감지 임계값", 10, 80, 30, 5,
                            format="%d%%", help="전일 대비 변화율이 이 값 초과 시 알림")

    st.divider()
    ch_cnt = len(_dedupe(list(CH_DIR.glob("*.csv"))))
    af_cnt = len(_dedupe(list(AF_DIR.glob("*.csv"))))
    st.caption(f"📂 채널 {ch_cnt}개 · AF {af_cnt}개")
    st.caption(f"스캔: {datetime.now().strftime('%H:%M:%S')}")
    if st.button("🔄 새로고침", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# ── 필터 적용 ────────────────────────────────────────────────────────
mask = (
    (joined["일"].dt.date >= d_from) & (joined["일"].dt.date <= d_to)
    & joined["채널"].isin(sel_ch) & joined["캠페인"].isin(sel_camp)
)
if cre_q:
    mask &= joined["소재"].fillna("").str.contains(cre_q, case=False)
flt = joined[mask].copy()

if flt.empty:
    st.warning("필터 조건에 맞는 데이터가 없어요.")
    st.stop()

CLICK = _clk(flt)
PUR   = _pur(flt)
REV   = _rev(flt)

# ════════════════════════════════════════════════════════════════════
# 탭
# ════════════════════════════════════════════════════════════════════
tab_home, tab_trend, tab_drill, tab_raw = st.tabs(
    ["🏠 오늘 현황", "📈 추이", "🔍 드릴다운", "📋 원천 데이터"]
)


# ────────────────────────────────────────────────────────────────────
# 🏠 오늘 현황
# ────────────────────────────────────────────────────────────────────
with tab_home:
    dates_desc = sorted(flt["일"].dt.date.unique(), reverse=True)
    today_d    = dates_desc[0] if dates_desc else None
    prev_d     = dates_desc[1] if len(dates_desc) >= 2 else None

    # ── 이상 감지 ──────────────────────────────────────────────────
    alerts = anomalies(flt, anomaly_pct / 100)
    bad    = [a for a in alerts if a["bad"]]
    good   = [a for a in alerts if not a["bad"]]

    if not alerts:
        if len(dates_desc) < 2:
            st.info("이상 감지: 비교할 날짜가 2일 이상 필요해요.")
        else:
            st.success(f"✅ 이상 없음 — 모든 캠페인이 전일 대비 ±{anomaly_pct}% 이내 정상 범위")
    else:
        if bad:
            lines = "　".join(
                f"**{a['캠페인']}** {a['지표']} "
                f"{'▲' if a['변화율']>0 else '▼'}{abs(a['변화율'])*100:.0f}%"
                for a in bad[:5]
            )
            st.error(f"⚠️ 주의 {len(bad)}건 — {lines}")
        if good:
            lines = "　".join(
                f"**{a['캠페인']}** {a['지표']} "
                f"{'▲' if a['변화율']>0 else '▼'}{abs(a['변화율'])*100:.0f}%"
                for a in good[:3]
            )
            st.success(f"🟢 급상승 {len(good)}건 — {lines}")

    st.divider()

    # ── 채널별 카드 ────────────────────────────────────────────────
    date_label = today_d.strftime("%Y-%m-%d") if today_d else "—"
    st.subheader(f"채널별 성과 ({date_label} 기준)")

    ch_cols = st.columns(max(len(sel_ch), 1))
    for i, ch in enumerate(sorted(sel_ch)):
        today_df = flt[(flt["일"].dt.date == today_d) & (flt["채널"] == ch)] if today_d else pd.DataFrame()
        prev_df  = flt[(flt["일"].dt.date == prev_d)  & (flt["채널"] == ch)] if prev_d  else pd.DataFrame()
        kt = kpi_of(today_df)
        kp = kpi_of(prev_df)

        def _d(key, good_up=True, _kt=kt, _kp=kp):
            return _delta_str(_kt.get(key), _kp.get(key), good_up)

        icon = CH_ICONS.get(ch, "⚪")
        ch_type = "외부" if ch in ("구글", "메타") else "자체"

        def _dh(key, good_up, _kt=kt, _kp=kp):
            v, p = _kt.get(key), _kp.get(key)
            if not p or not v: return ""
            try:
                if np.isnan(p) or np.isnan(v) or p == 0: return ""
                pct = (v - p) / abs(p) * 100
                arrow = "▲" if pct > 0 else "▼"
                color = "#27AE60" if (pct > 0) == good_up else "#E74C3C"
                return (f'<span style="font-size:11px;color:{color};'
                        f'margin-left:4px">{arrow}{abs(pct):.0f}%</span>')
            except Exception:
                return ""

        with ch_cols[i]:
            st.markdown(
                f'<div style="background:white;border-radius:12px;padding:16px;'
                f'border:1px solid #E5E7EB;border-top:4px solid {CH_COLORS.get(ch,"#888")}">'
                f'<div style="font-weight:700;font-size:14px;margin-bottom:12px">'
                f'{icon} {ch} <span style="font-size:11px;background:#f0f0f0;'
                f'padding:2px 8px;border-radius:10px;color:#666;font-weight:400">{ch_type}</span></div>'
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:10px">'
                f'<div><div style="font-size:11px;color:#9CA3AF">비용</div>'
                f'<div style="font-size:17px;font-weight:700">{_mc(kt.get("비용"))}{_dh("비용",False)}</div></div>'
                f'<div><div style="font-size:11px;color:#9CA3AF">ROAS</div>'
                f'<div style="font-size:17px;font-weight:700">{_x(kt.get("ROAS"))}{_dh("ROAS",True)}</div></div>'
                f'<div><div style="font-size:11px;color:#9CA3AF">구매</div>'
                f'<div style="font-size:17px;font-weight:700">{_n(kt.get("구매"))}{_dh("구매",True)}</div></div>'
                f'<div><div style="font-size:11px;color:#9CA3AF">CPA</div>'
                f'<div style="font-size:17px;font-weight:700">{_mc(kt.get("CPA"))}{_dh("CPA",False)}</div></div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # ── 전체 KPI ───────────────────────────────────────────────────
    st.subheader("전체 합산")
    kpi = kpi_of(flt)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("총 비용",  _mc(kpi.get("비용")))
    k2.metric("총 매출",  _mc(kpi.get("매출")))
    k3.metric("ROAS",     _x(kpi.get("ROAS")))
    k4.metric("총 구매",  _n(kpi.get("구매")))
    k5.metric("CPA",      _mc(kpi.get("CPA")))


# ────────────────────────────────────────────────────────────────────
# 📈 추이
# ────────────────────────────────────────────────────────────────────
with tab_trend:
    trend_kpi = st.selectbox("지표 선택", ["ROAS", "매출", "비용", "구매", "CVR", "CPC"], key="t_kpi")

    daily = (
        flt.groupby(["일", "캠페인"], as_index=False)
        .agg(비용=("비용","sum"), 노출=("노출","sum"),
             클릭=(CLICK,"sum"), 구매=(PUR,"sum"), 매출=(REV,"sum"))
    )
    daily["ROAS"] = daily["매출"] / daily["비용"].replace(0, np.nan)
    daily["CVR"]  = daily["구매"] / daily["클릭"].replace(0, np.nan)
    daily["CPC"]  = daily["비용"] / daily["클릭"].replace(0, np.nan)

    fig = px.line(
        daily, x="일", y=trend_kpi, color="캠페인", markers=True,
        title=f"캠페인별 일별 {trend_kpi}",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(
        height=420, hovermode="x unified",
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(t=44, b=60),
        legend=dict(orientation="h", y=-0.28, title=""),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#F0F0F0", zeroline=False)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("최근 3일 캠페인별 CPC · ROAS")

    r3_dates = sorted(flt["일"].dt.date.unique(), reverse=True)[:3]
    r3 = (
        flt[flt["일"].dt.date.isin(r3_dates)]
        .groupby(["일","캠페인"], as_index=False)
        .agg(비용=("비용","sum"), 클릭=(CLICK,"sum"), 매출=(REV,"sum"))
    )
    r3["CPC"]    = r3["비용"] / r3["클릭"].replace(0, np.nan)
    r3["ROAS"]   = r3["매출"] / r3["비용"].replace(0, np.nan)
    r3["일_str"] = r3["일"].astype(str)
    multi        = len(r3_dates) > 1

    col_a, col_b = st.columns(2)
    for col, m, asc, ttl, fmt_fn in [
        (col_a, "CPC",  True,  "CPC (낮을수록 좋음)",  lambda v: f"₩{int(v):,}"),
        (col_b, "ROAS", False, "ROAS (높을수록 좋음)", lambda v: f"{v:.1f}x"),
    ]:
        s = r3.sort_values(m, ascending=asc)
        fig2 = px.bar(
            s, x=m, y="캠페인", orientation="h",
            color="일_str" if multi else None,
            barmode="group" if multi else "relative",
            text=s[m].apply(fmt_fn),
            title=f"캠페인별 {ttl}",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig2.update_traces(textposition="outside")
        fig2.update_layout(
            height=max(300, 42 * r3["캠페인"].nunique()),
            showlegend=multi, xaxis_title="", yaxis_title="",
            margin=dict(r=70, t=44),
            paper_bgcolor="white", plot_bgcolor="white",
            legend=dict(title="날짜", orientation="h", y=-0.22),
        )
        fig2.update_xaxes(showgrid=False)
        col.plotly_chart(fig2, use_container_width=True)


# ────────────────────────────────────────────────────────────────────
# 🔍 드릴다운
# ────────────────────────────────────────────────────────────────────
with tab_drill:
    drill_ch = st.radio("채널", ["전체"] + sorted(sel_ch), horizontal=True, key="dr_ch")
    df_d = flt if drill_ch == "전체" else flt[flt["채널"] == drill_ch]

    # 캠페인 순위 ──────────────────────────────────────────────────
    rank_by  = st.radio("순위 기준", ["ROAS", "매출", "CVR", "CPA"], horizontal=True, key="dr_rank")
    rank_asc = rank_by == "CPA"
    ct       = camp_table(df_d).sort_values(rank_by, ascending=rank_asc)

    def _rfmt(col, v):
        if pd.isna(v): return "—"
        if col == "ROAS": return f"{v:.2f}x"
        if col in ("CVR","CTR"): return f"{v*100:.2f}%"
        return f"₩{int(v):,}"

    ct["_lbl"] = ct[rank_by].apply(lambda v: _rfmt(rank_by, v))

    fig_c = px.bar(
        ct, x=rank_by, y="캠페인", orientation="h",
        color=rank_by,
        color_continuous_scale="RdYlGn" if not rank_asc else "RdYlGn_r",
        text="_lbl", title=f"캠페인별 {rank_by} 순위",
    )
    fig_c.update_traces(textposition="outside")
    fig_c.update_layout(
        height=max(300, 44 * len(ct)),
        coloraxis_showscale=False, xaxis_title="", yaxis_title="",
        margin=dict(l=0, r=90, t=44, b=0),
        paper_bgcolor="white", plot_bgcolor="white",
    )
    fig_c.update_xaxes(showgrid=False)
    st.plotly_chart(fig_c, use_container_width=True)

    # KPI 테이블 (그라디언트)
    show_cols = ["캠페인","비용","매출","구매","ROAS","CVR","CPC","CPA"]
    styled = (
        ct[show_cols].style
        .background_gradient(subset=["ROAS","CVR"], cmap="RdYlGn")
        .background_gradient(subset=["CPA","CPC"], cmap="RdYlGn_r")
        .format({"비용":"₩{:,.0f}","매출":"₩{:,.0f}","구매":"{:,.0f}",
                 "ROAS":"{:.2f}x","CVR":"{:.2%}","CPC":"₩{:,.0f}","CPA":"₩{:,.0f}"})
        .hide(axis="index")
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.divider()

    # 소재 분석 ────────────────────────────────────────────────────
    st.subheader("소재 분석")
    camp_opts   = ["전체"] + sorted(df_d["캠페인"].dropna().unique())
    sel_camp_d  = st.selectbox("캠페인", camp_opts, key="dr_camp")
    df_cre      = df_d if sel_camp_d == "전체" else df_d[df_d["캠페인"] == sel_camp_d]

    c_sort  = st.selectbox("정렬 기준", ["ROAS","CVR","CTR","CPA","비용"], key="dr_csort")
    c_topn  = st.slider("Top N", 5, 50, 15, key="dr_topn")

    cre = (
        df_cre.groupby(["채널","캠페인","소재"], as_index=False)
        .agg(비용=("비용","sum"), 노출=("노출","sum"),
             클릭=(CLICK,"sum"), 구매=(PUR,"sum"), 매출=(REV,"sum"))
    )
    cre["CTR"]  = cre["클릭"] / cre["노출"].replace(0, np.nan)
    cre["CVR"]  = cre["구매"] / cre["클릭"].replace(0, np.nan)
    cre["ROAS"] = cre["매출"] / cre["비용"].replace(0, np.nan)
    cre["CPA"]  = cre["비용"] / cre["구매"].replace(0, np.nan)

    fig_s = px.scatter(
        cre, x="CTR", y="CVR", size="비용", color="채널",
        color_discrete_map=CH_COLORS,
        hover_data={"캠페인":True,"소재":True,"ROAS":":.2f","비용":":,.0f"},
        title="소재별 CTR vs CVR  (버블 크기 = 비용)",
        size_max=50,
    )
    fig_s.update_layout(
        height=460,
        xaxis_tickformat=".1%", yaxis_tickformat=".1%",
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(t=44, b=60),
        legend=dict(title="채널", orientation="h", y=-0.22),
    )
    fig_s.update_xaxes(showgrid=True, gridcolor="#F0F0F0", zeroline=False)
    fig_s.update_yaxes(showgrid=True, gridcolor="#F0F0F0", zeroline=False)
    st.plotly_chart(fig_s, use_container_width=True)

    st.markdown(f"**Top {c_topn} 소재** ({c_sort} 기준)")
    st.dataframe(
        cre.sort_values(c_sort, ascending=(c_sort == "CPA")).head(c_topn),
        use_container_width=True, hide_index=True,
    )


# ────────────────────────────────────────────────────────────────────
# 📋 원천 데이터
# ────────────────────────────────────────────────────────────────────
with tab_raw:
    st.caption(
        f"총 **{len(flt):,}** 행 · 채널 매체 LEFT JOIN AppsFlyer "
        f"(`_ch` = 매체 원본 · `_af` = AppsFlyer 집계)"
    )
    st.dataframe(flt, use_container_width=True, hide_index=True)
    st.download_button(
        "📥 CSV 다운로드 (필터 적용본)",
        data=flt.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"joined_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )
