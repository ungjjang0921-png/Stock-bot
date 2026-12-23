"""
펌핑 목적 워치리스트 + 통합점수 대시보드 생성기
════════════════════════════════════════════
1) 나스닥 저가 소형주 수집 (TradingView 스캐너) + 텔레그램 /add 관심종목
2) SEC 공시·재무 분석 → '주가를 띄워야 할 이유' 태그
     상장유지 · 현금조달 · 물량출회 · 병합 · 매집의심 · 소형유통
3) 차트 진입 조건 n/5 + 같은 종목군 과거 유사 사례로 예상 고점 배수 추산
4) 오늘 1분봉 신호 요약: 과매도 · 신저가 · 장중 반등 · 거래량 폭증 · 유동성/변동성 주의
5) docs/index.html (GitHub Pages) 생성 + 텔레그램 요약 전송

환경변수
  TELEGRAM_TOKEN  : 텔레그램 봇 토큰
  SEC_EMAIL       : SEC 접속용 연락 이메일 (SEC 규정상 필수)
  PAGES_URL       : 대시보드 주소 (텔레그램 링크용)
  ANTHROPIC_API_KEY (선택): 있으면 상위 종목에 AI 종합판단 추가 (유료)
"""

import html
import json
import logging
import math
import os
import pickle
import re
import shutil
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import predict as predmod
import report

# ═════════════════════ 설정 ═════════════════════
EXCHANGES = ["NASDAQ", "AMEX", "NYSE"]   # 나스닥 + NYSE American(소형주 많음) + NYSE (시총 상한으로 대형주 제외)
MIN_PRICE, MAX_PRICE = 0.01, 5.0
MAX_MCAP = 300e6                  # 시총 상한 (하한 없음 — 초소형주도 포함)
MIN_AVG_VOL = 100_000
MAX_UNIVERSE = 400                # 평균 거래량 상위
TODAY_TOP = 100                   # + 오늘 거래량 상위 (당일 급등주 포함용)
GAINER_TOP = 60                   # + 오늘 상승률 상위 (토스 급상승처럼 — 가격 상한 완화)
GAINER_MAX_PRICE = 20.0
GAINER_MAX_MCAP = 500e6
FORWARD_DAYS = 60
SURGE_REG = 0.20                  # 본장 급등 기준: 전일 종가 대비 고가 +20% 터치
SURGE_PRE = 0.10                  # 프리장 급등 기준: 전일 종가 대비 프리장 고가 +10% 터치
PRIOR_K = 20                      # 표본 적은 조건은 상위 조건 확률 쪽으로 보정
HIST_PERIOD = "5y"                # 본장 확률 학습 기간 (일봉)
PRE_PERIOD = "700d"               # 프리장 확률 학습 기간 (1시간봉 무료 한도 730일보다 살짝 짧게)
TOP_TELEGRAM = 10
SURGE_TOP = 8                     # 금일 급등 후보 개수
JB_TOP = 8                        # 종배 예상 개수
JB_HIT = 0.10                     # 종배 성공 기준: 다음날 고가 +10% 터치
AI_TOP = 25
AI_MODEL = "claude-sonnet-5-5"

TOKEN = os.getenv("TELEGRAM_TOKEN", "").strip()
SEC_EMAIL = os.getenv("SEC_EMAIL", "").strip()
PAGES_URL = os.getenv("PAGES_URL", "").strip()
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()          # 무료 (하루 1,000회)
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip()
GROQ_PREFER = ["gpt-oss-120b", "llama-4-maverick", "llama-3.3-70b", "70b", "gpt-oss-20b", "llama"]
AI_PER_RUN = 60                                            # 한 번 실행에 새로 쓰는 AI 판단 수 (무료 한도 보호)
ROOT = Path(__file__).parent
OUT = ROOT / "docs" / "index.html"
CACHE = ROOT / ".cache"            # 하루 한 번 받는 큰 데이터 (GitHub actions/cache 로 보관)
KST = ZoneInfo("Asia/Seoul")
ET = ZoneInfo("America/New_York")
# ═══════════════════════════════════════════════

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("watchlist")
http = requests.Session()
UA_WEB = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0 Safari/537.36"}


def num(x):
    try:
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except (TypeError, ValueError):
        return None


def rnd(v, d=4):
    v = num(v)
    return None if v is None else round(v, d)


def sig(v, n=5):
    """유효숫자 n자리 (저가주 소수점 보존)"""
    v = num(v)
    if v is None or v == 0:
        return v
    return round(v, max(0, n - 1 - int(math.floor(math.log10(abs(v))))))


# ───────────────── 1. 종목 수집 ─────────────────
REQ_COLS = ["description", "close", "change", "average_volume_10d_calc", "volume"]
OPT_COLS = ["market_cap_basic", "float_shares_outstanding", "bid", "ask",
            "premarket_change", "premarket_close", "premarket_volume",
            "postmarket_change", "postmarket_close", "postmarket_volume"]


def tv_scan(filters: list, sort: str, n: int, tickers: list[str] | None = None) -> list[dict]:
    for cols in (REQ_COLS + OPT_COLS, REQ_COLS):        # 선택 컬럼 오류 시 필수만으로 재시도
        body = {"markets": ["america"], "filter": filters, "columns": cols,
                "sort": {"sortBy": sort, "sortOrder": "desc"}, "range": [0, n]}
        if tickers:
            body["symbols"] = {"query": {"types": []}, "tickers": tickers}
        try:
            data = http.post("https://scanner.tradingview.com/america/scan", json=body,
                             headers=UA_WEB, timeout=30).json()
            if "data" not in data:
                raise ValueError(str(data)[:150])
            out = []
            for row in data["data"]:
                d = dict(zip(cols, row["d"]))
                out.append({"t": row["s"].split(":")[-1].replace(".", "-"), "name": d.get("description") or "",
                            "price": num(d.get("close")), "chg": num(d.get("change")),
                            "vol": num(d.get("volume")), "avgvol": num(d.get("average_volume_10d_calc")),
                            "mcap": num(d.get("market_cap_basic")), "float": num(d.get("float_shares_outstanding")),
                            "bid": num(d.get("bid")), "ask": num(d.get("ask")),
                            "pre_chg": num(d.get("premarket_change")), "pre_px": num(d.get("premarket_close")),
                            "pre_vol": num(d.get("premarket_volume")),
                            "post_chg": num(d.get("postmarket_change")), "post_px": num(d.get("postmarket_close")),
                            "post_vol": num(d.get("postmarket_volume"))})
            return out
        except Exception as e:
            log.warning("스캐너 실패 (%s): %s", "전체컬럼" if cols != REQ_COLS else "필수컬럼", e)
            time.sleep(2)
    return []


def ext_mode(now=None) -> tuple[str, str]:
    """지금 세션 → (모드, TradingView 정렬 컬럼). 프장 04~09:30 / 정규 09:30~16 / 애프터·데이장 16~04 (미국 동부)"""
    t = (now or datetime.now(ET)).time()
    if dtime(4, 0) <= t < dtime(9, 30):
        return "pre", "premarket_change"
    if dtime(9, 30) <= t < dtime(16, 0):
        return "reg", "change"
    return "night", "postmarket_change"


def ext_movers() -> dict:
    """프장·애프터(데이장 대비) 급등 종목 — 소형주(주가 $20·시총 $5억 이하)"""
    mode, col = ext_mode()
    if mode == "reg":
        return {"mode": mode, "rows": []}
    vcol = "premarket_volume" if mode == "pre" else "postmarket_volume"
    f = [{"left": "exchange", "operation": "in_range", "right": EXCHANGES},
         {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
         {"left": "close", "operation": "in_range", "right": [MIN_PRICE, GAINER_MAX_PRICE]},
         {"left": vcol, "operation": "greater", "right": 30_000}]
    rows = [r for r in tv_scan(f, col, 50) if (r["mcap"] is None or r["mcap"] <= GAINER_MAX_MCAP)]
    return {"mode": mode, "rows": rows}


def watch_tickers() -> list[str]:
    try:
        return json.loads((ROOT / "state.json").read_text(encoding="utf-8")).get("tickers", [])
    except Exception:
        return []


def universe() -> list[dict]:
    base = [{"left": "exchange", "operation": "in_range", "right": EXCHANGES},
            {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
            {"left": "close", "operation": "in_range", "right": [MIN_PRICE, MAX_PRICE]},
            {"left": "average_volume_10d_calc", "operation": "greater", "right": MIN_AVG_VOL}]
    rows = tv_scan(base, "average_volume_10d_calc", MAX_UNIVERSE) + tv_scan(base, "volume", TODAY_TOP)
    rows = [r for r in rows if r["mcap"] is None or r["mcap"] <= MAX_MCAP]
    # 오늘 급등주: 프리장·본장 상승률 상위 (주가 $20·시총 $5억까지 — 급등으로 커진 소형주도 포함)
    gbase = [{"left": "exchange", "operation": "in_range", "right": EXCHANGES},
             {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
             {"left": "close", "operation": "in_range", "right": [MIN_PRICE, GAINER_MAX_PRICE]},
             {"left": "volume", "operation": "greater", "right": 300_000}]
    mode, sess_chg = ext_mode()
    if mode != "reg":                    # 프장·애프터엔 그 시간대 거래량으로 거름 (정규장 거래량 적은 신규·소형주도 잡게)
        gbase[-1] = {"left": "premarket_volume" if mode == "pre" else "postmarket_volume",
                     "operation": "greater", "right": 30_000}
    gain = tv_scan(gbase, sess_chg, GAINER_TOP) or tv_scan(gbase, "change", GAINER_TOP)
    if mode != "reg":                    # 오늘 본장 상승률 상위도 같이 (프장 땐 전날, 애프터 땐 오늘 본장)
        gain += tv_scan(gbase[:3] + [{"left": "volume", "operation": "greater", "right": 300_000}], "change", 30)
    rows += [r for r in gain if r["mcap"] is None or r["mcap"] <= GAINER_MAX_MCAP]
    watch = watch_tickers()
    if watch:   # 텔레그램 관심종목은 조건과 무관하게 포함
        sym = [f"{ex}:{t.replace('-', '.')}" for t in watch for ex in ("NASDAQ", "NYSE", "AMEX")]
        for r in tv_scan([], "volume", len(sym), tickers=sym):
            r["watch"] = True
            rows.insert(0, r)
    seen, out = set(), []
    for r in rows:
        if r["t"] not in seen:
            seen.add(r["t"])
            out.append(r)
    log.info("대상 종목 %d개 (관심종목 %d)", len(out), sum(1 for r in out if r.get("watch")))
    return out


DORMANT_TOP = 300                 # 🧲 거래 거의 없는 초소형주 (평소 거래량 5천~10만주) — 바닥매집 엔진만 봄
DORMANT: dict = {}


def dormant(skip: set) -> dict:
    """평소엔 잠잠한 초소형주 (주가 $0.05~5 · 시총 $5천만 이하 · 10일 평균 거래량 5천~10만주)"""
    f = [{"left": "exchange", "operation": "in_range", "right": EXCHANGES},
         {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
         {"left": "close", "operation": "in_range", "right": [0.05, MAX_PRICE]},
         {"left": "average_volume_10d_calc", "operation": "in_range", "right": [5_000, MIN_AVG_VOL]},
         {"left": "market_cap_basic", "operation": "less", "right": 50e6}]
    rows = tv_scan(f, "average_volume_10d_calc", DORMANT_TOP)
    return {r["t"]: r for r in rows if r["t"] not in skip}


def fresh_filings(tickers, ciks: dict, today: date) -> dict:
    """최근 2일 안 새 공시 (재료 가능성) — 호재·중립 공시는 가산, 증자 서류는 감점"""
    c = cache_load("secf")
    out = {}
    for t in tickers:
        cik = ciks.get(t)
        if not cik:
            continue
        if cik not in c:
            try:
                c[cik] = filings(cik)[:20]
            except Exception:
                c[cik] = []
        news = []
        for f_ in c[cik]:
            if days_ago(f_["date"], today) > 2:
                continue
            form = f_["form"]
            if form in ("424B5", "424B4", "424B3", "S-1", "S-1/A", "F-1", "S-3", "F-3", "EFFECT"):
                news.append({"side": "dil", "form": form, "date": f_["date"]})
            elif form in ("8-K", "6-K", "SC 13D", "SC 13D/A", "10-Q", "10-K", "20-F"):
                ko = ITEM_KO.get(f_["items"][:4], (None, ""))[1] if form == "8-K" else FORM_SIDE.get(form, (None, ""))[1]
                news.append({"side": "news", "form": form, "date": f_["date"], "ko": ko})
        if news:
            out[t] = news
    return out


def _download(tickers: list[str], **kw) -> dict[str, pd.DataFrame]:
    out = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        try:
            df = yf.download(chunk, group_by="ticker", auto_adjust=False, threads=True, progress=False, **kw)
        except Exception as e:
            log.warning("시세 다운로드 실패: %s", e)
            continue
        if df is None or df.empty:
            continue
        for t in chunk:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                sub = sub.dropna(subset=["Close"])
                if len(sub):
                    out[t] = sub
            except KeyError:
                pass
        time.sleep(1)
    return out


def daily(tickers):
    return {t: d for t, d in _download(tickers, period=HIST_PERIOD, interval="1d", actions=True).items() if len(d) >= 30}


def intraday(tickers):
    """가장 최근 거래일 1분봉 (프리·애프터 포함)"""
    out = {}
    for t, m in _download(tickers, period="1d", interval="1m", prepost=True).items():
        try:
            idx = m.index.tz_convert(ET) if m.index.tz is not None else m.index.tz_localize("UTC").tz_convert(ET)
            m = m.set_axis(idx)
            m = m[m.index.date == m.index[-1].date()]
            if len(m) >= 5:
                out[t] = m
        except Exception:
            continue
    return out


# ───────────────── 2. SEC 공시·재무 ─────────────────
SEC_UA = {"User-Agent": f"stock-watchlist {SEC_EMAIL or 'contact@example.com'}"}
_last_sec = 0.0


def sec_get(url: str) -> dict | None:
    global _last_sec
    wait = 0.12 - (time.time() - _last_sec)          # SEC 규정: 초당 10회 이하
    if wait > 0:
        time.sleep(wait)
    _last_sec = time.time()
    try:
        r = http.get(url, headers=SEC_UA, timeout=20)
        if r.status_code == 200:
            return r.json()
        if r.status_code != 404:
            log.warning("SEC %s → %s", url[-60:], r.status_code)
    except Exception as e:
        log.warning("SEC 요청 실패: %s", e)
    return None


def cik_map() -> dict[str, int]:
    data = sec_get("https://www.sec.gov/files/company_tickers.json") or {}
    return {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in data.values()}


FORM_KO = {
    "8-K:3.01": "상장규정 미달 통지", "8-K:5.03": "정관 변경(병합 가능)", "8-K:3.02": "사모·미등록 발행",
    "8-K:1.01": "주요 계약 체결", "8-K:2.02": "실적 발표", "8-K:5.07": "주총 결과",
    "424B5": "공모·ATM 설명서", "424B4": "공모가 확정", "424B3": "재판매 설명서",
    "S-1": "증권신고서", "S-1/A": "증권신고서 정정", "S-3": "일괄신고(Shelf)", "S-3/A": "Shelf 정정",
    "EFFECT": "신고서 효력 발생", "DEF 14A": "주총 위임장", "PRE 14A": "주총 위임장(예비)",
    "NT 10-Q": "분기보고 지연", "NT 10-K": "연간보고 지연", "10-Q": "분기보고서", "10-K": "연간보고서",
    "S-8": "임직원 주식 등록",
}


def filings(cik: int) -> list[dict]:
    data = sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    if not data:
        return []
    r = data.get("filings", {}).get("recent", {})
    out = []
    for i, form in enumerate(r.get("form", [])[:300]):
        try:
            out.append({"form": form, "date": r["filingDate"][i], "items": r.get("items", [""] * 999)[i] or "",
                        "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                               f"{r['accessionNumber'][i].replace('-', '')}/{r['primaryDocument'][i]}",
                        "period": r.get("reportDate", [""] * 999)[i] or ""})
        except (IndexError, KeyError):
            continue
    return out


def concept(cik: int, name: str) -> list[dict]:
    d = sec_get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{name}.json")
    return (d or {}).get("units", {}).get("USD", [])


def latest_value(facts: list[dict]) -> tuple[float, str] | None:
    pts = [f for f in facts if f.get("form") in ("10-Q", "10-K", "10-Q/A", "10-K/A") and "end" in f]
    if not pts:
        return None
    f = max(pts, key=lambda f: (f["end"], f.get("filed", "")))
    return float(f["val"]), f["end"]


def monthly_burn(facts: list[dict]) -> float | None:
    pts = [f for f in facts if "start" in f and "end" in f and f.get("form", "").startswith(("10-Q", "10-K"))]
    if not pts:
        return None
    end = max(f["end"] for f in pts)
    cand = [f for f in pts if f["end"] == end]
    f = max(cand, key=lambda f: (date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days)
    months = max(((date.fromisoformat(f["end"]) - date.fromisoformat(f["start"])).days) / 30.4, 1)
    return -float(f["val"]) / months


def shares_hist(cik: int) -> dict | None:
    """발행주식수 (최신 vs 약 5개월+ 전) — 실제로 얼마나 희석됐는지"""
    d = sec_get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/dei/EntityCommonStockSharesOutstanding.json")
    pts = [f for f in (d or {}).get("units", {}).get("shares", []) if "end" in f]
    if not pts:
        return None
    pts.sort(key=lambda f: (f["end"], f.get("filed", "")))
    now = pts[-1]
    end = date.fromisoformat(now["end"])
    older = [f for f in pts if date.fromisoformat(f["end"]) <= end - timedelta(days=150)]
    prev = older[-1] if older else None
    g = (now["val"] / prev["val"] - 1) * 100 if prev and prev["val"] else None
    return {"now": now["val"], "now_date": now["end"], "prev": prev["val"] if prev else None,
            "prev_date": prev["end"] if prev else None, "growth": None if g is None else round(g, 1)}


def financials(cik: int) -> dict:
    cash = None
    for name in ("CashAndCashEquivalentsAtCarryingValue",
                 "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"):
        cash = latest_value(concept(cik, name))
        if cash:
            break
    burn = monthly_burn(concept(cik, "NetCashProvidedByUsedInOperatingActivities"))
    eq = latest_value(concept(cik, "StockholdersEquity"))
    liab = latest_value(concept(cik, "Liabilities"))
    if not liab:
        ld = latest_value(concept(cik, "LongTermDebtNoncurrent")) or latest_value(concept(cik, "LongTermDebt"))
        liab = ld
    runway = None
    if cash and burn is not None:
        runway = 99.0 if burn <= 0 else cash[0] / burn
    try:
        sh = shares_hist(cik)
    except Exception:
        sh = None
    return {"sh": sh, "cash": cash[0] if cash else None, "cash_date": cash[1] if cash else None,
            "burn": burn, "runway": runway, "equity": eq[0] if eq else None,
            "liab": liab[0] if liab else None}


# ── 부도·파산 위험 (펌핑 동기와 반대: 주식이 휴지가 될 수 있는 종목) ──
DISTRESS_WORDS = ("chapter 11", "chapter 7", "bankruptcy", "bankrupt", "grace period", "missed interest",
                  "missed its interest", "not to make the interest", "skip interest", "interest payment",
                  "forbearance", "restructuring support agreement", "debt restructuring", "recapitalization",
                  "going concern", "default", "creditors", "noteholders", "receivership", "insolvency",
                  "wind down", "liquidation")


def distress_flags(fs: list, fin: dict, mcap: float | None, today: date) -> list[str]:
    out = []
    for f in fs:
        if f["form"].startswith("8-K") and days_ago(f["date"], today) <= 180:
            its = f.get("items") or ""
            if "1.03" in its:
                out.append("파산 신청 공시")
            if "2.04" in its:
                out.append("채무불이행·조기상환 사유 공시")
    liab = fin.get("liab")
    if liab and mcap and mcap > 0:
        r = liab / mcap
        if r >= 10:
            out.append(f"부채가 시총의 {r:.0f}배")
    eq = fin.get("equity")
    if eq is not None and eq < 0 and liab and mcap and liab > mcap * 3:
        out.append("자본잠식")
    return list(dict.fromkeys(out))


def distress_news(t: str) -> list[str]:
    """최근 뉴스 제목·요약에 이자 미지급·파산·채무조정 단어가 있나 (예측 상위 후보만 조회)"""
    c = cache_load("distress")
    if t in c:
        return c[t]
    hits = []
    try:
        for n in fetch_news(t, hours=24 * 60):
            txt = n["title"].lower()
            w = next((w for w in DISTRESS_WORDS if w in txt), None)
            if w:
                hits.append(f"뉴스: {n['title'][:60]}")
                break
    except Exception:
        pass
    c[t] = hits
    return hits


# ───────────────── 3. 동기 태그 & 강도 ─────────────────
def days_ago(d: str, today: date) -> int:
    try:
        return (today - date.fromisoformat(d)).days
    except ValueError:
        return 9999


def has(fs, today, forms, within, item=None):
    for f in fs:
        if f["form"] in forms and days_ago(f["date"], today) <= within and (item is None or item in f["items"]):
            return f
    return None


def motive_tags(price, fl, fs, fin, df, today):
    tags, ddays, raw = [], [], 0

    def tag(name, level, note=""):
        tags.append({"name": name, "level": level, "note": note})

    n301 = has(fs, today, ["8-K", "8-K/A"], 365, "3.01")
    if n301 and price < 1:
        dl = date.fromisoformat(n301["date"]) + timedelta(days=180)
        tag("상장 유지", "기한형", "$1 미달 통지")
        ddays.append({"label": "$1 회복 기한(추정)", "date": dl.isoformat(), "d": (dl - today).days})
        raw += 2
    elif n301:
        dl = date.fromisoformat(n301["date"]) + timedelta(days=45)
        tag("상장 유지", "필요", "규정 미달 통지")
        ddays.append({"label": "회복 계획 제출(추정)", "date": dl.isoformat(), "d": (dl - today).days})
        raw += 2
    elif price < 1:
        tag("상장 유지", "가능", "$1 미만")
        raw += 1
    if fin.get("equity") is not None and fin["equity"] < 2.5e6:
        tag("자기자본", "필요", f"${fin['equity'] / 1e6:.1f}M < $2.5M")
        raw += 1

    rw = fin.get("runway")
    if rw is not None and rw < 6:
        tag("현금 조달", "급함", f"런웨이 {rw:.1f}개월"); raw += 2
    elif rw is not None and rw < 12:
        tag("현금 조달", "필요", f"런웨이 {rw:.1f}개월"); raw += 1
    # ATM 계약은 보통 1~3년 유지 → 1년 안 424B5면 활성으로 봄. 외국 기업(FPI)은 S-3 대신 F-3/F-1을 씀
    atm = has(fs, today, ["424B5"], 365)
    shelf = has(fs, today, ["S-3", "S-3/A", "F-3", "F-3/A"], 3 * 365)
    s1 = has(fs, today, ["S-1", "S-1/A", "F-1", "F-1/A"], 120)
    if s1:
        tag("공모 준비", "진행", f"{s1['form']} {s1['date']}"); raw += 1
    if atm:
        tag("ATM·공모", "활성", f"424B5 {atm['date']}")
    elif shelf:
        tag("Shelf", "보유", f"{shelf['form']} {shelf['date']}")

    resale = has(fs, today, ["424B3"], 180) or has(fs, today, ["8-K"], 180, "3.02")
    if resale:
        tag("물량 출회", "예정", f"{resale['form']} {resale['date']}"); raw += 1

    proxy = has(fs, today, ["PRE 14A", "DEF 14A"], 180)
    if proxy and price < 1:
        tag("병합", "안건 가능", f"{proxy['form']} {proxy['date']}"); raw += 1
    rs = 0
    if df is not None and "Stock Splits" in df:
        sp = df["Stock Splits"].iloc[-252:]
        rs = int(((sp > 0) & (sp < 1)).sum())
    if rs:
        tag("병합 이력", f"{rs}회", "최근 1년")

    if has(fs, today, ["NT 10-Q", "NT 10-K"], 120):
        tag("공시 지연", "위험")

    if fl and fl < 10e6:
        tag("소형 유통", f"{fl / 1e6:.1f}M"); raw += 1

    if df is not None and len(df) > 30:
        df = df.iloc[-60:]
        v, c = df["Volume"], df["Close"]
        avg = v.rolling(20).mean().shift(1)
        for i in range(len(df) - 10, len(df)):
            if avg.iloc[i] and v.iloc[i] / avg.iloc[i] >= 10:
                move = (c.iloc[i] / c.iloc[i - 1] - 1) * 100
                if move < 40:
                    tag("매집 의심", f"x{v.iloc[i] / avg.iloc[i]:.0f}",
                        f"{df.index[i]:%m-%d} 거래량 폭증 · 종가 {move:+.0f}%")
                    raw += 1
                    break

    q = has(fs, today, ["10-Q", "10-K"], 200)
    if q and q.get("period"):
        nxt = date.fromisoformat(q["period"]) + timedelta(days=91 + 45)
        ddays.append({"label": "다음 분기보고 마감(추정)", "date": nxt.isoformat(), "d": (nxt - today).days})

    ddays = [d for d in ddays if d["d"] >= -7]
    ddays.sort(key=lambda d: d["d"])
    return tags, ddays, raw


def strength(raw: int) -> int:
    return 1 if raw <= 0 else 2 if raw <= 2 else 3 if raw <= 4 else 4 if raw <= 6 else 5


# ───────────────── 4. 차트 진입 조건 & 유사 사례 ─────────────────
def rsi_series(c: pd.Series, n: int = 14) -> pd.Series:
    delta = c.diff()
    g = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    ls = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = g / ls.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).where(ls != 0, 100.0)


def tech_frame(df: pd.DataFrame) -> pd.DataFrame:
    c, l, v = df["Close"], df["Low"], df["Volume"]
    ma20 = c.rolling(20).mean()
    gap = (c / ma20 - 1) * 100
    up = c.diff() > 0
    upv = (v * up).rolling(10).sum()
    dnv = (v * (~up)).rolling(10).sum()
    rsi = rsi_series(c)
    f = pd.DataFrame(index=df.index)
    f["ma20"] = (gap >= 0) & (gap <= 15)
    f["lows"] = l.rolling(3).min() > l.shift(3).rolling(3).min()
    f["upvol"] = upv > dnv * 1.2
    f["liq"] = (c * v).rolling(20).mean() >= 300_000
    f["cool"] = ((c / c.shift(5) - 1) < 0.5) & (rsi.fillna(50) < 75)
    f["stage"] = f[["ma20", "lows", "upvol", "liq", "cool"]].sum(axis=1)
    f["fwd"] = df["High"][::-1].rolling(FORWARD_DAYS, min_periods=20).max()[::-1].shift(-1) / c
    f["rsi"] = rsi
    # 급등 확률용: 그날 거래량 배수·등락률·종가 → 다음날 본장 고가가 +20% 터치했나
    f["relvol"] = v / v.rolling(20).mean().shift(1)
    f["chg"] = c.pct_change() * 100
    f["close"] = c
    f["yreg"] = (df["High"].shift(-1) / c - 1 >= SURGE_REG).astype(float).where(df["High"].shift(-1).notna())
    f["greg"] = df["High"].shift(-1) / c - 1            # 다음날 고가 상승률
    f["gap"] = df["Open"].shift(-1) / c - 1             # 다음날 시가 갭
    rng = (df["High"] - df["Low"]).replace(0, np.nan)
    f["cp"] = ((c - df["Low"]) / rng).fillna(0.5)        # 종가가 그날 범위 어디서 끝났나 (1=고가 마감)
    f["high"], f["low"] = df["High"], df["Low"]
    return f


STAGE_NAME = {5: "눌림 지지 확인", 4: "지지 확인 중", 3: "바닥 다지기", 2: "관망", 1: "약세", 0: "약세"}


def similar_stats(frames):
    rows = []
    for f in frames.values():
        ok = f.dropna(subset=["fwd"])
        ok = ok.iloc[20:-1] if len(ok) > 25 else ok.iloc[0:0]
        rows.append(ok[["stage", "fwd"]])
    if not rows:
        return {}
    allr = pd.concat(rows)
    allr = allr[np.isfinite(allr["fwd"])]
    out = {}
    for s in range(6):
        x = allr[allr["stage"] == s]["fwd"]
        if len(x) >= 30:
            out[s] = {"n": int(len(x)), "median": float(x.median()),
                      "hit20": float((x >= 1.2).mean() * 100), "hit50": float((x >= 1.5).mean() * 100)}
    return out


# ───────────────── 5. 오늘 신호 요약 (1분봉) ─────────────────
def fmt_p(v):
    return "-" if v is None else (f"{v:.4f}" if v < 1 else f"{v:.2f}")


def fmt_money(v):
    if v is None:
        return "-"
    return f"{v / 1e6:.1f}M 달러" if v >= 1e6 else f"{v / 1e4:.1f}만 달러"


def snapshot(u: dict, d: pd.DataFrame | None, m: pd.DataFrame | None) -> dict:
    """보내주신 화면처럼: 현재가·RSI·회전율·스프레드·당일/52주 위치·신호 배지"""
    s = {"signals": [], "keys": []}
    if m is not None and len(m):
        price = float(m["Close"].iloc[-1])
        day = m.index[-1].date()
        reg = m[m.index.time >= dtime(9, 30)]
        s["open"] = float((reg if len(reg) else m)["Open"].iloc[0])
        s["day_hi"], s["day_lo"] = float(m["High"].max()), float(m["Low"].min())
        vol_day = float(m["Volume"].sum())
        tp = (m["High"] + m["Low"] + m["Close"]) / 3
        s["vwap"] = float((tp * m["Volume"]).sum() / max(vol_day, 1)) if vol_day else None
        t_ = m.index.time
        pre_m, reg_m = m[t_ < dtime(9, 30)], m[(t_ >= dtime(9, 30)) & (t_ < dtime(16, 0))]
        s["pre_hi"] = float(pre_m["High"].max()) if len(pre_m) else None
        s["reg_hi"] = float(reg_m["High"].max()) if len(reg_m) else None
        s["reg_done"] = bool(len(reg_m)) and reg_m.index[-1].time() >= dtime(15, 55)
        if len(reg_m):
            s["reg_last"], s["reg_lo"] = float(reg_m["Close"].iloc[-1]), float(reg_m["Low"].min())
            s["reg_vol"] = float(reg_m["Volume"].sum())
            s["reg_time"] = reg_m.index[-1].astimezone(KST).strftime("%H:%M")
        s["sdate"] = day.isoformat()
        r = rsi_series(m["Close"]).iloc[-1] if len(m) >= 20 else np.nan
        s["rsi_src"] = "1분봉"
    else:
        price = u["price"] or (float(d["Close"].iloc[-1]) if d is not None else 0)
        day = datetime.now(ET).date()
        s["open"] = s["day_hi"] = s["day_lo"] = s["vwap"] = None
        vol_day = u["vol"] or 0
        r = np.nan
    if (r is None or np.isnan(r)) and d is not None:
        r = rsi_series(d["Close"]).iloc[-1]
        s["rsi_src"] = "일봉"
    s["rsi"] = rnd(r, 2)
    s["price"] = price

    prev = None
    if d is not None and len(d):
        before = d[[ts.date() < day for ts in d.index]]
        if len(before):
            prev = float(before["Close"].iloc[-1])
        lo52, hi52 = float(d["Low"].iloc[-252:].min()), float(d["High"].iloc[-252:].max())
        if s["day_lo"]:
            lo52, hi52 = min(lo52, s["day_lo"]), max(hi52, s["day_hi"])
        s["lo52"], s["hi52"] = lo52, hi52
    s["prev"] = prev
    s["chg"] = (price / prev - 1) * 100 if prev else u.get("chg")

    bid, ask = u.get("bid"), u.get("ask")
    s["bid"], s["ask"] = bid, ask
    s["spread"] = (ask - bid) / ((ask + bid) / 2) * 100 if bid and ask and ask >= bid else None
    shares = u.get("float") or ((u["mcap"] / price) if u.get("mcap") and price else None)
    s["shares"] = shares
    s["vol_day"] = vol_day
    s["turnover"] = vol_day / shares if shares and vol_day else None
    s["relvol"] = vol_day / u["avgvol"] if u.get("avgvol") and vol_day else None
    s["mcap"] = u.get("mcap")

    # 1분봉 스파크라인 (최대 120점)
    if m is not None and len(m) >= 5:
        step = max(1, len(m) // 120)
        pts = m["Close"].iloc[::step]
        if pts.index[-1] != m.index[-1]:
            pts = pd.concat([pts, m["Close"].iloc[-1:]])
        k = lambda ts: ts.astimezone(KST).strftime("%H:%M")
        s["spark"] = {"p": [sig(v) for v in pts], "t0": k(m.index[0]), "t1": k(m.index[-1]),
                      "tm": k(m.index[len(m) // 2]), "date": f"{day.month}/{day.day}"}

    # ── 신호 배지 ──
    def add(key, level, text):
        s["signals"].append({"k": key, "lv": level, "t": text})
        s["keys"].append(key)

    rv = s["rsi"]
    if rv is not None and rv <= 30:
        add("과매도", "red", f"RSI {rv:.1f}({s['rsi_src']}), 단기 낙폭 과대 구간")
    elif rv is not None and rv >= 75:
        add("과열", "org", f"RSI {rv:.1f}({s['rsi_src']}), 단기 급등 과열 구간")
    if s.get("lo52") and s["day_lo"] and s["day_lo"] <= s["lo52"] * 1.005:
        add("신저가", "red", "당일 저가가 52주 저가와 일치")
    elif s.get("hi52") and price >= s["hi52"] * 0.97:
        add("신고가 근접", "grn", f"52주 고가 {fmt_p(s['hi52'])}의 97% 이상")
    if s["day_lo"] and s["open"] and price >= s["day_lo"] * 1.05 and price > s["open"]:
        add("장중 반등", "grn", f"저가 대비 +{(price / s['day_lo'] - 1) * 100:.2f}%, "
                                f"시가 대비 +{(price / s['open'] - 1) * 100:.2f}%")
    elif s["day_hi"] and price <= s["day_hi"] * 0.85:
        add("고점 대비 밀림", "org", f"당일 고가 대비 -{(1 - price / s['day_hi']) * 100:.1f}%")
    if s["relvol"] and s["relvol"] >= 5:
        add("거래량 폭증", "vio", f"평소(10일 평균)의 {s['relvol']:.1f}배")
    if s["vwap"]:
        if price > s["vwap"] * 1.02:
            add("VWAP 위", "grn", f"VWAP {fmt_p(s['vwap'])} 대비 +{(price / s['vwap'] - 1) * 100:.1f}%")
        elif price < s["vwap"] * 0.98:
            add("VWAP 아래", "org", f"VWAP {fmt_p(s['vwap'])} 대비 -{(1 - price / s['vwap']) * 100:.1f}%")
    dollar = price * vol_day if vol_day else 0
    if (s["spread"] and s["spread"] >= 2) or dollar < 200_000:
        bits = []
        if s["spread"]:
            bits.append(f"스프레드 {s['spread']:.1f}%대")
        if dollar < 200_000:
            bits.append(f"거래대금 ${dollar / 1e3:.0f}K")
        add("유동성 주의", "org", ", ".join(bits) or "호가 얇음")
    if (s["turnover"] and s["turnover"] >= 3) or (s["mcap"] and s["mcap"] < 5e6):
        bits = []
        if s["mcap"]:
            bits.append(f"시총 약 {fmt_money(s['mcap'])}")
        if s["turnover"]:
            bits.append(f"회전율 {s['turnover']:.1f}배")
        add("변동성 주의", "org", ", ".join(bits))

    for k in ("price", "open", "day_hi", "day_lo", "vwap", "prev", "lo52", "hi52", "bid", "ask", "pre_hi", "reg_hi",
              "reg_last", "reg_lo"):
        if k in s:
            s[k] = sig(s[k], 6)
    for k in ("chg", "spread", "turnover", "relvol"):
        s[k] = rnd(s.get(k), 2)
    return s


# ───────────────── 5-2. 금일 프리장·본장 급등 확률 (과거 실제 빈도) ─────────────────
RV_EDGES = [1.5, 3, 10]                 # 전날 거래량 배수 구간
CH_EDGES = [-10, -3, 3, 10, 30]         # 전날 등락률 구간
PX_EDGES = [0.5, 1]                     # 주가 구간
WEEK = "월화수목금토일"


def fkeys(relvol, chg, close) -> list[tuple]:
    rv = int(np.searchsorted(RV_EDGES, relvol, side="right")) if relvol == relvol else -1
    ch = int(np.searchsorted(CH_EDGES, chg, side="right")) if chg == chg else -1
    px = int(np.searchsorted(PX_EDGES, close, side="right"))
    return [(), (rv,), (rv, ch), (rv, ch, px)]          # 넓은 조건 → 좁은 조건


def jbkeys(relvol, chg, close, cp) -> list[tuple]:
    """종배용: 오늘 거래량·등락·종가 위치(고가 마감인지)·주가대"""
    k = fkeys(relvol, chg, close)
    cb = 0 if cp < 0.3 else 1 if cp < 0.7 else 2
    return [(), ("j",) + k[1], ("j",) + k[2], ("j",) + k[2] + (cb,), ("j",) + k[3] + (cb,)]


class Rate:
    """조건별 '다음날 급등' 실제 빈도. 표본 적은 조건은 상위 조건 쪽으로 보정
    c[key] = [표본수, 적중수, 고가상승합, 적중시 고가상승합, 갭상승수, 갭합]"""
    def __init__(self):
        self.c = defaultdict(lambda: [0, 0, 0.0, 0.0, 0, 0.0])

    def add(self, ks, y, g=0.0, up=0, gap=0.0):
        g, gap = max(-0.9, min(g, 3.0)), max(-0.9, min(gap, 3.0))
        for k in ks:
            c = self.c[k]
            c[0] += 1; c[1] += y; c[2] += g; c[3] += g if y else 0.0; c[4] += up; c[5] += gap

    def stats(self, ks, min_n=30) -> dict:
        """가장 좁은 조건(표본 30 이상)의 평균 고가 상승·터졌을 때 평균·갭상승 비율"""
        for k in reversed(ks):
            if k in self.c and self.c[k][0] >= min_n:
                n, h, sg, sgh, up, gap = self.c[k]
                return {"avg_hi": round(sg / n * 100, 1), "hit_hi": round(sgh / h * 100, 1) if h else None,
                        "up": round(up / n * 100, 1), "gap": round(gap / n * 100, 2), "n": n}
        return {}

    @property
    def base(self):
        n, h = self.c[()][:2]
        return h / n if n else None

    def p(self, ks):
        p, used = self.base, self.c[()][0]
        if p is None:
            return None, 0
        for k in ks[1:]:
            if k in self.c:
                n, h = self.c[k][:2]
                p = (h + PRIOR_K * p) / (n + PRIOR_K)
                used = n
        return p, used


def target_session() -> date:
    """확률을 낼 '오늘 장' 날짜 (뉴욕 기준). 장 마감 후·주말이면 다음 거래일"""
    now = datetime.now(ET)
    d = now.date()
    if now.weekday() >= 5 or now.time() >= dtime(16, 0):
        d += timedelta(days=1)
        while d.weekday() >= 5:
            d += timedelta(days=1)
    return d


def premarket_highs(tickers) -> dict[str, pd.Series]:
    """최근 2년 1시간봉 → 날짜별 프리장(4:00~9:30) 고가"""
    out = {}
    for t, h in _download(tickers, period=PRE_PERIOD, interval="1h", prepost=True).items():
        try:
            idx = h.index.tz_convert(ET) if h.index.tz is not None else h.index.tz_localize("UTC").tz_convert(ET)
            h = h.set_axis(idx)
            pre = h[h.index.time < dtime(9, 30)]
            if len(pre):
                out[t] = pre["High"].groupby(pre.index.date).max()
        except Exception:
            continue
    return out


def build_models(frames, pre_hi, target):
    reg, pre, jb = Rate(), Rate(), Rate()
    for t, f in frames.items():
        tr = f[f.index.date < target].iloc[:-1]          # 결과가 확정된 날만 학습
        tr = tr.dropna(subset=["relvol", "chg", "yreg", "greg", "gap"])
        for r in tr[["relvol", "chg", "close", "yreg", "greg", "gap", "cp"]].itertuples(index=False):
            reg.add(fkeys(r.relvol, r.chg, r.close), int(r.yreg), r.greg)
            jb.add(jbkeys(r.relvol, r.chg, r.close, r.cp), int(r.greg >= JB_HIT), r.greg, int(r.gap > 0), r.gap)
        ph = pre_hi.get(t)
        if ph is None or not len(f):
            continue
        d64 = f.index.values.astype("datetime64[D]")
        for D, hi in ph.items():
            if D >= target:
                continue
            i = int(np.searchsorted(d64, np.datetime64(D))) - 1   # D 전날 행
            if i < 1:
                continue
            row = f.iloc[i]
            if row["relvol"] != row["relvol"] or not row["close"]:
                continue
            pre.add(fkeys(row["relvol"], row["chg"], row["close"]), int(hi / row["close"] - 1 >= SURGE_PRE),
                    hi / row["close"] - 1)
    log.info("확률 학습: 본장 %d일 · 프리장 %d일 · 종배 %d일", reg.c[()][0], pre.c[()][0], jb.c[()][0])
    return reg, pre, jb


def predict(f, reg, pre, target, snap) -> dict | None:
    if f is None:
        return None
    rows = f[f.index.date < target]
    if not len(rows):
        return None
    r = rows.iloc[-1]
    ks = fkeys(r["relvol"], r["chg"], r["close"])
    pr, nr = reg.p(ks)
    pp, np_ = pre.p(ks)
    out = {"date": f"{target.month}/{target.day}({WEEK[target.weekday()]})",
           "reg": None if pr is None else round(pr * 100, 1), "n_reg": nr,
           "reg_base": None if reg.base is None else round(reg.base * 100, 1),
           "pre": None if pp is None else round(pp * 100, 1), "n_pre": np_,
           "pre_base": None if pre.base is None else round(pre.base * 100, 1),
           "reg_th": int(SURGE_REG * 100), "pre_th": int(SURGE_PRE * 100),
           "basis": f"전일 거래량 {r['relvol']:.1f}배 · 등락 {r['chg']:+.1f}%" if r["relvol"] == r["relvol"] else "",
           "reg_st": reg.stats(ks), "pre_st": pre.stats(ks),
           "ref": float(r["close"]), "ref_hi": float(r["high"]), "relvol": num(r["relvol"]), "pchg": num(r["chg"]),
           "cp": num(r["cp"])}
    # 이미 지난 장은 실제 결과 표시
    prev = float(r["close"])
    if snap.get("sdate") == target.isoformat() and prev:
        if snap.get("pre_hi") and datetime.now(ET).time() >= dtime(9, 30):
            out["pre_act"] = round((snap["pre_hi"] / prev - 1) * 100, 1)
        if snap.get("reg_hi") and snap.get("reg_done"):
            out["reg_act"] = round((snap["reg_hi"] / prev - 1) * 100, 1)
    return out


# ───────────────── 5-3. 금일 급등 후보 · 종배 예상 (원인 분석 + 시나리오) ─────────────────
POS_WORDS = ["beat", "beats", "tops", "surpass", "raises guidance", "raised guidance", "upgrade", "record",
             "approval", "approved", "approves", "clearance", "partnership", "collaboration", "contract",
             "awarded", "buyback", "repurchase", "breakthrough", "positive", "acquire", "acquisition of",
             "to be acquired", "merger", "strategic", "launches", "expands", "patent", "grant", "milestone",
             "agreement", "order", "wins", "ai ", "bitcoin", "crypto", "treasury"]
NEG_WORDS = ["miss", "misses", "cuts guidance", "lowers guidance", "downgrade", "lawsuit", "probe",
             "investigation", "subpoena", "recall", "offering", "dilution", "priced", "registered direct",
             "private placement", "warrant", "bankruptcy", "chapter 11", "delist", "going concern",
             "reverse split", "reverse stock split", "default", "layoff", "halt", "fraud", "resigns", "fails"]
DILUTE = ["offering", "registered direct", "private placement", "warrant", "at-the-market", "priced", "shelf"]


def _hit(text, words):
    return sum(1 for w in words if w in text)


def fetch_news(t: str, hours: int = 48) -> list[dict]:
    try:
        raw = yf.Ticker(t).news or []
    except Exception:
        return []
    now, out = datetime.now(timezone.utc), []
    for it in raw:
        try:
            c = it.get("content") or it
            title = c.get("title") or ""
            if c.get("pubDate"):
                ts = datetime.fromisoformat(c["pubDate"].replace("Z", "+00:00"))
            elif it.get("providerPublishTime"):
                ts = datetime.fromtimestamp(it["providerPublishTime"], timezone.utc)
            else:
                continue
            if not title or now - ts > timedelta(hours=hours):
                continue
            link = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
                    or c.get("link") or "")
            text = (title + " " + (c.get("summary") or "")).lower()
            p, n = _hit(text, POS_WORDS), _hit(text, NEG_WORDS)
            out.append({"title": title, "link": link, "ts": ts, "when": ts.astimezone(KST).strftime("%m/%d %H:%M"),
                        "pub": (c.get("provider") or {}).get("displayName") or c.get("publisher") or "",
                        "s": "호재" if p > n else "악재" if n > p else "중립", "dilute": _hit(text, DILUTE) > 0})
        except Exception:
            continue
    out.sort(key=lambda x: x["ts"], reverse=True)
    return out


HANGUL = re.compile(r"[가-힣]")


def translate_ko(text: str) -> str:
    """구글 번역 → 실패하면 Groq/Claude 로 번역 → 그래도 실패하면 원문"""
    if not text or HANGUL.search(text):
        return text
    tc = cache_load("tr")
    if text in tc:
        return tc[text]
    out = _translate(text)
    if HANGUL.search(out):
        tc[text] = out                             # 성공한 번역만 하루 캐시
    return out


_gtr = {"fail": 0}


def _translate(text: str) -> str:
    if _gtr["fail"] < 3:                       # 연속 3번 실패하면 이번 실행은 구글 번역 건너뜀
        try:
            r = http.post("https://translate.googleapis.com/translate_a/single", timeout=6,
                          params={"client": "gtx", "sl": "auto", "tl": "ko", "dt": "t"},
                          data={"q": text}, headers=UA_WEB)
            out = "".join(x[0] for x in r.json()[0] if x and x[0])
            if HANGUL.search(out):
                _gtr["fail"] = 0
                return out
        except Exception as e:
            log.debug("구글 번역 실패: %s", e)
        _gtr["fail"] += 1
    if ANTHROPIC_KEY or GROQ_KEY:
        out = llm("다음 영어 문장을 자연스러운 한국어로 번역해. 종목명·고유명사는 그대로 두고 번역문만 출력해.\n\n" + text, 400)
        if HANGUL.search(out or ""):
            return out
    return text


def short_info(t: str) -> dict:
    try:
        i = yf.Ticker(t).info or {}
    except Exception:
        return {}
    si = num(i.get("shortPercentOfFloat"))
    d = i.get("dateShortInterest")
    return {"si": None if si is None else si * 100, "dtc": num(i.get("shortRatio")),
            "short": num(i.get("sharesShort")), "short_prev": num(i.get("sharesShortPriorMonth")),
            "si_date": datetime.fromtimestamp(d, timezone.utc).strftime("%m/%d") if d else None}


def enrich(t: str) -> dict:
    news = fetch_news(t)
    for n in news[:3]:
        n["ko"] = translate_ko(n["title"])
    return {"news": [{k: n.get(k) for k in ("ko", "title", "link", "when", "pub", "s", "dilute")} for n in news[:3]],
            "pos": sum(n["s"] == "호재" for n in news), "neg": sum(n["s"] == "악재" for n in news),
            "dilute_news": any(n["dilute"] for n in news), **short_info(t)}


def resistances(df: pd.DataFrame | None, ref: float) -> list[float]:
    if df is None or not ref:
        return []
    hs = sorted(set(round(float(x), 6) for x in df["High"].iloc[-126:] if x > ref * 1.08))
    out = []
    for h in hs:
        if not out or h > out[-1] * 1.10:
            out.append(h)
        if len(out) == 2:
            break
    return out


def P(v):
    return "-" if v is None else (f"${v:.4f}" if v < 1 else f"${v:.2f}")


def pct(a, b):
    return f"{(a / b - 1) * 100:+.0f}%" if a and b else ""


RISK_TAGS = {"부도 위험": 25, "공모 준비": 8, "ATM·공모": 8, "물량 출회": 8, "병합": 4, "공시 지연": 5}


def drivers_for(it: dict, ex: dict, today_side: bool) -> tuple[list, list]:
    """→ ([(유형, 점수, 근거)], [(리스크, 감점)])"""
    sn, p, tags = it.get("snap") or {}, it.get("prob") or {}, {t["name"]: t for t in it["tags"]}
    d, r = [], []
    j = it.get("jb") or {}
    relvol = p.get("relvol") if not today_side else j.get("relvol")
    chg = p.get("pchg") if not today_side else j.get("chg")
    if ex.get("pos"):
        n0 = next((n for n in ex.get("news", []) if n["s"] == "호재"), None)
        d.append(("호재 뉴스형", 16, f"호재 {ex['pos']}건" + (f": {n0['ko'][:40]}" if n0 and n0.get("ko") else "")))
    si = ex.get("si")
    if si and si >= 10:
        pts = 16 if si >= 20 else 9
        ev = f"공매도 유통 대비 {si:.0f}%"
        if ex.get("dtc"):
            ev += f" · 커버 {ex['dtc']:.1f}일"
            pts += 3 if ex["dtc"] >= 3 else 0
        if ex.get("short") and ex.get("short_prev") and ex["short"] > ex["short_prev"] * 1.1:
            ev += " · 공매도 증가"
            pts += 2
        if chg and chg > 5:
            pts += 3
            ev += " · 주가 상승 중(숏커버 압력)"
        d.append(("숏스퀴즈형", pts, ev + (f" ({ex['si_date']} 기준)" if ex.get("si_date") else "")))
    fl = it.get("float")
    if fl and fl < 10e6 and relvol and relvol >= 3:
        d.append(("저유통 모멘텀형", 11, f"유통 {fl / 1e6:.1f}M주 · 거래량 {relvol:.1f}배"))
    cpv = j.get("cp") if today_side else p.get("cp")
    if not today_side and chg is not None and chg >= 20 and (cpv if cpv is not None else 0.8) >= 0.7 and (relvol or 0) >= 2:
        d.append(("전일 강세 연속형", 10, f"{chg:+.0f}% · 고가권 마감 · 거래량 {relvol:.1f}배"))
    if "상장 유지" in tags and tags["상장 유지"]["level"] in ("기한형", "필요"):
        dd = next((x for x in it.get("ddays", []) if "회복" in x["label"]), None)
        d.append(("상장유지 부양형", 7, "$1 미달 통지" + (f" · 기한 D-{dd['d']}" if dd else "")))
    if "매집 의심" in tags:
        d.append(("매집형", 7, f"거래량 {tags['매집 의심']['level']} 폭증 후 가격 눌림"))
    keys = sn.get("keys") or []
    if ("과매도" in keys or "신저가" in keys) or (chg is not None and chg <= -15):
        d.append(("과매도 반등형", 6, f"{'과매도·' if '과매도' in keys else ''}{'신저가·' if '신저가' in keys else ''}등락 {chg:+.0f}%"
                  if chg is not None else "과매도"))
    for name, pts in RISK_TAGS.items():
        if name in tags:
            r.append((f"{name}({tags[name]['level']})", pts))
    if ex.get("dilute_news"):
        r.append(("증자·워런트 뉴스", 12))
    if "현금 조달" in tags and tags["현금 조달"]["level"] == "급함":
        r.append((f"현금 고갈({tags['현금 조달']['note']})", 5))
    if "고점 대비 밀림" in keys:
        r.append(("고점 대비 밀림", 5))
    if ex.get("neg"):
        r.append((f"악재 뉴스 {ex['neg']}건", 6))
    d.sort(key=lambda x: -x[1])
    return d, r


def surge_scenario(it, d, r, df) -> list[dict]:
    p, ex = it["prob"], it.get("ex", {})
    ref, ref_hi = p["ref"], p["ref_hi"]
    typ = d[0][0] if d else "확률형"
    st = p.get("reg_st") or {}
    hit = st.get("hit_hi")
    res = resistances(df, ref)
    t1 = res[0] if res else ref * (1 + SURGE_REG)
    t2 = res[1] if len(res) > 1 else (ref * (1 + hit / 100) if hit else t1 * 1.2)
    why = {"숏스퀴즈형": "숏커버링이 붙으며 매물 공백 구간 가속", "호재 뉴스형": "재료 확산으로 신규 매수 유입",
           "저유통 모멘텀형": "적은 유통 물량에 매수 몰리며 슈팅", "전일 강세 연속형": "어제 강세 흐름 이어 추가 상승",
           "상장유지 부양형": "$1 회복을 노린 부양성 매수", "매집형": "매집 물량이 슈팅 구간 진입",
           "과매도 반등형": "낙폭 과대 구간에서 기술적 반등"}.get(typ, "거래량 유입 시 단기 급등")
    lines = [{"k": "근거", "t": " · ".join(x[2] for x in d[:3]) or p.get("basis", "")},
             {"k": "강세", "t": f"프리장~장초반 전일 고가 {P(ref_hi)} 돌파 + 거래량 유지 → {why}. "
                              f"1차 {P(t1)}({pct(t1, ref)}) → 2차 {P(t2)}({pct(t2, ref)})"},
             {"k": "기본", "t": f"{P(ref)}~{P(ref_hi)} 박스 등락. VWAP 지지되면 고가 재시도, 못 지키면 관망"},
             {"k": "약세", "t": f"전일 종가 {P(ref)} 이탈·거래량 감소 시 매물 출회 → 손절 참고 {P(it.get('stop'))}"}]
    if r:
        lines.append({"k": "리스크", "t": " · ".join(x[0] for x in r[:3]) + " — 급등 시 물량 출회 주의"})
    return lines


def jb_eval(it, f, df, jb) -> dict | None:
    sn = it.get("snap") or {}
    if not sn.get("reg_last") or not sn.get("prev") or df is None or not sn.get("sdate"):
        return None
    day = date.fromisoformat(sn["sdate"])
    past = df[[ts.date() < day for ts in df.index]]
    if len(past) < 21:
        return None
    avg20 = float(past["Volume"].iloc[-20:].mean())
    last, prev = sn["reg_last"], sn["prev"]
    hi, lo = sn.get("reg_hi") or last, sn.get("reg_lo") or last
    relvol = sn.get("reg_vol", 0) / avg20 if avg20 else float("nan")
    chg = (last / prev - 1) * 100
    cp = (last - lo) / (hi - lo) if hi > lo else 0.5
    ks = jbkeys(relvol, chg, last, cp)
    p10, n = jb.p(ks)
    st = jb.stats(ks)
    nxt = day + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return {"day": f"{day.month}/{day.day}", "next": f"{nxt.month}/{nxt.day}({WEEK[nxt.weekday()]})",
            "price": last, "chg": round(chg, 1), "relvol": round(relvol, 1) if relvol == relvol else None,
            "cp": round(cp, 2), "p10": None if p10 is None else round(p10 * 100, 1), "n": n,
            "base": None if jb.base is None else round(jb.base * 100, 1), "st": st,
            "done": bool(sn.get("reg_done")), "asof": sn.get("reg_time")}


def jb_scenario(it, j, d, r, df) -> list[dict]:
    st = j.get("st") or {}
    buy = j["price"]
    stop = buy * 0.92
    res = resistances(df, buy)
    t1 = res[0] if res else buy * (1 + JB_HIT)
    ev = [x[2] for x in d if not x[0].startswith(("저유통", "전일 강세"))][:2]
    lines = [{"k": "근거", "t": f"오늘 {j['chg']:+.1f}% · 거래량 {j['relvol'] or '-'}배 · 종가 위치 {j['cp'] * 100:.0f}%"
                               + (" · " + " · ".join(ev) if ev else "")},
             {"k": "매수", "t": f"마감 직전 {P(buy)} 부근 분할 (현재가 기준, {j['asof'] or '-'} KST)"},
             {"k": "익일", "t": f"갭상승 확률 {st.get('up', '-')}% · 평균 시가 갭 {st.get('gap', 0):+.1f}% · "
                              f"+{int(JB_HIT * 100)}% 터치 {j['p10']}% (평균 {j['base']}%)"},
             {"k": "강세", "t": f"프리장 갭상승 후 {P(t1)}({pct(t1, buy)}) 돌파 시 추가 상승"
                              + (f", 터지면 평균 고가 +{st['hit_hi']:.0f}%" if st.get("hit_hi") else "")},
             {"k": "약세", "t": f"시가가 매수가 아래면 미련 없이 정리 · 손절 참고 {P(stop)}(-8%)"}]
    if r:
        lines.append({"k": "리스크", "t": " · ".join(x[0] for x in r[:3]) + " — 장 마감 후 증자 공시 위험"})
    return lines


def trade_plan(it: dict, df: pd.DataFrame | None) -> dict | None:
    """워치 카드용 매매 시나리오: 눌림 진입가 · 돌파 진입가 · 손절 · 목표가 · 손익비 · 판단"""
    sn = it.get("snap") or {}
    p = it.get("price") or sn.get("price")
    if df is None or len(df) < 25 or not p:
        return None
    c, h, l = df["Close"], df["High"], df["Low"]
    prev_c = float(c.iloc[-2]) if sn.get("sdate") and str(df.index[-1].date()) == sn["sdate"] else float(c.iloc[-1])
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.iloc[-14:].median()) / p        # 중앙값: 하루 폭등·폭락 한 번에 휘둘리지 않게
    aa = min(atr, 0.30)                              # 계산용 변동폭 상한 30%
    # 지지선 후보 (현재가 아래)
    sup = {"VWAP": sn.get("vwap"), "전일 종가": prev_c, "20일선": float(c.iloc[-20:].mean()),
           "5일 저점": float(l.iloc[-5:].min()), "20일 저점": float(l.iloc[-20:].min()),
           "당일 저가": sn.get("day_lo")}
    lv = sorted({(round(v, 6), k) for k, v in sup.items() if v and p * 0.70 <= v <= p * 0.995}, reverse=True)
    merged = []                       # 3% 안쪽으로 붙은 지지선은 하나로
    for v, k in lv:
        if merged and v >= merged[-1][0] * 0.97:
            merged[-1] = (merged[-1][0], merged[-1][1] + "·" + k)
        else:
            merged.append((v, k))
    # 저항선 (현재가 위): 당일 고가, 20일 고가, 6개월 매물대
    res = sorted({round(float(x), 6) for x in [sn.get("day_hi"), float(h.iloc[-20:].max())] if x and x > p * 1.01}
                 | set(resistances(df, p)))
    brk = res[0] if res else None
    if merged:
        e1, e1k = min(merged[0][0] * 1.01, p * 0.995), merged[0][1]
    else:
        e1, e1k = p * (1 - max(0.03, aa * 0.5)), "변동폭 절반 눌림"
    if len(merged) > 1 and merged[1][0] * 1.01 >= e1 * 0.80:
        e2, e2k = merged[1][0] * 1.01, merged[1][1]
    else:                                            # 2차 지지선이 너무 멀면 1차에서 5~15% 아래
        e2, e2k = e1 * (1 - min(max(0.05, aa * 0.5), 0.15)), "추가 눌림"
    e2 = min(e2, e1 * 0.97)
    floor = merged[1][0] if len(merged) > 1 and merged[1][0] < e2 else e2
    stop = min(floor * 0.97, e2 * 0.97)
    stop = min(max(stop, e1 * 0.75), e2 * 0.97)      # 손절은 항상 2차 매수가 아래, 1차 대비 최대 -25%
    avg = (e1 + e2) / 2
    tg = [x for x in sorted(set(res) | ({it["target"]} if it.get("target") else set())) if x > avg * 1.08]
    t1 = tg[0] if tg else avg * (1 + min(max(0.15, aa * 2), 0.60))
    t2 = next((x for x in tg if x > t1 * 1.10), t1 * 1.25)
    rr = (t1 - avg) / (avg - stop) if avg > stop else None
    # 과거 급등 이력: 전일 종가 대비 장중 고가 +20% 이상 날들의 고점 상승률 중간값 (차트 '과거 급등 고점 중간' 선)
    ph = None
    try:
        g = (h / c.shift() - 1).dropna()
        sg = g[g >= 0.20]
        if len(sg):
            ph = {"n": int(len(sg)), "med": round(float(sg.median()) * 100, 1), "base": prev_c}
    except Exception:
        pass
    # 판단
    names = {t["name"]: t["level"] for t in it.get("tags", [])}
    ex = it.get("ex") or {}
    chg = it.get("chg") or 0
    vw = sn.get("vwap")
    warn = []
    if "공모 준비" in names or "ATM·공모" in names or ex.get("dilute_news"):
        warn.append("증자·ATM 물량 위험")
    if "부도 위험" in names:
        warn.insert(0, "부도·파산 위험 — 주식 휴지 될 수 있음")
    if "물량 출회" in names:
        warn.append("물량 출회 중")
    if chg >= 40 or (vw and p > vw * 1.25):
        warn.append("이미 급등 — 추격 금지")
    if chg <= -40:
        warn.append("폭락 직후 — 바닥 확인 전")
    if warn:
        verdict, lv_ = "⚠ 관망 · " + " · ".join(warn), "bad"
    elif rr is not None and rr < 1.5:
        verdict, lv_ = f"손익비 {rr:.1f} 낮음 — 눌림 ② 가격까지 기다리기", "mid"
    elif it.get("stage", 0) >= 4:
        verdict, lv_ = "눌림 분할 매수 유효 (차트 지지 확인)", "good"
    else:
        verdict, lv_ = "돌파 확인 후 진입이 안전 (차트 약함)", "mid"
    return {"e1": e1, "e1k": e1k, "e2": e2, "e2k": e2k, "brk": brk * 1.01 if brk else None, "brk_lv": brk,
            "stop": stop, "t1": t1, "t2": t2, "rr": round(rr, 1) if rr else None, "avg": avg,
            "atr": round(atr * 100, 1), "verdict": verdict, "lv": lv_, "ph": ph}


def build_candidates(items, prices, frames, jb):
    by_t = {it["t"]: it for it in items}
    # 1차 점수 (외부 조회 없이) → 상위만 뉴스·공매도 조회
    pre_s = []
    for it in items:
        p = it.get("prob") or {}
        if p.get("reg") is None:
            continue
        d, r = drivers_for(it, {}, False)
        sc = min(55, p["reg"] * 2.5) + min(15, (p.get("pre") or 0) * 0.5) + sum(x[1] for x in d) - min(25, sum(x[1] for x in r))
        pre_s.append((sc, it["t"]))
    jbs = []
    for it in items:
        j = jb_eval(it, frames.get(it["t"]), prices.get(it["t"]), jb)
        if j and j["p10"] is not None:
            it["jb"] = j
            jbs.append((j["p10"] * 2 + (j["st"].get("up", 50) - 50) * 0.5, it["t"]))
    pick = [t for _, t in sorted(pre_s, reverse=True)[:15]] + [t for _, t in sorted(jbs, reverse=True)[:12]]
    ex = {}
    for t in dict.fromkeys(pick):
        try:
            ex[t] = enrich(t)
        except Exception as e:
            log.warning("%s 뉴스·공매도 조회 실패: %s", t, e)
            ex[t] = {}
    surge, jbc = [], []
    for t in dict.fromkeys(t for _, t in sorted(pre_s, reverse=True)[:15]):
        it = by_t[t]
        it["ex"] = ex.get(t, {})
        d, r = drivers_for(it, it["ex"], False)
        p = it["prob"]
        score = min(55, p["reg"] * 2.5) + min(15, (p.get("pre") or 0) * 0.5) + sum(x[1] for x in d) - min(25, sum(x[1] for x in r))
        surge.append({"t": t, "name": it["name"], "score": int(max(0, min(100, score))),
                      "type": d[0][0] if d else "확률형", "drivers": [x[0] for x in d], "risks": [x[0] for x in r],
                      "prob": p, "price": it["price"], "chg": it["chg"],
                      "scenario": surge_scenario(it, d, r, prices.get(t)), "news": it["ex"].get("news", []),
                      "si": it["ex"].get("si"), "dtc": it["ex"].get("dtc"), "float": it.get("float")})
    surge.sort(key=lambda x: -x["score"])
    for _, t in sorted(jbs, reverse=True)[:12]:
        it, j = by_t[t], by_t[t]["jb"]
        it["ex"] = ex.get(t, {})
        d, r = drivers_for(it, it["ex"], True)
        if j["chg"] >= 10 and j["cp"] >= 0.75:
            typ = "강세 마감형"
        elif j["chg"] <= -10:
            typ = "과매도 반등형"
        elif it["ex"].get("pos"):
            typ = "재료 대기형"
        else:
            typ = d[0][0] if d else "수급형"
        st = j["st"] or {}
        score = j["p10"] * 2 + (st.get("up", 50) - 50) * 0.6 + sum(x[1] for x in d) * 0.5 - min(25, sum(x[1] for x in r))
        jbc.append({"t": t, "name": it["name"], "score": int(max(0, min(100, score))), "type": typ,
                    "drivers": [x[0] for x in d], "risks": [x[0] for x in r], "jb": j,
                    "scenario": jb_scenario(it, j, d, r, prices.get(t)), "news": it["ex"].get("news", [])})
    jbc.sort(key=lambda x: -x["score"])
    MIN_SCORE = 25                       # 이 점수 미만은 후보에서 제외
    return [c for c in surge if c["score"] >= MIN_SCORE][:SURGE_TOP], [c for c in jbc if c["score"] >= MIN_SCORE][:JB_TOP]


# ───────────────── 5-4. 예정 호재 캘린더 + 알림 성적표 ─────────────────
CAL_TOP = 60
CAL_DAYS = 14
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
PDUFA_RE = re.compile(r"PDUFA[^.]{0,120}?((?:%s)\s+\d{1,2},\s+\d{4})" % MONTHS, re.I)
BIO_RE = re.compile(r"therapeut|pharma|bio|medic|oncolog|genetic|vaccin|clinical", re.I)


def _events_for(t: str, name: str) -> list[dict]:
    out = []
    tk = yf.Ticker(t)
    try:
        cal = tk.calendar or {}
        eds = cal.get("Earnings Date") if isinstance(cal, dict) else None
        for d in (eds or [])[:1]:
            d = d if isinstance(d, date) else pd.Timestamp(d).date()
            out.append({"date": d.isoformat(), "ev": "실적 발표", "note": "서프라이즈 시 급등·급락"})
    except Exception:
        pass
    if BIO_RE.search(name or ""):
        try:
            for it in (tk.news or [])[:20]:
                c = it.get("content") or it
                text = (c.get("title") or "") + " " + (c.get("summary") or "")
                for m in PDUFA_RE.finditer(text):
                    try:
                        d = datetime.strptime(m.group(1).replace("  ", " "), "%B %d, %Y").date()
                        out.append({"date": d.isoformat(), "ev": "FDA 심사일(PDUFA)", "note": "승인 시 대형 급등 재료"})
                    except ValueError:
                        pass
        except Exception:
            pass
    return out


def build_calendar(items, surge, jbc) -> list[dict]:
    today = datetime.now(ET).date()
    cache = cache_load("cal")
    picks = [it for it in items[:CAL_TOP]]
    extra = {c["t"] for c in (surge or []) + (jbc or [])} | {it["t"] for it in items if it.get("watch")}
    picks += [it for it in items if it["t"] in extra and it not in picks]
    ev = []
    for it in picks:
        t = it["t"]
        if t not in cache:
            try:
                cache[t] = _events_for(t, it["name"])
            except Exception:
                cache[t] = []
        for e in cache[t]:
            ev.append({"t": t, "name": it["name"], **e})
    for it in items:                              # 공시 기반 기한 (모든 종목)
        for d in it.get("ddays", []):
            ev.append({"t": it["t"], "name": it["name"], "date": d["date"], "ev": d["label"],
                       "note": "기한 전 부양성 호재·병합 발표 잦음" if "회복" in d["label"] else "공시 마감 전후 증자·실적 발표"})
    seen, out = set(), []
    for e in sorted(ev, key=lambda e: (e["date"], e["t"])):
        try:
            d = date.fromisoformat(e["date"])
        except ValueError:
            continue
        k = (e["t"], e["ev"], e["date"])
        if k in seen or not (0 <= (d - today).days <= CAL_DAYS):
            continue
        seen.add(k)
        e["d"] = (d - today).days
        e["label"] = f"{d.month}/{d.day}({WEEK[d.weekday()]})"
        out.append(e)
    return out


def scorecard() -> dict:
    try:
        st = json.loads((ROOT / "state.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    logs = st.get("alog", [])
    done = [e for e in logs if e.get("max_gain") is not None]

    def agg(xs):
        g = sorted(e["max_gain"] for e in xs)
        if not g:
            return None
        dd = [e["min_gain"] for e in xs if e.get("min_gain") is not None]
        return {"n": len(g), "hit10": round(sum(x >= 10 for x in g) / len(g) * 100), "hit20": round(sum(x >= 20 for x in g) / len(g) * 100),
                "avg": round(sum(g) / len(g), 1), "med": g[len(g) // 2], "dd": round(sum(dd) / len(dd), 1) if dd else None}
    rows = []
    for k in sorted({e["kind"] for e in done}):
        a = agg([e for e in done if e["kind"] == k])
        if a:
            rows.append({"k": k, **a})
    for g in ("S", "A", "B"):
        a = agg([e for e in done if e["kind"] == "촉매" and e.get("grade") == g])
        if a:
            rows.append({"k": f"촉매 {g}등급", **a})
    a = agg([e for e in done if e["kind"] == "점화" and e.get("combo")])
    if a:
        rows.append({"k": "점화(재료+수급)", **a})
    recent = []
    for e in reversed(logs[-40:]):
        recent.append({"t": e["t"], "k": e["kind"] + (f" {e['grade']}" if e.get("grade") else ""),
                       "at": datetime.fromisoformat(e["at"]).astimezone(KST).strftime("%m/%d %H:%M"),
                       "price": e["price"], "max": e.get("max_gain"), "min": e.get("min_gain")})
    return {"rows": rows, "recent": recent, "pending": sum(1 for e in logs if e.get("max_gain") is None and not e.get("checked"))}


# ───────────────── 6. AI 종합판단 (선택) ─────────────────
_groq = {"model": None, "used": 0, "off": False, "spent": 0.0}
T0 = time.time()
RUN_BUDGET = 22 * 60          # 한 번 실행 최대 22분 — 넘으면 남은 작업은 다음 실행으로 (30분 주기 겹침 방지)
AI_BUDGET = 6 * 60            # AI 호출에 쓰는 최대 시간


def time_left() -> float:
    return RUN_BUDGET - (time.time() - T0)


def _groq_model() -> str | None:
    if _groq["model"]:
        return _groq["model"]
    if GROQ_MODEL:
        _groq["model"] = GROQ_MODEL
        return GROQ_MODEL
    try:
        ids = [m["id"] for m in http.get("https://api.groq.com/openai/v1/models", timeout=20,
                                         headers={"Authorization": f"Bearer {GROQ_KEY}"}).json().get("data", [])]
        for want in GROQ_PREFER:
            hit = next((i for i in ids if want in i and "guard" not in i), None)
            if hit:
                _groq["model"] = hit
                log.info("Groq 모델: %s", hit)
                return hit
    except Exception as e:
        log.warning("Groq 모델 목록 실패: %s", e)
    return None


def llm(prompt: str, max_tokens: int = 600) -> str:
    """Anthropic 키가 있으면 Claude, 없으면 Groq(무료). 둘 다 없으면 빈 문자열"""
    if ANTHROPIC_KEY:
        try:
            r = http.post("https://api.anthropic.com/v1/messages", timeout=90,
                          headers={"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01",
                                   "content-type": "application/json"},
                          json={"model": AI_MODEL, "max_tokens": max_tokens,
                                "messages": [{"role": "user", "content": prompt}]})
            return "".join(b.get("text", "") for b in r.json().get("content", [])).strip()
        except Exception as e:
            log.warning("Claude 실패: %s", e)
            return ""
    if GROQ_KEY and not _groq["off"] and _groq["used"] < AI_PER_RUN and _groq["spent"] < AI_BUDGET \
            and time_left() > 120:
        model = _groq_model()
        if not model:
            return ""
        _groq["used"] += 1
        t_start = time.time()
        for attempt in range(2):
            try:
                r = http.post("https://api.groq.com/openai/v1/chat/completions", timeout=90,
                              headers={"Authorization": f"Bearer {GROQ_KEY}", "Content-Type": "application/json"},
                              json={"model": model, "max_tokens": max_tokens, "temperature": 0.3,
                                    "messages": [{"role": "system", "content": "너는 미국 소형주 공시 분석가다. 반드시 한국어로만 답한다."},
                                                 {"role": "user", "content": prompt}]})
                if r.status_code == 429:
                    wait = float(r.headers.get("retry-after", 10) or 10)
                    if wait > 15 or attempt:                # 한도 소진 → 이번 실행은 AI 끔
                        log.warning("Groq 한도 도달 — 이번 실행은 AI 생략 (%ss)", wait)
                        _groq["off"] = True
                        break
                    time.sleep(wait)
                    continue
                if r.status_code >= 400:
                    log.warning("Groq 오류 %s: %s", r.status_code, r.text[:150])
                    _groq["off"] = r.status_code in (401, 403)
                    break
                txt = r.json()["choices"][0]["message"]["content"].strip()
                _groq["spent"] += time.time() - t_start
                time.sleep(2.2)                    # 분당 30회 한도
                return re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
            except Exception as e:
                log.warning("Groq 실패: %s", e)
                time.sleep(3)
    return ""


def ai_summary(item: dict, df=None) -> str:
    """카드용 AI 종합 판단 — 목적·시나리오·가격대·리스크·확인할 것"""
    if not (ANTHROPIC_KEY or GROQ_KEY):
        return ""
    c = cache_load("aisum2")
    key = item["t"] + ":" + (item["filings"][0]["date"] if item.get("filings") else "")
    if key in c:
        return c[key]
    price = item["price"] or 0
    sh = item.get("sh") or {}
    fl = item.get("float")
    facts = {
        "티커": item["t"], "회사": item["name"], "현재가": price, "오늘등락%": item.get("chg"),
        "시총": item.get("mcap"), "발행주식": sh.get("now"), "유통주식": fl, "주식수증가%(5개월+)": sh.get("growth"),
        "현금": item.get("cash"), "월소진": item.get("burn"), "런웨이개월": item.get("runway"),
        "자기자본": item.get("equity"),
        "부양동기태그": [f"{t['name']}({t['level']}) {t.get('note', '')}" for t in item["tags"]],
        "기한": [f"{d['label']} {d['date']} D-{d['d']}" for d in item.get("ddays", [])],
        "최근공시": [f"{f['date']} {f['form']} {f.get('items', '')} {f.get('ko', '')}" for f in item["filings"][:15]],
        "오늘신호": [x["k"] + ": " + x["t"] for x in (item.get("snap") or {}).get("signals", [])],
        "차트단계": f"{item.get('stage')}/5 {item.get('stage_name')}",
        "급등확률": {k: (item.get("prob") or {}).get(k) for k in ("reg", "reg_base", "pre", "pre_base", "basis")},
    }
    if fl and price:
        facts["공모유통시총"] = round(fl * price)
        facts["babyshelf"] = fl * price < 75e6
        facts["babyshelf탈출가"] = round(75e6 / fl, 4)
    if sh.get("now") and price and sh["now"] * price < 35e6:
        facts["MVLS($35M)도달가"] = round(35e6 / sh["now"], 4)
    if df is not None and len(df) > 30:
        try:
            sp = report.spike(df, fl, item["filings"])
            if sp:
                facts["거래량폭발"] = {k: sp[k] for k in ("date", "x", "chg", "fade", "turn", "turn7", "filing", "verdict")}
            facts["20일저가"] = round(float(df["Low"].iloc[-20:].min()), 4)
            facts["6개월고가"] = round(float(df["High"].iloc[-126:].max()), 4)
            above = df["High"].iloc[-126:]
            above = above[above > price * 1.05]
            if len(above):
                facts["다음저항"] = round(float(above.min()), 4)
        except Exception:
            pass
    prompt = (
        "너는 미국 나스닥 소형주(펌핑·희석) 전문 분석가다. 아래 데이터만 근거로 한국어로 분석하라.\n"
        "맨 첫 줄은 반드시 다음 형식 한 줄: 관점=긍정|중립|부정; 점수=0~100; 확신=높음|보통|낮음; 한줄=(20자 내외 결론)\n"
        "  - 관점은 '앞으로 며칠 안에 단기 급등이 나올 가능성 대비 설거지·희석 위험'을 저울질한 AI 자신의 시각이다.\n"
        "그다음 형식(각 항목 제목 그대로, 항목마다 1~3문장, 숫자·날짜·가격을 구체적으로):\n"
        "🧠 AI 관점: 왜 그렇게 보는지, 무엇이 바뀌면 관점이 바뀌는지\n"
        "🎯 핵심 목적: 현금조달/상장유지/물량출회/병합 중 무엇이 주 목적인지와 근거\n"
        "📈 상승 시나리오: 띄운다면 어디까지(가격·%)와 계기(재료·기한)\n"
        "📉 하락·설거지 시나리오: 조달·출회가 나오면 어떻게 되는지, 경고 신호\n"
        "🧱 가격대: 지지·손절 참고가, 저항·목표가\n"
        "⚠️ 리스크: 희석·런웨이·상폐 위험\n"
        "🔍 확인할 공시: 다음에 확인해야 할 공시나 이벤트\n"
        "규칙: 데이터에 없는 사실은 지어내지 말고 '확인 필요'라고 써라. 매수·매도 권유 문장은 쓰지 마라.\n\n"
        + json.dumps(_clean(facts), ensure_ascii=False, default=str)[:9000])
    txt = llm(prompt, 1000)
    if txt:
        c[key] = txt
    return txt


def ai_view(txt: str) -> tuple[dict | None, str]:
    """첫 줄 '관점=..; 점수=..; 확신=..; 한줄=..' 을 뽑아내고 본문과 분리"""
    if not txt:
        return None, ""
    lines = txt.strip().splitlines()
    for i, ln in enumerate(lines[:3]):
        if "관점" in ln and "점수" in ln:
            d = {}
            for part in re.split(r"[;|·]\s*(?=[가-힣]+\s*=)", ln.replace("*", "")):
                if "=" in part:
                    k, v = part.split("=", 1)
                    d[k.strip()] = v.strip()
            view = {"stance": next((x for x in ("긍정", "중립", "부정") if x in d.get("관점", "")), "중립"),
                    "score": int(m.group()) if (m := re.search(r"\d+", d.get("점수", ""))) else None,
                    "conf": d.get("확신", ""), "line": d.get("한줄", "").strip(" ()")}
            return view, "\n".join(lines[:i] + lines[i + 1:]).strip()
    return None, txt


# ───────────────── 6-2. 하루 캐시 (30분 갱신 시 큰 데이터 재다운로드 방지) ─────────────────
_CACHE: dict = {}
CALENDAR: list = []
PRED: dict = {}
FS_ALL: dict = {}
PRICES: dict = {}
REPORTS: list = []
REPORT_MAX = 90
FACT_KEYS = ["ClassOfWarrantOrRightOutstanding", "ClassOfWarrantOrRightExercisePriceOfWarrantsOrRights1",
             "ClassOfWarrantOrRightExercisePriceOfWarrantsOrRights",
             "ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsOutstandingNumber",
             "ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsOutstandingWeightedAverageExercisePrice",
             "ShareBasedCompensationArrangementByShareBasedPaymentAwardEquityInstrumentsOtherThanOptionsNonvestedNumber",
             "PreferredStockSharesOutstanding", "ConvertibleNotesPayableCurrent", "ConvertibleNotesPayable",
             "ConvertibleDebtCurrent", "ConvertibleDebtNoncurrent", "Revenues",
             "RevenueFromContractWithCustomerExcludingAssessedTax", "NetIncomeLoss"]


def facts_cached(cik) -> dict:
    """SEC companyfacts 중 필요한 항목만 하루 캐시"""
    if not cik:
        return {}
    c = cache_load("facts")
    if cik not in c:
        d = sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json") or {}
        g = d.get("facts", {}).get("us-gaap", {})
        c[cik] = {"facts": {"us-gaap": {k: {"units": g[k].get("units", {})} for k in FACT_KEYS if k in g}}}
    return c[cik]


def profile_cached(t) -> dict:
    c = cache_load("prof")
    p = c.get(t)
    if p and p.get("summary_ko") and not HANGUL.search(p["summary_ko"]):
        p["summary_ko"] = translate_ko(p["summary_ko"])        # 지난번 번역 실패분 재시도
    if t not in c:
        try:
            c[t] = report.profile(t, translate_ko)
        except Exception as e:
            log.warning("%s 프로필 실패: %s", t, e)
            c[t] = {"inst": [], "insiders": []}
    return c[t]


def report_ai(rep: dict) -> str:
    if not (ANTHROPIC_KEY or GROQ_KEY):
        return ""
    c = cache_load("rai")
    key = rep["t"] + ":" + (rep["timeline"][0]["date"] if rep["timeline"] else "")
    if key in c:
        return c[key]
    facts = {k: rep.get(k) for k in ("t", "name", "price", "mcap", "shares", "float", "growth", "spike", "baby",
                                     "raises", "runway", "purposes", "events", "insiders", "inst")}
    facts["dil"] = rep["dil"]["rows"]
    facts["filings"] = [x["t"] for x in rep["timeline"][:15]]
    prompt = ("미국 소형주 분석가로서 아래 SEC·시세 데이터만 근거로 '종합 판단'을 한국어 4~6문장으로 써라. "
              "현금 조달·상장 유지·물량 출회 중 무엇이 핵심 목적인지, 펌핑 후 조달(희석) 시나리오, 확인이 필요한 공시를 "
              "구체적 날짜·금액·가격으로 적어라. 데이터에 없는 사실은 지어내지 말고 '확인 필요'라고 써라. 매수 권유 금지.\n"
              + json.dumps(_clean(facts), ensure_ascii=False, default=str)[:12000])
    txt = llm(prompt, 700)
    if txt:
        c[key] = txt                               # 실패하면 저장 안 함 → 다음 실행에 재시도
    return txt


def write_reports(items, surge, jbc) -> list[str]:
    by_t = {it["t"]: it for it in items}
    pick = [it["t"] for it in items[:60]] + [it["t"] for it in items if it.get("watch")]
    pick += [c["t"] for c in (surge or []) + (jbc or [])] + [d["t"] for d in DILUTION[:20]]
    pick = [t for t in dict.fromkeys(pick) if t in by_t][:REPORT_MAX]
    out_dir = OUT.parent / "r"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = []
    for t in pick:
        if time_left() < 180:
            log.warning("시간 예산 소진 — 리포트 %d개에서 중단 (나머지는 다음 실행)", len(done))
            break
        it = by_t[t]
        try:
            rep = report.build(it, PRICES.get(t), FS_ALL.get(t, []), facts_cached(it.get("cik")),
                               profile_cached(t), CALENDAR, classify_filing)
            ai = report_ai(rep)
            if ai:
                rep["verdict"], rep["ai"] = ai, True
            (out_dir / f"{t}.json").write_text(json.dumps(_clean(rep), ensure_ascii=False, default=str),
                                               encoding="utf-8")
            done.append(t)
        except Exception as e:
            log.warning("%s 리포트 실패: %s", t, e)
    tpl = ROOT / "report_template.html"
    if tpl.exists():
        (OUT.parent / "r.html").write_text(tpl.read_text(encoding="utf-8"), encoding="utf-8")
    save_caches()
    log.info("상세 리포트 %d개", len(done))
    return done
FEED: list = []
DILUTION: list = []


def _sess_info() -> dict:
    """마지막 거래일 — 휴장일(추수감사절 등)·주말·장 열기 전엔 '오늘' 대신 그 날짜로 표시"""
    try:
        last = max(df.index[-1].date() for df in list(PRICES.values())[:80] if len(df))
    except Exception:
        return {}
    now = datetime.now(ET)
    old = last < now.date() and not (now.weekday() < 5 and now.time() >= dtime(4, 0) and now.date() not in _HOLI)
    return {"sess_day": f"{last.month}/{last.day}", "sess_old": bool(last < now.date() and (old or now.date() in _HOLI))}


_HOLI = {date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25), date(2026, 6, 19),
         date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
         date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31), date(2027, 6, 18),
         date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24)}   # 미국 증시 휴장일


def _cday() -> str:
    return datetime.now(ET).date().isoformat()


def cache_load(name: str):
    if name not in _CACHE:
        try:
            obj = pickle.loads((CACHE / f"{name}.pkl").read_bytes())
            _CACHE[name] = obj["data"] if obj.get("day") == _cday() else {}
        except Exception:
            _CACHE[name] = {}
    return _CACHE[name]


def save_caches():
    CACHE.mkdir(exist_ok=True)
    for name, data in _CACHE.items():
        try:
            (CACHE / f"{name}.pkl").write_bytes(pickle.dumps({"day": _cday(), "data": data}))
        except Exception as e:
            log.warning("캐시 저장 실패 %s: %s", name, e)


def cache_get(name, fn):
    c = cache_load(name)
    if not c:
        c.update(fn() or {})
    return c


def daily_cached(tickers):
    c = cache_load("daily")
    miss = [t for t in tickers if t not in c]
    if miss:
        got = daily(miss)
        c.update(got)
        # 대부분 실패(야후 차단·일시 오류)면 '없음'으로 저장하지 않고 다음 실행에서 다시 받음
        if len(got) >= len(miss) * 0.5:
            for t in miss:
                c.setdefault(t, None)
        else:
            log.warning("일봉 다운로드 %d/%d만 성공 — 실패분은 다음 실행에서 재시도", len(got), len(miss))
    log.info("일봉 캐시 %d · 새로 받음 %d", len(tickers) - len(miss), len(miss))
    return {t: c[t] for t in tickers if c.get(t) is not None}


def premarket_highs_cached(tickers):
    c = cache_load("prehi")
    miss = [t for t in tickers if t not in c]
    if miss:
        c.update(premarket_highs(miss))
        for t in miss:
            c.setdefault(t, None)
    return {t: c[t] for t in tickers if c.get(t) is not None}


def sec_cached(cik):
    if not cik:
        return [], {}
    c = cache_load("sec3")
    if cik not in c:
        c[cik] = (filings(cik), financials(cik))
    return c[cik]


# ───────────────── 7. 조립 ─────────────────
FILING_FORMS = ("8-K", "8-K/A", "424B5", "424B4", "424B3", "S-1", "S-1/A", "S-3", "S-3/A", "F-1", "F-3",
                "EFFECT", "DEF 14A", "PRE 14A", "NT 10-Q", "NT 10-K", "10-Q", "10-K", "6-K",
                "SC 13D", "SC 13D/A", "SC 13G")

# ── 공시 호재·악재 분류 ──
ITEM_KO = {"1.01": ("호재", "주요 계약 체결"), "2.01": ("호재", "인수·합병 완료"), "1.02": ("악재", "계약 해지"),
           "1.03": ("악재", "파산"), "2.02": ("중립", "실적 발표"), "2.04": ("악재", "채무 조기상환 사유"),
           "3.01": ("악재", "상장 규정 미달 통지"), "3.02": ("악재", "미등록 주식 발행(희석)"),
           "3.03": ("주의", "주주 권리 변경"), "4.01": ("주의", "감사인 교체"), "4.02": ("악재", "과거 재무제표 신뢰 불가"),
           "5.02": ("주의", "임원 변동"), "5.03": ("주의", "정관 변경(병합 가능)"), "5.07": ("중립", "주총 결과"),
           "7.01": ("중립", "IR·보도자료"), "8.01": ("중립", "기타 중요 공시")}
FORM_SIDE = {"424B5": ("악재", "ATM·공모 설명서 (희석)"), "424B4": ("악재", "공모가 확정 (희석)"),
             "424B3": ("악재", "재판매 등록 (물량 출회)"), "S-1": ("악재", "증권신고서 (공모 준비)"),
             "S-1/A": ("악재", "증권신고서 정정 (공모 임박)"), "F-1": ("악재", "증권신고서 (해외기업 공모)"),
             "S-3": ("주의", "선반등록 Shelf (언제든 증자 가능)"), "S-3/A": ("주의", "Shelf 정정"),
             "F-3": ("주의", "선반등록 Shelf (해외기업)"), "EFFECT": ("주의", "신고서 효력 발생 — 곧 발행 가능"),
             "NT 10-Q": ("악재", "분기보고 지연"), "NT 10-K": ("악재", "연간보고 지연"),
             "SC 13D": ("호재", "5% 이상 지분 취득 (경영 참여 목적)"), "SC 13D/A": ("주의", "대주주 지분 변동"),
             "SC 13G": ("중립", "5% 이상 보유 보고"), "PRE 14A": ("주의", "주총 안건 (병합·증자 승인 가능)"),
             "DEF 14A": ("중립", "주총 위임장"), "10-Q": ("중립", "분기보고서"), "10-K": ("중립", "연간보고서"),
             "6-K": ("중립", "해외기업 수시공시")}
SIDE_RANK = {"악재": 3, "주의": 2, "호재": 1, "중립": 0}


def classify_filing(f: dict) -> tuple[str, str]:
    form = f["form"]
    if form.startswith("8-K"):
        its = [i.strip() for i in f.get("items", "").split(",") if i.strip() and i.strip() != "9.01"]
        labs = [ITEM_KO.get(i, ("중립", f"Item {i}")) for i in its]
        if "1.01" in its and "3.02" in its:
            return "악재", "증자 계약 체결 (주식·워런트 발행)"
        if not labs:
            return "중립", "수시공시"
        side = max((x[0] for x in labs), key=lambda v: SIDE_RANK[v] if v != "호재" else 1.5)
        return side, " · ".join(dict.fromkeys(x[1] for x in labs))
    return FORM_SIDE.get(form, ("중립", form))


FEED_DAYS = 10


def build_feed(items) -> list[dict]:
    cutoff = (datetime.now(KST).date() - timedelta(days=FEED_DAYS)).isoformat()
    out = []
    for it in items:
        for f in it.get("filings", []):
            if f["date"] < cutoff:
                continue
            side, label = classify_filing(f)
            if side == "중립" and f["form"] in ("10-Q", "10-K", "DEF 14A", "6-K"):
                continue
            out.append({"t": it["t"], "name": it["name"], "date": f["date"], "form": f["form"], "side": side,
                        "label": label, "url": f["url"], "price": it["price"], "chg": it.get("chg"), "mcap": it.get("mcap")})
    out.sort(key=lambda x: (x["date"], SIDE_RANK[x["side"]]), reverse=True)
    return out[:200]


def build_dilution(items) -> list[dict]:
    today = datetime.now(KST).date()
    out = []
    for it in items:
        fs = it.get("filings", [])

        def recent(forms, days, item=None):
            for f in fs:
                if f["form"] in forms and (today - date.fromisoformat(f["date"])).days <= days \
                        and (item is None or item in f.get("items", "")):
                    return f
            return None
        flags, score, last = [], 0, None
        for forms, days, item, pts, lab in [
            (("424B5", "424B4"), 120, None, 3, "ATM·공모 진행"),
            (("S-1", "S-1/A", "F-1"), 120, None, 3, "공모 준비(S-1)"),
            (("8-K", "8-K/A"), 180, "3.02", 2, "미등록 발행"),
            (("424B3",), 180, None, 2, "재판매 물량"),
            (("EFFECT",), 60, None, 1, "신고서 효력"),
            (("S-3", "S-3/A", "F-3"), 3 * 365, None, 1, "Shelf 보유"),
        ]:
            f = recent(forms, days, item)
            if f:
                flags.append(lab)
                score += pts
                last = max(last or f["date"], f["date"])
        rw = it.get("runway")
        if rw is not None and rw < 6:
            score += 2; flags.append(f"현금 {rw:.1f}개월")
        elif rw is not None and rw < 12:
            score += 1; flags.append(f"현금 {rw:.0f}개월")
        sh = it.get("sh") or {}
        g = sh.get("growth")
        if g is not None:
            if g >= 100:
                score += 3
            elif g >= 30:
                score += 2
            elif g >= 10:
                score += 1
        if any(t["name"] in ("병합", "병합 이력") for t in it["tags"]):
            score += 1; flags.append("병합")
        if score < 2:
            continue
        out.append({"t": it["t"], "name": it["name"], "price": it["price"], "chg": it.get("chg"),
                    "score": score, "risk": "높음" if score >= 6 else "중간" if score >= 4 else "낮음",
                    "flags": flags, "growth": g, "sh_now": sh.get("now"), "sh_prev_date": sh.get("prev_date"),
                    "sh_date": sh.get("now_date"), "runway": rw, "last": last, "float": it.get("float")})
    out.sort(key=lambda x: (-x["score"], -(x["growth"] or 0)))
    return out[:80]


def analyze() -> list[dict]:
    today = datetime.now(KST).date()
    uni = universe()
    if not uni:
        return [], [], []
    tickers = [u["t"] for u in uni]
    prices = daily_cached(tickers)
    PRICES.update(prices)
    save_caches()                                   # 중간에 끊겨도 받은 데이터는 남김
    mins = intraday(tickers)
    MINS.update(mins)
    log.info("일봉 %d · 1분봉 %d", len(prices), len(mins))
    frames = {t: tech_frame(df) for t, df in prices.items()}
    stats = similar_stats(frames)
    target = target_session()
    pre_hi = premarket_highs_cached(tickers)
    save_caches()
    reg_m, pre_m, jb_m = build_models(frames, pre_hi, target)
    ciks = cache_get("cik", cik_map)
    items = []
    for u in uni:
        t = u["t"]
        try:
            df = prices.get(t)
            snap = snapshot(u, df, mins.get(t))
            price = snap["price"] or u["price"] or 0
            cik = ciks.get(t)
            fs, fin = sec_cached(cik)
            FS_ALL[t] = fs
            tags, ddays, raw = motive_tags(price, u["float"], fs, fin, df, today)
            dist = distress_flags(fs, fin, u["mcap"], today)
            if dist:
                tags.insert(0, {"name": "부도 위험", "level": "위험", "note": " · ".join(dist)})
            stg = int(frames[t]["stage"].iloc[-1]) if t in frames else 0
            st = stats.get(stg, {})
            mult = st.get("median")
            stop = float(df["Low"].iloc[-5:].min() * 0.97) if df is not None else None
            total = round(0.45 * strength(raw) * 20 + 0.35 * stg * 20 + 0.20 * st.get("hit20", 0), 1)
            if dist:                      # 부도 위험은 순위 맨 아래로
                total = round(total - 60, 1)
            items.append({
                "t": t, "name": u["name"], "price": price, "chg": snap["chg"], "mcap": u["mcap"],
                "float": u["float"], "cik": cik, "watch": bool(u.get("watch")),
                "strength": strength(raw), "raw": raw,
                "runway": fin.get("runway"), "cash": fin.get("cash"), "burn": fin.get("burn"),
                "equity": fin.get("equity"), "sh": fin.get("sh"), "tags": tags, "ddays": ddays,
                "stage": stg, "stage_name": STAGE_NAME[stg],
                "checks": {k: bool(frames[t][k].iloc[-1]) for k in ("ma20", "lows", "upvol", "liq", "cool")}
                if t in frames else {},
                "similar": st, "target": price * mult if mult and mult > 1.02 else None, "stop": stop, "total": total,
                "snap": snap, "prob": predict(frames.get(t), reg_m, pre_m, target, snap),
                "filings": [dict(f, ko=FORM_KO.get(f"{f['form']}:{f['items'][:4]}" if f["form"] == "8-K"
                                                   else f["form"], "")) for f in fs if f["form"] in FILING_FORMS][:20],
                "ai": "",
            })
        except Exception as e:
            log.warning("%s 분석 실패: %s", t, e)
    items.sort(key=lambda x: x["total"], reverse=True)
    surge, jbc = build_candidates(items, prices, frames, jb_m)
    for it in items:
        try:
            it["trade"] = trade_plan(it, prices.get(it["t"]))
        except Exception as e:
            log.warning("%s 매매 시나리오 실패: %s", it["t"], e)
    global CALENDAR, FEED, DILUTION
    for name, fn in (("캘린더", lambda: build_calendar(items, surge, jbc)), ("공시", lambda: build_feed(items)),
                     ("희석", lambda: build_dilution(items))):
        try:
            val = fn()
            if name == "캘린더":
                CALENDAR = val
            elif name == "공시":
                FEED = val
            else:
                DILUTION = val
        except Exception as e:
            log.warning("%s 실패: %s", name, e)
    save_caches()
    return items, surge, jbc


# ───────────────── 7-1. 심층 분석 (진입 판단·희석 물량·현금 조달·이벤트·보유자) ─────────────────
DEEP_TOP = 15                 # 이번 실행에서 심층 분석할 종목 수 (구조·보유자)
DEEP_LLM_NEW = 5              # 이번 실행에서 새로 AI가 공시를 읽을 종목 수 (나머지는 저장된 결과 재사용)
DEEP_BUDGET = 5 * 60
_PC: dict = {}


def pcache(name: str) -> dict:
    """날짜와 무관하게 계속 쓰는 캐시 (공시는 한 번 나오면 안 바뀜)"""
    if name not in _PC:
        try:
            _PC[name] = json.loads((CACHE / f"p_{name}.json").read_text(encoding="utf-8"))
        except Exception:
            _PC[name] = {}
    return _PC[name]


def pcache_save():
    CACHE.mkdir(exist_ok=True)
    for name, data in _PC.items():
        try:
            (CACHE / f"p_{name}.json").write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
        except Exception as e:
            log.warning("영구 캐시 저장 실패 %s: %s", name, e)


def sec_text(url: str, limit: int = 2_000_000) -> str:
    global _last_sec
    wait = 0.12 - (time.time() - _last_sec)
    if wait > 0:
        time.sleep(wait)
    _last_sec = time.time()
    try:
        r = http.get(url, headers=SEC_UA, timeout=30)
        return r.text[:limit] if r.status_code == 200 else ""
    except Exception as e:
        log.warning("SEC 원문 실패: %s", e)
        return ""


def html_to_text(h: str) -> str:
    h = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", h)
    h = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", h)
    h = re.sub(r"<[^>]+>", " ", h)
    h = (h.replace("&nbsp;", " ").replace("&#160;", " ").replace("&amp;", "&").replace("&#8217;", "'")
         .replace("&#8220;", '"').replace("&#8221;", '"'))
    return re.sub(r"[ \t\r\f\v]+", " ", h)


DIL_WORDS = ("warrant", "convertible", "preferred", "pre-funded", "purchase agreement", "equity line",
             "at-the-market", "at the market", "sales agreement", "elco", "eloc", "conversion price",
             "exercise price", "registered direct", "private placement", "pipe", "promissory note")


def pick_paras(text: str, cap: int) -> str:
    out, n = [], 0
    for p in re.split(r"\n\s*\n|\n", text):
        p = p.strip()
        if 60 < len(p) < 2500 and any(w in p.lower() for w in DIL_WORDS):
            out.append(p)
            n += len(p)
            if n > cap:
                break
    return "\n".join(out)[:cap]


def _acc(url: str) -> str:
    m = re.search(r"/data/\d+/(\d{18})/", url)
    return m.group(1) if m else url


def owner_info(f: dict, issuer: str) -> dict | None:
    """Form 4·144·13D/G 하나 → {이름, 역할, 매수·매도, 지분} (접수번호별 영구 캐시)"""
    c = pcache("owners")
    acc = _acc(f["url"])
    if acc in c:
        return c[acc]
    cik = re.search(r"/data/(\d+)/", f["url"]).group(1)
    dashed = f"{acc[:10]}-{acc[10:12]}-{acc[12:]}"
    hdr = html_to_text(sec_text(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{dashed}-index-headers.html", 60000))
    names, sec_ = [], ""
    for m in re.finditer(r"(SUBJECT COMPANY|ISSUER|REPORTING-OWNER|FILED BY|FILER):|COMPANY CONFORMED NAME:\s*([^\n]+)", hdr):
        if m.group(1):
            sec_ = m.group(1)
        elif sec_ in ("REPORTING-OWNER", "FILED BY"):
            names.append(re.split(r"\s{2,}", m.group(2).strip())[0])
    iss = (issuer or "").lower()[:10]
    names = [n for n in dict.fromkeys(names) if n and not (iss and n.lower().startswith(iss))]
    res = {"form": f["form"], "date": f["date"], "name": names[0] if names else "", "url": f["url"]}
    if f["form"] in ("4", "4/A"):
        raw = sec_text(re.sub(r"/xslF345X\d+/", "/", f["url"]), 400000)
        res["name"] = (re.search(r"<rptOwnerName>\s*([^<]+)", raw) or [None, res["name"]])[1].strip()
        role = []
        if re.search(r"<isDirector>\s*(1|true)", raw):
            role.append("이사")
        if re.search(r"<isOfficer>\s*(1|true)", raw):
            role.append((re.search(r"<officerTitle>\s*([^<]+)", raw) or [None, "임원"])[1].strip()[:20])
        if re.search(r"<isTenPercentOwner>\s*(1|true)", raw):
            role.append("10% 대주주")
        res["role"] = " · ".join(role)
        buy = sell = 0.0
        px = []
        for tx in re.findall(r"<nonDerivativeTransaction>(.*?)</nonDerivativeTransaction>", raw, re.S):
            code = (re.search(r"<transactionCode>\s*(\w)", tx) or [None, ""])[1]
            sh = re.search(r"<transactionShares>\s*<value>\s*([\d.]+)", tx)
            pr = re.search(r"<transactionPricePerShare>\s*<value>\s*([\d.]+)", tx)
            if not sh:
                continue
            if code == "P":
                buy += float(sh.group(1))
            elif code == "S":
                sell += float(sh.group(1))
            if pr and code in "PS":
                px.append(float(pr.group(1)))
        after = re.findall(r"<sharesOwnedFollowingTransaction>\s*<value>\s*([\d.]+)", raw)
        res.update({"buy": buy, "sell": sell, "px": round(sum(px) / len(px), 4) if px else None,
                    "own": float(after[-1]) if after else None})
    elif "13" in f["form"]:
        raw = sec_text(f["url"], 400000)
        m = re.search(r"<percentOfClass>\s*([\d.]+)", raw) or \
            re.search(r"(?is)percent\s+of\s+class.{0,400}?([\d.]+)\s*%", html_to_text(raw))
        res["pct"] = float(m.group(1)) if m else None
        res["role"] = "대주주(경영 참여 목적)" if "13D" in f["form"] else "5% 이상 보유"
    elif f["form"].startswith("144"):
        raw = sec_text(f["url"], 200000)
        m = re.search(r"<noOfUnitsSold>\s*([\d.]+)", raw)
        res["sell_plan"] = float(m.group(1)) if m else None
        res["role"] = "매도 예정 신고(144)"
    c[acc] = res
    return res


OWNER_FORMS = ("4", "4/A", "144", "SC 13D", "SC 13D/A", "SC 13G", "SC 13G/A",
               "SCHEDULE 13D", "SCHEDULE 13D/A", "SCHEDULE 13G", "SCHEDULE 13G/A")


def holders(fs: list, issuer: str, today: date) -> list[dict]:
    recent = [f for f in fs if f["form"] in OWNER_FORMS and days_ago(f["date"], today) <= 365][:14]
    by = {}
    for f in recent:
        try:
            o = owner_info(f, issuer)
        except Exception as e:
            log.warning("보유자 공시 실패: %s", e)
            continue
        if not o or not o.get("name"):
            continue
        k = o["name"].upper()
        h = by.setdefault(k, {"name": o["name"], "role": "", "pct": None, "buy": 0.0, "sell": 0.0, "plan": 0.0,
                              "own": None, "last": o["date"], "forms": [], "url": o["url"]})
        h["role"] = h["role"] or o.get("role", "")
        if o.get("pct") is not None and h["pct"] is None:
            h["pct"] = o["pct"]
        if o.get("own") is not None and h["own"] is None:
            h["own"] = o["own"]
        h["buy"] += o.get("buy") or 0
        h["sell"] += o.get("sell") or 0
        h["plan"] += o.get("sell_plan") or 0
        h["forms"].append(f"{o['form']} {o['date'][5:]}")
    out = []
    for h in by.values():
        if h["sell"] > h["buy"] or h["plan"]:
            h["act"] = "매도 중"
        elif h["buy"] > 0:
            h["act"] = "매수"
        else:
            h["act"] = "보유"
        h["forms"] = h["forms"][:3]
        out.append(h)
    out.sort(key=lambda h: (-(h["pct"] or 0), -(h["sell"] + h["buy"])))
    return out[:8]


DEEP_PROMPT = """다음은 미국 소형주 {t} ({name})의 최근 SEC 공시 발췌다. 주가를 누를 수 있는 희석 물량(워런트·전환우선주·전환사채·사전납입워런트(PFW)·ELOC·ATM 등)과 회사 상황을 뽑아라.
반드시 아래 JSON 하나만 출력하라. 공시에 없는 값은 null, 지어내지 마라. 수량은 주식 수(숫자), 가격은 달러(숫자).
{{"biz":"사업과 최근 변화(피벗·인수·매출 유무) 한국어 1~2문장",
 "inst":[{{"kind":"워런트|전환우선주|전환사채|PFW|ELOC|기타","holder":"보유자/계약 상대(모르면 빈칸)","qty":숫자 또는 null,"price":숫자 또는 null,"locked":true/false(락업·주총승인 전·미등록이라 당장 못 팔면 true),"note":"만기·조정 조항 등 한국어 짧게"}}],
 "eloc":{{"active":true/false,"size":"총 한도 예: $50M","terms":"가격 산정 방식 한국어 짧게"}},
 "atm":{{"active":true/false,"size":"예: $10M","agent":"주관사"}},
 "cash_note":"현금 조달 계획·필요성 한국어 1문장"}}

공시 발췌:
{text}"""


def deep_ai(t: str, name: str, fs: list) -> dict | None:
    """최근 10-Q/10-K + 계약·발행 8-K·424B 를 AI가 읽고 희석 물량 표를 만든다 (공시가 바뀔 때만 다시 읽음)"""
    base = next((f for f in fs if f["form"] in ("10-Q", "10-K", "10-Q/A", "10-K/A", "20-F")), None)
    extra = [f for f in fs if (f["form"].startswith("8-K") and any(x in f.get("items", "") for x in ("1.01", "3.02")))
             or f["form"] in ("424B5", "424B4", "424B3", "S-1", "S-1/A")][:3]
    if not base and not extra:
        return None
    key = "|".join(_acc(f["url"]) for f in ([base] if base else []) + extra)
    c = pcache("deep_ai")
    if t in c and c[t].get("key") == key:
        return c[t]["data"]
    if _deep["new"] >= DEEP_LLM_NEW or not (ANTHROPIC_KEY or GROQ_KEY):
        return c.get(t, {}).get("data")                # 지난 공시 기준 결과라도
    _deep["new"] += 1
    parts = []
    if base:
        parts.append(f"[{base['form']} {base['date']}]\n" + pick_paras(html_to_text(sec_text(base["url"])), 7000))
    for f in extra:
        parts.append(f"[{f['form']} {f['date']}]\n" + pick_paras(html_to_text(sec_text(f["url"])), 2200))
    text = "\n\n".join(p for p in parts if p.strip())[:13000]
    if len(text) < 200:
        return None
    raw = llm(DEEP_PROMPT.format(t=t, name=name, text=text), 1200)
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return c.get(t, {}).get("data")
    try:
        data = json.loads(m.group(0))
    except Exception:
        try:
            data = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))
        except Exception:
            return c.get(t, {}).get("data")
    c[t] = {"key": key, "data": data, "date": datetime.now(KST).date().isoformat()}
    return data


_deep = {"new": 0}


def _num(v):
    if v in (None, "", "null"):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"([\d.]+)\s*([kmb]|million|thousand|billion)?", str(v).replace(",", "").replace("$", "").lower())
    if not m:
        return None
    try:
        x = float(m.group(1))
    except ValueError:
        return None
    mul = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}.get(m.group(2) or "", 1)
    return x * mul


def deep_analysis(it: dict, df: pd.DataFrame | None, fs: list, fin: dict, today: date) -> dict:
    p = it["price"] or 0
    fl = it.get("float")
    sh = ((fin.get("sh") or {}).get("now")) or it.get("sh_now")
    out = {"asof": today.isoformat()}
    # ── 베이비 셸프: 비계열 유통 × 60일 최고가 < $75M 이면 1년에 유통 시총의 1/3까지만 증자 가능
    if fl and df is not None and len(df):
        hi60 = float(df["Close"].iloc[-60:].max())
        pf = fl * hi60
        out["baby"] = {"active": pf < 75e6, "pf": pf, "cap": pf / 3, "escape": 75e6 / fl if pf < 75e6 else None}
    # ── 현금 조달
    cash, burn, rw = fin.get("cash"), fin.get("burn"), fin.get("runway")
    dep = None
    if cash and burn and burn > 0 and fin.get("cash_date"):
        dep = (date.fromisoformat(fin["cash_date"]) + timedelta(days=int(cash / burn * 30.4))).isoformat()
    s3 = next((f for f in fs if f["form"] in ("S-3", "F-3")), None)
    eff = next((f for f in fs if f["form"] == "EFFECT"), None)
    atm = next((f for f in fs if f["form"] == "424B5" and days_ago(f["date"], today) <= 365), None)
    out["cash"] = {"cash": cash, "burn": burn, "runway": rw, "deplete": dep,
                   "shelf": (f"{s3['form']} {s3['date']}" + (" · 효력 발생" if eff and eff["date"] >= s3["date"] else " · 효력 대기"))
                   if s3 else None, "atm424": atm["date"] if atm else None}
    # ── AI 공시 판독 (희석 물량 표)
    ai = None
    if time_left() > 200:
        try:
            ai = deep_ai(it["t"], it["name"], fs)
        except Exception as e:
            log.warning("%s 심층 AI 실패: %s", it["t"], e)
    inst = []
    for x in (ai or {}).get("inst") or []:
        q, pr = _num(x.get("qty")), _num(x.get("price"))
        if not q and x.get("kind") not in ("ELOC",):
            continue
        inst.append({"kind": x.get("kind") or "기타", "holder": (x.get("holder") or "")[:40], "qty": q, "price": pr,
                     "locked": bool(x.get("locked")), "note": (x.get("note") or "")[:70],
                     "itm": pr is not None and p and pr <= p})
    inst.sort(key=lambda x: (x["locked"], x["price"] if x["price"] is not None else 1e9))
    out["biz"] = (ai or {}).get("biz")
    out["eloc"] = (ai or {}).get("eloc")
    out["atm"] = (ai or {}).get("atm")
    out["cash"]["note"] = (ai or {}).get("cash_note")
    out["inst"] = inst
    tot = sum(x["qty"] or 0 for x in inst)
    sell_now = sum(x["qty"] or 0 for x in inst if not x["locked"] and (x["price"] is None or x["price"] <= p * 1.0001))
    out["dil"] = {"total": tot, "pct": tot / sh * 100 if sh and tot else None, "sh": sh,
                  "now": sell_now, "locked": sum(x["qty"] or 0 for x in inst if x["locked"])}
    # ── 가격 사다리 (위: 물량·탈출가·매물대 / 아래: 지지선)
    lad = []
    tp = it.get("trade") or {}
    if out.get("baby", {}).get("escape") and out["baby"]["escape"] > p:
        lad.append({"px": out["baby"]["escape"], "k": "baby shelf 탈출가 — 증자 한도 해제", "c": "vio"})
    for x in inst:
        if x["price"] and p * 0.3 < x["price"] < p * 6:
            q = f" {x['qty'] / 1e6:.1f}M주" if x["qty"] else ""
            lad.append({"px": x["price"], "k": f"{x['kind']} 행사·전환가{q}" + (f" ({x['holder']})" if x["holder"] else ""),
                        "c": "red" if not x["locked"] else "org", "chip": "잠김" if x["locked"] else "출회 가능"})
    for r in resistances(df, p) if df is not None else []:
        lad.append({"px": r, "k": "매물대(6개월 고점)", "c": "org"})
    if tp:
        lad.append({"px": tp["e1"], "k": f"지지선 — {tp['e1k']} (1차 매수)", "c": "grn"})
        lad.append({"px": tp["e2"], "k": f"지지선 — {tp['e2k']} (2차 매수)", "c": "grn"})
        lad.append({"px": tp["stop"], "k": "손절선", "c": "red"})
    lad.append({"px": p, "k": "현재가", "c": "now"})
    lad = sorted({round(x["px"], 6): x for x in lad}.values(), key=lambda x: -x["px"])
    for x in lad:
        x["pct"] = round((x["px"] / p - 1) * 100, 1) if p else None
    out["ladder"] = lad[:12]
    # ── 상단 돌파 가능성: 목표가까지 머리 위 물량 vs 펌핑일 거래량
    tgt = tp.get("t1") or (p * 1.25)
    over = sum(x["qty"] or 0 for x in inst if not x["locked"] and x["price"] is not None and x["price"] <= tgt)
    vmax = float(df["Volume"].iloc[-126:].max()) if df is not None and len(df) else 0
    ratio = over / vmax if vmax else None
    out["break"] = {"tgt": tgt, "over": over, "vmax": vmax, "ratio": None if ratio is None else round(ratio, 2),
                    "verdict": "물량 정보 없음" if not inst else "소화 가능" if (ratio or 0) <= 0.5 else
                    "보통" if ratio <= 1.5 else "부담 큼"}
    # ── 플러스·마이너스 근거
    pl, mi = [], []
    if tp.get("t1"):
        pl.append(f"바로 위 목표 {P(tp['t1'])}까지 +{(tp['t1'] / p - 1) * 100:.0f}%")
    if out.get("baby", {}).get("active") and (rw or 99) < 12:
        pl.append(f"현금 필요 + baby shelf 상태 → 탈출가 {P(out['baby']['escape'])}까지 띄울 동기")
    if out["break"]["verdict"] == "소화 가능" and inst:
        pl.append("머리 위 물량이 펌핑일 거래량으로 소화 가능한 수준")
    if sell_now:
        mi.append(f"현재가 이하에서 바로 팔 수 있는 물량 {sell_now / 1e6:.1f}M주")
    if (out.get("eloc") or {}).get("active"):
        mi.append("ELOC 활성 — 오르면 회사가 주식을 계속 팔 수 있음")
    if (out.get("atm") or {}).get("active") or atm:
        mi.append("ATM(시장가 증자) 사용 가능")
    if dep and days_ago(dep, today) > -90:
        mi.append(f"현금 소진 예상 {dep[:7]} — 곧 증자 필요")
    if any(t["name"] == "부도 위험" for t in it.get("tags", [])):
        mi.insert(0, "부도·파산 위험")
    out["plus"], out["minus"] = pl, mi
    return out


# ── 중요 가격: 공시 원문에서 공모가·행사가·전환가·하한가·매입가를 뽑고, 이후 주식병합을 반영 ──
KL_FORMS = ("424B4", "424B5", "424B3", "424B7", "424B2", "S-1", "S-1/A", "F-1", "F-1/A", "S-3", "10-Q", "10-K", "20-F")
KL_PATS = [
    ("공모가", "과거 발행가", r"(?:public offering price|offering price|price to the public)"),
    ("행사가", "워런트", r"exercise price"),
    ("전환가", "전환 조건", r"conversion price"),
    ("하한가", "계약 하한", r"floor price"),
    ("매입가", "ELOC·PIPE", r"(?:per share purchase price|purchase price per share|purchase price)"),
    ("리셋가", "조정 조항", r"reset price"),
]
KL_SKIP = ("par value", "minimum bid", "bid price requirement", "$1.00 per share minimum", "nasdaq listing rule")


def _kl_scan(text: str) -> list[dict]:
    out = []
    low = text.lower()
    for kind, badge, pat in KL_PATS:
        for m in re.finditer(pat + r"[^$%;]{0,50}?\$\s?([\d,]*\.?\d+)", low):
            try:
                v = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            ctx = text[max(0, m.start() - 90): m.end() + 70].replace("\n", " ")
            near = low[max(0, m.start() - 50): m.end()]
            if v <= 0 or v > 5000 or any(k in near for k in KL_SKIP):
                continue
            out.append({"kind": kind, "badge": badge, "px": v, "ctx": re.sub(r"\s+", " ", ctx).strip()[:220]})
    seen, res = set(), []
    for x in out:
        k = (x["kind"], round(x["px"], 4))
        if k not in seen:
            seen.add(k)
            res.append(x)
    return res[:6]


def _kl_split(fs: list) -> list[tuple[str, int]]:
    """8-K 주식병합 공시 → [(날짜, 병합비율)]"""
    c = pcache("splits")
    out = []
    for f in fs:
        if not f["form"].startswith("8-K") or not any(x in (f.get("items") or "") for x in ("5.03", "3.03", "8.01")):
            continue
        acc = _acc(f["url"])
        if acc not in c:
            txt = html_to_text(sec_text(f["url"], 300000)).lower()
            m = re.search(r"reverse (?:stock )?split[^.]{0,200}?1[- ]for[- ](\d+)|1[- ]for[- ](\d+)[^.]{0,80}reverse (?:stock )?split", txt)
            c[acc] = int(m.group(1) or m.group(2)) if m else 0
        if c[acc] and c[acc] > 1:
            out.append((f["date"], c[acc]))
    return out


def key_levels(it: dict, fs: list, today: date) -> list[dict]:
    p = it.get("price") or 0
    c = pcache("kl")
    lv = []
    picked = [f for f in fs if days_ago(f["date"], today) <= 400 and (
        f["form"] in KL_FORMS or (f["form"].startswith("8-K") and any(x in (f.get("items") or "") for x in ("1.01", "3.02"))))]
    q10 = [f for f in picked if f["form"] in ("10-Q", "10-K", "20-F")][:1]       # 정기보고서는 최신 1개만
    picked = [f for f in picked if f["form"] not in ("10-Q", "10-K", "20-F")][:7] + q10
    for f in picked:
        acc = _acc(f["url"])
        if acc not in c:
            if time_left() < 220:
                break
            c[acc] = _kl_scan(html_to_text(sec_text(f["url"], 1_500_000)))
        for x in c[acc]:
            lv.append(dict(x, date=f["date"], form=f["form"], url=f["url"]))
    splits = _kl_split(fs)
    for x in lv:                                   # 공시 뒤에 병합했으면 가격 × 비율
        mul = 1
        for d, r in splits:
            if d > x["date"]:
                mul *= r
        x["adj"] = mul
        x["px_adj"] = x["px"] * mul
    d = it.get("deep") or {}
    b = d.get("baby") or {}
    if b.get("active") and b.get("escape"):
        lv.append({"kind": "탈출가", "badge": "가정 계산", "px": b["escape"], "px_adj": b["escape"], "adj": 1,
                   "ctx": f"유통 주식 × 주가가 $75M을 넘는 가격 — 넘으면 baby shelf(1년 증자 한도 = 유통 시총의 1/3)가 풀림",
                   "date": today.isoformat(), "form": "계산", "url": ""})
    for x in d.get("inst") or []:
        if x.get("price"):
            lv.append({"kind": x["kind"], "badge": "AI 공시 판독", "px": x["price"], "px_adj": x["price"], "adj": 1,
                       "ctx": " · ".join(v for v in [x.get("holder") or "", f"{x['qty'] / 1e6:.1f}M주" if x.get("qty") else "",
                                                     "잠김" if x.get("locked") else "출회 가능", x.get("note") or ""] if v),
                       "date": "", "form": "AI", "url": ""})
    seen, out = set(), []
    for x in sorted(lv, key=lambda x: x["date"], reverse=True):
        k = (x["kind"], round(x["px_adj"], 3))
        if k in seen or not (p * 0.05 < x["px_adj"] < p * 30 if p else True):
            continue
        seen.add(k)
        x["pct"] = round((x["px_adj"] / p - 1) * 100, 1) if p else None
        out.append(x)
    return sorted(out, key=lambda x: -x["px_adj"])[:12]


def run_deep(items: list, pred: dict | None, today: date):
    t0 = time.time()
    pick = [it for it in items if it.get("watch")]
    sure = set()
    for z in ((pred or {}).get("horizons") or {}).values():
        sure |= {c["t"] for c in z.get("cands", [])[:10]}
    pick += [it for it in items if it["t"] in sure]
    pick += items[:DEEP_TOP]
    done = 0
    for it in dict((x["t"], x) for x in pick).values():
        if time.time() - t0 > DEEP_BUDGET or time_left() < 200:
            log.warning("심층 분석 시간 초과 — %d종목까지", done)
            break
        try:
            fs = FS_ALL.get(it["t"]) or []
            _, fin = sec_cached(it.get("cik"))
            it["deep"] = deep_analysis(it, PRICES.get(it["t"]), fs, fin, today)
            it["deep"]["holders"] = holders(fs, it["name"], today)
            try:
                it["deep"]["levels"] = key_levels(it, fs, today)
            except Exception as e:
                log.warning("%s 중요 가격 실패: %s", it["t"], e)
            done += 1
        except Exception as e:
            log.warning("%s 심층 분석 실패: %s", it["t"], e)
    pcache_save()
    log.info("심층 분석 %d종목 (AI 새로 읽음 %d) %.0f초", done, _deep["new"], time.time() - t0)


# ───────────────── 7-2. 숏스퀴즈 후보 (공매도 비율·대차 이자·유통·거래량) ─────────────────
SQ_SCAN = 90                  # 공매도 정보를 조회할 후보 수 (유통 작은 순·거래량 순)
SQ_SHOW = 30
SQ_TTL = 2 * 3600             # 대차 이자는 2시간마다 새로


def borrow_info(t: str) -> dict:
    """IBKR 대차 가능 수량·이자 (iborrowdesk) — 이자가 높을수록 공매도 유지 비용 큼 → 숏커버 압력"""
    c = cache_load("borrow")
    hit = c.get(t)
    if hit and time.time() - hit.get("_t", 0) < SQ_TTL:
        return hit
    out = {"_t": time.time()}
    try:
        r = http.get(f"https://iborrowdesk.com/api/ticker/{t}", headers=UA_WEB, timeout=12)
        if r.status_code == 200:
            d = r.json()
            rows = d.get("real_time") or d.get("daily") or []
            if rows:
                last = max(rows, key=lambda x: str(x.get("time") or x.get("date") or ""))
                out.update({"fee": num(last.get("fee")), "avail": num(last.get("available")),
                            "b_time": str(last.get("time") or last.get("date") or "")[:16]})
                old = [x for x in rows if x is not last and num(x.get("fee")) is not None]
                if old:
                    prev = min(old, key=lambda x: str(x.get("time") or x.get("date") or ""))
                    out["fee_prev"] = num(prev.get("fee"))
        elif r.status_code in (403, 429):
            _sq["borrow_off"] = True
    except Exception as e:
        log.warning("%s 대차 정보 실패: %s", t, e)
    c[t] = out
    return out


_sq = {"borrow_off": False}


def short_cached(t: str) -> dict:
    c = cache_load("short")
    if t not in c:
        c[t] = short_info(t)
    return c[t]


def squeeze_score(it: dict, s: dict, b: dict) -> tuple[int, list[str], list[str]]:
    sn = it.get("snap") or {}
    pts, why, risk = 0.0, [], []
    si, dtc, fl = s.get("si"), s.get("dtc"), it.get("float")
    fee, avail = b.get("fee"), b.get("avail")
    if si:
        pts += min(32, si * 1.1)
        why.append(f"공매도 유통 대비 {si:.0f}%")
    if s.get("short") and s.get("short_prev") and s["short"] > s["short_prev"] * 1.15:
        pts += 5
        why.append(f"공매도 {((s['short'] / s['short_prev']) - 1) * 100:+.0f}% 증가")
    if dtc:
        pts += min(10, dtc * 2)
        if dtc >= 3:
            why.append(f"커버에 {dtc:.1f}일")
    if fee is not None:
        pts += min(25, fee / 4)
        if fee >= 20:
            why.append(f"대차 이자 연 {fee:.0f}%")
        if b.get("fee_prev") is not None and fee > b["fee_prev"] * 1.5 and fee >= 10:
            pts += 4
            why.append(f"이자 급등 {b['fee_prev']:.0f}→{fee:.0f}%")
    if avail is not None:
        if avail <= 0:
            pts += 10
            why.append("빌릴 주식 없음")
        elif avail < 100_000:
            pts += 6
            why.append(f"대차 가능 {avail / 1e3:.0f}K주뿐")
    if fl:
        pts += 15 if fl < 5e6 else 10 if fl < 10e6 else 5 if fl < 25e6 else 0
        if fl < 25e6:
            why.append(f"유통 {fl / 1e6:.1f}M주")
    rv, chg = sn.get("relvol"), sn.get("chg")
    if rv and rv >= 2:
        pts += min(8, rv * 1.5)
    if chg is not None and chg >= 10:
        pts += 5
    names = {t["name"] for t in it.get("tags", [])}
    for n, p in (("부도 위험", 30), ("ATM·공모", 10), ("공모 준비", 8), ("물량 출회", 8)):
        if n in names:
            pts -= p
            risk.append(n)
    return int(round(max(0, min(100, pts)))), why, risk


def build_squeeze(items: list) -> list[dict]:
    t0 = time.time()
    pool = [it for it in items if (it.get("float") or 9e9) <= 60e6 and it.get("price")]
    pool.sort(key=lambda it: ((it.get("float") or 9e9) / 1e6) / max((it.get("snap") or {}).get("relvol") or 0.5, 0.5))
    out = []
    for it in pool[:SQ_SCAN]:
        if time_left() < 260 or time.time() - t0 > 240:
            log.warning("숏스퀴즈 조회 시간 초과 — %d종목까지", len(out))
            break
        t = it["t"]
        s = (it.get("ex") or {}) if (it.get("ex") or {}).get("si") is not None else short_cached(t)
        if not s.get("si") or s["si"] < 8:
            continue
        b = {} if _sq["borrow_off"] else borrow_info(t)
        sc, why, risk = squeeze_score(it, s, b)
        sn = it.get("snap") or {}
        rv, chg, vw, px = sn.get("relvol"), sn.get("chg"), sn.get("vwap"), it["price"]
        df = PRICES.get(t)
        hi20 = float(df["High"].iloc[-21:-1].max()) if df is not None and len(df) > 21 else None
        avgv = (sn.get("vol_day") / rv) if rv and sn.get("vol_day") else None
        if rv and rv >= 3 and (chg or 0) >= 10 and (not vw or px >= vw):
            st, lv = "🔥 점화 — 거래량 터지며 상승 중", "fire"
        elif rv and rv >= 1.5 and (chg or 0) > 0:
            st, lv = "⚡ 예열 — 거래량 붙기 시작", "warm"
        else:
            st, lv = "⏳ 대기 — 거래량 터지면 출발", "wait"
        trig = []
        if avgv:
            trig.append(f"거래량 {avgv * 3 / 1e6:.1f}M주(평소 3배) 이상")
        if hi20 and hi20 > px:
            trig.append(f"20일 고점 {P(hi20)}({pct(hi20, px)}) 돌파")
        out.append({"t": t, "name": it["name"], "price": px, "chg": chg, "score": sc, "why": why, "risk": risk,
                    "si": s.get("si"), "dtc": s.get("dtc"), "short": s.get("short"), "short_prev": s.get("short_prev"),
                    "si_date": s.get("si_date"), "fee": b.get("fee"), "fee_prev": b.get("fee_prev"),
                    "avail": b.get("avail"), "b_time": b.get("b_time"), "float": it.get("float"),
                    "relvol": rv, "turn": sn.get("turnover"), "vwap": vw, "st": st, "lv": lv, "trig": trig,
                    "short_val": (s.get("short") or 0) * px})
    out.sort(key=lambda x: (x["lv"] != "fire", -x["score"]))
    save_caches()
    log.info("숏스퀴즈 후보 %d개 (%.0f초, 대차 이자 %s)", len(out), time.time() - t0,
             "차단됨" if _sq["borrow_off"] else "조회")
    return out[:SQ_SHOW]


SQUEEZE: list = []
MINS: dict = {}
CATCH: dict = {}
TM: dict = {}


# ───────────────── 8. 출력 ─────────────────
def _clean(o):
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return _clean(float(o))
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_bars(items: list) -> None:
    """종목별 1분봉 → docs/b/티커.json (카드를 열 때만 읽음: [시각(초), 시, 고, 저, 종, 거래량])"""
    d = OUT.parent / "b"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    for it in items:
        m = MINS.get(it["t"])
        if m is None or len(m) < 5:
            continue
        rows = [[int(ts.timestamp()), round(float(r.Open), 5), round(float(r.High), 5), round(float(r.Low), 5),
                 round(float(r.Close), 5), int(r.Volume)] for ts, r in m.iterrows() if r.Close == r.Close]
        (d / f"{it['t']}.json").write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
        n += 1
    log.info("1분봉 차트 파일 %d개", n)


def write_rt_watch(items: list) -> None:
    """Cloudflare 실시간 감시 목록 → docs/rt_watch.json (포착 오늘·1거래일 상위, 하락 신호 제외, 최대 20개)"""
    try:
        chat = json.loads((ROOT / "state.json").read_text(encoding="utf-8")).get("chat_id")
    except Exception:
        chat = None
    chat = chat or os.getenv("TELEGRAM_CHAT_ID")
    ts = []                                       # 📡 포착 종목만 (⭐관심·대형주 제외)
    for hz in ("0", "1"):
        ts += [c["t"] for c in ((CATCH.get("hz") or {}).get(hz) or {}).get("list", []) if not c.get("fall")]
    ts = list(dict.fromkeys(ts))[:20]               # 오늘·1거래일 순위대로 채워서 20개 (워커 한도)
    (OUT.parent / "rt_watch.json").write_text(json.dumps({"chat": chat, "t": ts}), encoding="utf-8")
    log.info("실시간 감시 목록 %d종목", len(ts))


def write_page(items: list[dict], surge=None, jbc=None) -> None:
    tpl = (ROOT / "dashboard_template.html").read_text(encoding="utf-8")
    payload = _clean({"updated": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"), "items": items,
                      "forward": FORWARD_DAYS, "surge": surge or [], "jbc": jbc or [],
                      "cal": CALENDAR, "sq": SQUEEZE, "pred": PRED, "catch": CATCH, "tm": TM,
                      **_sess_info(),
                      "rules": {"reg": int(SURGE_REG * 100), "pre": int(SURGE_PRE * 100), "jb": int(JB_HIT * 100)}})
    data = json.dumps(payload, ensure_ascii=False, default=lambda o: None).replace("</", "<\\/")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tpl.replace("/*__DATA__*/null", data), encoding="utf-8")
    (OUT.parent / ".nojekyll").write_text("")
    log.info("대시보드 저장: %s (%d종목)", OUT, len(items))
    try:
        write_bars(items)
    except Exception as e:
        log.warning("1분봉 차트 저장 실패: %s", e)
    try:
        write_rt_watch(items)
    except Exception as e:
        log.warning("실시간 감시 목록 저장 실패: %s", e)


TELEGRAM_HOURS_KST = {21, 1, 5}   # 매시간 갱신해도 텔레그램 요약은 이 시간대에만 (수동 실행은 항상)


def telegram(items: list[dict], surge=None, jbc=None) -> None:
    if not TOKEN:
        return
    manual = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
    slot = datetime.now(KST).strftime("%Y-%m-%d %H")
    sent = cache_load("tg")
    if not manual and (datetime.now(KST).hour not in TELEGRAM_HOURS_KST or sent.get("slot") == slot):
        log.info("텔레그램 요약 시간 아님 — 대시보드만 갱신")
        return
    sent["slot"] = slot
    save_caches()
    try:
        chat = json.loads((ROOT / "state.json").read_text(encoding="utf-8")).get("chat_id")
    except Exception:
        chat = os.getenv("TELEGRAM_CHAT_ID")
    if not chat:
        return
    rows = []
    for i, it in enumerate(items[:TOP_TELEGRAM], 1):
        p = f"{it['price']:.3f}" if it["price"] < 1 else f"{it['price']:.2f}"
        rows.append(f"{i:<2} {it['t']:<5} {p:>6} {it['strength']}/5 {it['stage']}/5 {it['total']:>4.0f}")
    body = "\n".join(["#  티커    주가 강도 차트 통합", "─" * 30] + rows)
    pr = sorted([it for it in items if it.get("prob") and it["prob"].get("reg") is not None],
                key=lambda it: it["prob"]["reg"], reverse=True)[:5]
    if pr:
        p0 = pr[0]["prob"]
        prow = [f"{it['t']:<5} {it['prob']['pre'] or 0:>5.1f}% {it['prob']['reg']:>5.1f}%" for it in pr]
        body += ("\n\n" + f"{p0['date']} 급등확률 TOP5\n티커   프리+{p0['pre_th']}% 본장+{p0['reg_th']}%\n"
                 + "─" * 26 + "\n" + "\n".join(prow) + f"\n평균   {p0['pre_base'] or 0:>5.1f}% {p0['reg_base'] or 0:>5.1f}%")
    if surge:
        body += "\n\n🚀 금일 급등 후보\n" + "\n".join(
            f"{c['t']:<5} {c['score']:>3}점 본장{c['prob']['reg']:>5.1f}% {c['type']}" for c in surge[:3])
    if jbc:
        body += "\n\n🎯 종배 예상 (" + jbc[0]["jb"]["day"] + " 종가)\n" + "\n".join(
            f"{c['t']:<5} {c['score']:>3}점 익일+{int(JB_HIT * 100)}% {c['jb']['p10']:>5.1f}% {c['type']}" for c in jbc[:3])
    link = f'\n\n📊 <a href="{PAGES_URL}">전체 대시보드 보기</a>' if PAGES_URL else ""
    text = (f"🎯 <b>펌핑 목적 워치리스트</b> ({datetime.now(KST):%m/%d %H:%M})\n"
            f"<pre>{html.escape(body)}</pre>강도: 부양 동기 · 차트: 진입 조건{link}\n⚠️ 확률 아님 · 투자 판단은 본인 책임")
    try:
        http.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage", timeout=15,
                  data={"chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": "true"})
    except Exception as e:
        log.warning("텔레그램 실패: %s", e)


def main():
    if not SEC_EMAIL:
        log.warning("SEC_EMAIL 이 없습니다 — SEC 접속이 차단될 수 있어요 (GitHub Secrets 에 등록)")
    items, surge, jbc = analyze()
    if not items:
        log.error("분석 결과 없음")
        return
    global PRED
    if time_left() <= 240:
        log.warning("시간 부족으로 예측 생략 (남은 %.0f초)", time_left())
    else:
        try:
            fx = None
            try:
                fx = float(yf.Ticker("KRW=X").history(period="5d")["Close"].dropna().iloc[-1])
            except Exception:
                pass
            t_p = time.time()
            dil_hi = {d["t"] for d in DILUTION if d["risk"] == "높음"}
            RISKY = ("ATM·공모", "공모 준비", "물량 출회", "공시 지연", "부도 위험")
            info = {it["t"]: {"name": it["name"],
                              "risk": [t["name"] for t in it["tags"] if t["name"] in RISKY]
                              + (["희석 위험 높음"] if it["t"] in dil_hi else [])} for it in items}
            # 예측은 '어제까지 일봉'만 쓰니 하루 한 번만 학습하고 나머지 실행은 재사용 (실행 시간 대폭 단축)
            pc = cache_load("pred")
            pk = str(target_session())
            def _full(o):                       # 전 종목 점수가 제대로 나왔나 (다운로드 일부 실패로 몇 개만 나온 결과는 재사용 안 함)
                n = len(((o or {}).get("scores") or {}).get("1") or {})
                return n >= max(30, len(PRICES) * 0.5)
            if pc.get("key") == pk and pc.get("out") and _full(pc["out"]):
                PRED = pc["out"]
                if fx:
                    PRED["fx"] = fx
                log.info("예측 모델: 오늘(%s) 학습 결과 재사용", pk)
            else:
                PRED = predmod.run(PRICES, info, target_session(),
                                   OUT.parent / "pred_log.json", fx, check=distress_news, filings=FS_ALL)
                pc.clear()
                if _full(PRED):
                    pc.update({"key": pk, "out": PRED})
                else:
                    log.warning("예측 점수가 %d종목뿐 — 저장 안 하고 다음 실행에서 다시 학습",
                                len(((PRED or {}).get("scores") or {}).get("1") or {}))
                log.info("예측 모델 %.0f초 · 기간 %s", time.time() - t_p, list((PRED or {}).get("horizons", {})))
            fa = (PRED or {}).get("fail") or {}
            ready = {h: v for h, v in fa.items() if v.get("ready")}
            if ready and (ANTHROPIC_KEY or GROQ_KEY):
                c = cache_load("failai")
                key = json.dumps(ready, sort_keys=True)[:400]
                if key not in c:
                    c[key] = llm("다음은 급등 예측 봇의 '틀린 예측 vs 맞힌 예측' 비교다 (diff>0 이면 틀린 쪽이 더 높음). "
                                 "틀린 종목들의 공통점과, 다음부터 거를 때 쓸 수 있는 규칙을 한국어 3~5줄로 써라. "
                                 "숫자를 근거로 쓰고 지어내지 마라.\n" + json.dumps(ready, ensure_ascii=False), 500)
                PRED["fail_ai"] = c[key]
        except Exception as e:
            log.exception("예측 실패: %s", e)
    global SQUEEZE, CATCH
    try:
        SQUEEZE = build_squeeze(items)
    except Exception as e:
        log.exception("숏스퀴즈 실패: %s", e)
    EXT = {"rows": []}
    try:                                            # 📡 포착: 5개 엔진 합의
        import catch as catchmod
        now_et = datetime.now(ET)
        live = True
        try:
            EXT = ext_movers()
        except Exception as e:
            log.warning("시간외 급등 조회 실패: %s", e)
            EXT = {"mode": ext_mode()[0], "rows": []}
        CATCH = catchmod.build(items, PRED, SQUEEZE, now_et, live, EXT)
        CATCH["est"] = catchmod.rerank(CATCH, OUT.parent / "catch_log.json")   # 실제 적중 기록으로 재정렬
        catchmod.sticky_fall(CATCH, cache_load("fallmem"))                   # 오늘 한 번 하락으로 빠진 종목은 다시 안 올림
        for z in CATCH.get("hz", {}).values():         # 잠든 초소형주는 이름·잠든 표시 채우기
            for c in z.get("list", []):
                d = DORMANT.get(c["t"])
                if d:
                    c["name"] = c.get("name") or d.get("name", "")
                    c.setdefault("badge", []).append("잠든종목")
        CATCH["stat"] = catchmod.ledger(CATCH, PRICES, OUT.parent / "catch_log.json", now_et, now_et.date())
        CATCH["at"] = now_et.strftime("%m/%d %H:%M ET")
        CATCH["sess"] = {"pre": "프리장", "reg": "정규장", "night": "애프터·데이장"}[ext_mode(now_et)[0]]
    except Exception as e:
        log.exception("포착 엔진 실패: %s", e)
    try:
        run_deep(items, PRED, datetime.now(KST).date())
    except Exception as e:
        log.exception("심층 분석 실패: %s", e)
    for it in items[:AI_TOP]:                       # AI 판단은 예측 다음 (시간 남는 만큼)
        if time_left() < 150:
            break
        it["ai_view"], it["ai"] = ai_view(ai_summary(it, PRICES.get(it["t"])))
    import shutil                                   # 상세 리포트 기능 삭제 — 남은 파일 정리
    shutil.rmtree(OUT.parent / "r", ignore_errors=True)
    (OUT.parent / "r.html").unlink(missing_ok=True)
    write_page(items, surge, jbc)
    save_caches()                                   # 오늘 학습한 예측 결과도 저장 (다음 실행 재사용)
    telegram(items, surge, jbc)


if __name__ == "__main__":
    main()
