"""
포착 엔진 (RabbitStock 방식) — 5개 엔진이 각자 순위를 내고, 여러 엔진이 같이 잡은 종목을 위로
════════════════════════════════════════════
👁 프리뷰  : 장중 흐름 — 비슷한 장중 상황에서 본장 +20%를 친 비율 + VWAP·거래량
📈 시그널  : 학습 모델 — 1·5·10거래일 급등 판별 점수(백분위)와 검증 확률, 차트 패턴
🏅 베스트  : 유사 사례 — 지금과 비슷했던 과거 날들 150건 중 +30% 간 비율, +30%가 -10% 손절보다 먼저 닿은 비율
🔥 버닝업  : 강하게 치솟는 종목 — 감지점수 = 5일 확률 순위 70 + 당일 상승 20 + 유통 작음 10
🩳 스퀴즈  : 숏스퀴즈 점수
정렬: 많이 포착된 순(엔진 수) → 평균 순위
기록: '오늘'·'1거래일' 포착은 하루 한 번 고정해서 실제 결과로 엔진별 적중률을 매김
"""

import json
import logging
from datetime import date, datetime, time as dtime
from pathlib import Path

import numpy as np

log = logging.getLogger("catch")

TOP = 20                       # 엔진별 상위 몇 개를 '포착'으로 볼지
HIT = {"0": 15, "1": 20}       # 적중 기준: 오늘(진입가 대비 당일 고가 +15%), 1거래일(종가 대비 다음날 고가 +20%)
ENG = ["preview", "ext", "signal", "best", "burn"]
ENG_KO = {"preview": "프리뷰", "ext": "시간외", "big": "대박50", "acc": "바닥매집", "signal": "시그널", "best": "베스트", "burn": "버닝업", "squeeze": "스퀴즈"}


def _risk(it: dict) -> list[str]:
    names = {t["name"] for t in it.get("tags", [])}
    return [n for n in ("부도 위험", "ATM·공모", "공모 준비", "물량 출회") if n in names]


def ext_engine(ext: dict, by: dict, S1: dict) -> list:
    """🌅 프장 / 🌙 애프터·데이장 대비: 시간외 상승률 × 거래량 + 모델 점수 (오른 뒤 밀린 종목은 감점)"""
    rows = []
    for r in (ext or {}).get("rows") or []:
        pre = ext["mode"] == "pre"
        chg = r.get("pre_chg") if pre else r.get("post_chg")
        vol = (r.get("pre_vol") if pre else r.get("post_vol")) or 0
        px = (r.get("pre_px") if pre else r.get("post_px")) or r.get("price")
        if chg is None or chg < 5 or vol < 30_000 or not px:
            continue
        it = by.get(r["t"])
        p = (S1.get(r["t"]) or {}).get("p", 50)
        s = min(chg, 150) * (1 + np.log10(max(vol, 1e4) / 1e5) * 0.3) + p * 0.3
        rows.append((s, r["t"], {"chg": round(chg, 1), "vol": int(vol), "px": px, "p": round(p, 1),
                                 "mode": ext["mode"], "name": r.get("name", ""), "fl": r.get("float")}))
    return rows


def build(items: list, pred: dict, squeeze: list, now_et: datetime, live: bool, ext: dict | None = None,
          fresh: dict | None = None) -> dict:
    by = {it["t"]: it for it in items}
    sc = (pred or {}).get("scores") or {}
    out = {"live": live, "hz": {}, "mode": (ext or {}).get("mode", "reg")}
    xrows = ext_engine(ext, by, sc.get("1") or {})
    for hz in ("0", "1", "5", "10"):
        H = "1" if hz == "0" else hz
        S = sc.get(H) or {}
        S5 = sc.get("5") or {}
        eng = {}
        # 👁 프리뷰 — 장중 급등 흐름 (오늘·1거래일): 오늘 오르고 있는 종목 중
        #   비슷한 장중 상황의 +20% 터치 비율 + 당일 상승 + 거래량, VWAP 아래·하락 종목은 제외
        if hz in ("0", "1"):
            rows = []
            pre_mode = now_et.time() < dtime(9, 30)
            for it in items:
                pb = it.get("prob") or {}
                pr = pb.get("pre") if pre_mode and pb.get("pre") is not None else pb.get("reg")
                sn = it.get("snap") or {}
                chg, rv, vw = sn.get("chg"), sn.get("relvol") or 0, sn.get("vwap")
                if pr is None or chg is None or chg < 3:
                    continue
                if vw and it["price"] < vw * 0.98:
                    continue
                s = pr + 0.5 * min(chg, 100) + 4 * min(rv, 10)
                rows.append((s, it["t"], {"reg": round(pr, 1), "pre": round(pb["pre"], 1) if pb.get("pre") is not None else None, "chg": round(chg, 1),
                                          "vwap": bool(vw and it["price"] >= vw), "rv": round(rv, 1) if rv else None}))
            eng["preview"] = rows
        if xrows and hz in ("0", "1"):     # 프장·애프터(데이장 대비) 급등
            eng["ext"] = xrows
        if hz in ("0", "1"):               # 🧲 바닥매집 — 아직 안 터진 바닥권 종목 중 매집 흔적 + 검증 모델 상위
            pass
        if hz == "0":                      # 오늘 탭은 장중·시간외 엔진만 — RabbitStock과 같은 방식
            if out["mode"] == "night":     # 밤(애프터·데이장)엔 낮 장중 흐름이 끝났으니 시간외 엔진만
                eng.pop("preview", None)
            _finish(out, hz, eng, by, S, sc, xrows)
            continue
        # 📈 시그널 — 모델 백분위
        rows = []
        for t, r in S.items():
            rows.append((r["p"], t, {"p": r["p"], "pat": r["pat"],
                                     "probs": {k: (sc.get(k, {}).get(t) or {}).get("prob") for k in ("1", "5", "10")},
                                     "q": r["q"]}))
        eng["signal"] = rows
        # 🏅 베스트 — 유사 사례 선도달률 (모델 상위 30%만)
        rows = []
        for t, r in S.items():
            if r["p"] < 70 or (t in by and _risk(by[t])):
                continue
            rows.append((r["ft"] * 2 + r["r30"], t, {"ft": r["ft"], "r30": r["r30"], "q": r["q"], "cq": r.get("cq"),
                                                     "sim": r["sim"]}))
        eng["best"] = rows
        # 🔥 버닝업 — 오늘 +10% 이상 치솟는 종목
        rows = []
        for t, r in S.items():
            it = by.get(t)
            chg = ((it or {}).get("snap") or {}).get("chg")
            chg = chg if chg is not None else r["ret1"]
            if chg is None or chg < 10:
                continue
            p5 = (S5.get(t) or {}).get("p", r["p"])
            fl = (it or {}).get("float") or 9e9
            fl_pt = 1 if fl < 5e6 else 0.6 if fl < 20e6 else 0.3 if fl < 50e6 else 0
            det = round(70 * p5 / 100 + 20 * min(chg / 50, 1) + 10 * fl_pt, 1)
            b = r.get("burn") or {}
            rows.append((det, t, {"det": det, "p5": round(p5, 1), "chg": round(chg, 1), "fl": fl if fl < 9e9 else None,
                                  "q": b.get("q"), "n": b.get("n"), "sim": b.get("sim")}))
        eng["burn"] = rows
        # 🩳 스퀴즈 엔진은 뺌 — 실제 기록 상위5 적중률 5% (11/06~11/16)
        _finish(out, hz, eng, by, S, sc, xrows)
    return out


def big_rows(A: dict, by: dict, fresh: dict) -> list:
    """🎯 다음 거래일 +50% 모델 상위 (3년 학습) — 오늘 이미 +50% 넘게 간 건 제외, 거래량 붙으며 출발하면 가산"""
    rows = []
    for t, r in A.items():
        if r["p"] < 85:
            continue
        sn = (by.get(t) or {}).get("snap") or {}
        chg, rv = sn.get("chg"), sn.get("relvol") or 0
        if chg is not None and (chg >= 50 or chg <= -15):
            continue
        trig = chg is not None and 3 <= chg < 50 and rv >= 1.5
        nw = fresh.get(t) or []
        dil = any(x["side"] == "dil" for x in nw)
        s = r["p"] + (8 if trig else 0) - (10 if dil else 0)
        rows.append((s, t, dict(r, chg=round(chg, 1) if chg is not None else None, rv=round(rv, 1) if rv else None, trig=trig,
                                dil=[f"{x['form']} ({x['date'][5:]})" for x in nw if x["side"] == "dil"][:2])))
    return rows


def acc_rows(A: dict, by: dict, fresh: dict) -> list:
    """바닥매집 점수 상위 — 모델 백분위 + 오늘 초기 거래량(프장·장 초반)이 붙기 시작하면 가산, 이미 +15% 넘게 간 건 제외"""
    rows = []
    for t, r in A.items():
        if r["p"] < 80:
            continue
        it = by.get(t) or {}
        sn = it.get("snap") or {}
        chg, rv = sn.get("chg"), sn.get("relvol") or 0
        if chg is not None and (chg >= 15 or chg <= -8):        # 이미 터졌거나 무너지는 중
            continue
        trig = chg is not None and 1 <= chg < 15 and rv >= 1.5   # 오늘 거래량 붙으며 움직이기 시작
        nw = fresh.get(t) or []
        news = [x for x in nw if x["side"] == "news"]
        dil = [x for x in nw if x["side"] == "dil"]
        s = r["p"] + (8 if trig else 0) + min(r.get("absorb", 0), 4) + (6 if news else 0) - (10 if dil else 0)
        rows.append((s, t, dict(r, chg=round(chg, 1) if chg is not None else None, rv=round(rv, 1) if rv else None, trig=trig,
                                news=[f"{x['form']}{' ' + x['ko'] if x.get('ko') else ''} ({x['date'][5:]})" for x in news][:3],
                                dil=[f"{x['form']} ({x['date'][5:]})" for x in dil][:2])))
    return rows


def _finish(out, hz, eng, by, S, sc, xrows=None):
    dropped = []
    # 엔진별 순위 → 종목별 합치기
    cat = {}
    for k, rows in eng.items():
        rows = sorted(rows, key=lambda x: -x[0])[:TOP]
        for rk, (_, t, d) in enumerate(rows, 1):
            cat.setdefault(t, {})[k] = dict(d, rank=rk)
    lst = []
    for t, e in cat.items():
        it = by.get(t) or {}
        r = S.get(t) or {}
        xe = e.get("ext") or {}
        px = xe.get("px") or it.get("price") or r.get("px")     # 시간외 포착은 시간외 가격이 진입가
        if not px:
            continue
        # 예상가: 버닝업 유사 급등 중앙값 → 베스트 유사 사례 중앙값 → 시그널 분포 중앙값
        # 급등이 실제로 나온다는 조건에서의 고점 분포 (유사 사례 중 기준 이상 간 것들)
        q = r.get("cq") or (e.get("burn") or {}).get("q") or r.get("q")
        mid = q[1] if q else None
        sn = it.get("snap") or {}
        warn = _risk(it)                       # 증자·ATM 등은 꼬리표로만 (순위엔 영향 없음)
        fall = falling(it, r, xe, px)          # 지금 떨어지려는 신호 → 많으면 추천에서 뺌
        if len(fall) >= 2:
            dropped.append({"t": t, "chg": xe.get("chg", (it.get("snap") or {}).get("chg")), "why": fall})
            continue
        ranks = [v["rank"] for v in e.values()]
        lst.append({"t": t, "name": it.get("name", "") or xe.get("name", ""), "px": px, "exp": px * (1 + mid / 100) if mid else None,
                    "up": mid, "cond": bool(r.get("cq") or (e.get("burn") or {}).get("q")), "rng": [q[0], q[2]] if q else None, "n": len(e), "avg": round(float(np.mean(ranks)), 1),
                    "badge": [b for n, b in (("부도 위험", "부도위험"), ("ATM·공모", "ATM"), ("공모 준비", "공모준비"),
                                             ("물량 출회", "물량출회")) if n in {g["name"] for g in it.get("tags", [])}]
                             + (["ELOC"] if ((it.get("deep") or {}).get("eloc") or {}).get("active") else []),
                    "eng": e, "warn": warn, "fall": fall, "pat": r.get("pat"), "chg": xe.get("chg", sn.get("chg", r.get("ret1"))),
                    "focus": (len(e) >= 3 or (hz == "0" and e.get("preview", {}).get("rank", 99) <= 5)) and not warn})
    # 하락 신호 1개 붙은 종목만 아래로 (꼬리표는 상관없음) → 많이 포착된 순 → 평균 순위
    lst.sort(key=lambda x: (len(x["fall"]), -x["n"], x["avg"]))
    out["hz"][hz] = {"list": lst[:60], "dropped": dropped[:20], "counts": {k: min(len(v), TOP) for k, v in eng.items()},
                     "only": (["preview", "ext"] if hz == "0" else None)}


def falling(it: dict, r: dict, xe: dict, px: float) -> list[str]:
    """지금 떨어지려는 신호들. 2개 이상이면 추천에서 뺌, 1개면 아래로 + 이유 표시"""
    sn = it.get("snap") or {}
    out = []
    cnow = xe.get("chg", sn.get("chg"))
    if cnow is not None and cnow <= -5:
        out.append(f"지금 {cnow:.0f}% 하락 중")
    if sn.get("day_hi") and px < sn["day_hi"] * 0.85:
        out.append(f"당일 고점 대비 -{(1 - px / sn['day_hi']) * 100:.0f}% 밀림")
    if sn.get("vwap") and px < sn["vwap"] * 0.97:
        out.append("VWAP 아래 (매도 우위)")
    if xe.get("fade", 0) >= 10:
        out.append(f"시간외 고점 대비 -{xe['fade']:.0f}%")
    # 일봉: 전날 크게 올랐다 윗꼬리 길게 저가권 마감 → 설거지 모양
    if r.get("ret1", 0) >= 15 and r.get("cp", 1) <= 0.35:
        out.append(f"전날 +{r['ret1']:.0f}% 후 윗꼬리 마감 (설거지 모양)")
    if r.get("ret5", 0) >= 60 and (cnow or 0) < 0:
        out.append(f"5일간 +{r['ret5']:.0f}% 급등 뒤 꺾이는 중")
    if r.get("ma20", 0) <= -25 and (cnow or 0) <= 0:
        out.append("20일선 아래 하락 추세")
    if (sn.get("relvol") or 0) >= 3 and (cnow or 0) < -3:
        out.append("거래량 터지며 하락 (물량 출회)")
    # 공모 위험 과열: 며칠 사이 몇 배 오른 상태 + 언제든 팔 수 있는 선반등록·ATM → 급등 중 공모로 반토막 나는 패턴
    names = {t["name"] for t in it.get("tags", [])}
    shelf = names & {"ATM·공모", "Shelf", "공모 준비"}
    if r.get("ret5", 0) >= 80 and shelf:
        out.append(f"5일간 +{r['ret5']:.0f}% 과열 + {'/'.join(sorted(shelf))} 보유 — 급등 중 공모로 폭락 위험")
    return out


def sticky_fall(cat: dict, mem: dict) -> None:
    """오늘 하락 신호로 추천에서 빠졌던 종목은 같은 날 다시 1위로 올라오지 않게 (데이터가 비어 신호를 못 잴 때 대비)"""
    day = cat.get("at", "")[:5]
    if mem.get("day") != day:
        mem.clear(); mem["day"] = day; mem["t"] = {}
    for hz in ("0", "1"):
        z = (cat.get("hz") or {}).get(hz)
        if not z:
            continue
        for d in z.get("dropped", []):
            mem["t"].setdefault(d["t"], d.get("why") or [])
        keep = []
        for c in z["list"]:
            if c["t"] in mem["t"] and not c.get("fall"):
                z.setdefault("dropped", []).append({"t": c["t"], "chg": c.get("chg"),
                                                     "why": ["오늘 앞서 하락 신호로 빠진 종목 — 같은 날 다시 추천 안 함"] + mem["t"][c["t"]][:2]})
                continue
            keep.append(c)
        z["list"] = keep


# ── 고정 기록과 적중률 ──
def ledger(cat: dict, prices: dict, path: Path, now_et: datetime, session_day: date) -> dict:
    book = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    have = {(e["day"], e["hz"]) for e in book}
    t_ = now_et.time()
    # 오늘: 본장 시작 15분 뒤 첫 실행에 고정 (진입가 = 그때 가격)
    if now_et.weekday() < 5 and dtime(9, 45) <= t_ < dtime(16, 0) and (session_day.isoformat(), "0") not in have:
        for c in cat["hz"].get("0", {}).get("list", [])[:30]:
            book.append({"day": session_day.isoformat(), "hz": "0", "t": c["t"], "ref": c["px"], "n": c["n"],
                         "eng": {k: v["rank"] for k, v in c["eng"].items()}, "warn": bool(c["warn"]), "res": None})
    # 프장: 08:30~09:30 첫 실행에 고정 → 그날 정규장 고가로 채점 / 데이장: 20:00~03:59 → 다음 정규장 고가로 채점
    for key, ok in (("p", dtime(8, 30) <= t_ < dtime(9, 30)), ("n", t_ >= dtime(20, 0) or t_ < dtime(4, 0))):
        day = session_day.isoformat()
        if ok and now_et.weekday() != 5 and (day, key) not in have:
            for c in cat["hz"].get("0", {}).get("list", [])[:30]:
                book.append({"day": day, "hz": key, "t": c["t"], "ref": c["px"], "n": c["n"],
                             "eng": {k: v["rank"] for k, v in c["eng"].items()}, "warn": bool(c["warn"]), "res": None,
                             "after": t_ >= dtime(20, 0)})
    # 1거래일: 장 마감 뒤 첫 실행에 고정 (진입가 = 종가) → 다음 거래일 고가로 채점
    if now_et.weekday() < 5 and t_ >= dtime(16, 5) and (session_day.isoformat(), "1") not in have:
        for c in cat["hz"].get("1", {}).get("list", [])[:30]:
            book.append({"day": session_day.isoformat(), "hz": "1", "t": c["t"], "ref": c["px"], "n": c["n"],
                         "eng": {k: v["rank"] for k, v in c["eng"].items()}, "warn": bool(c["warn"]), "res": None})
    # 채점
    for e in book:
        if e["res"] is not None:
            continue
        df = prices.get(e["t"])
        if df is None or not len(df):
            continue
        d0 = date.fromisoformat(e["day"])
        if e["hz"] in ("0", "p") or (e["hz"] == "n" and not e.get("after")):
            row = df[[ts.date() == d0 for ts in df.index]]
            if len(row) and (now_et.date() > d0 or t_ >= dtime(16, 30)):
                hi = float(row["High"].iloc[0])
                e["hi"] = round((hi / e["ref"] - 1) * 100, 1)
                e["res"] = e["hi"] >= HIT["0"]
        elif e["hz"] == "n":                                   # 20시 이후 고정 → 다음 정규장
            nxt = df[[ts.date() > d0 for ts in df.index]]
            if len(nxt) and (nxt.index[0].date() < now_et.date() or t_ >= dtime(16, 30)):
                e["hi"] = round((float(nxt["High"].iloc[0]) / e["ref"] - 1) * 100, 1)
                e["res"] = e["hi"] >= HIT["0"]
        else:
            nxt = df[[ts.date() > d0 for ts in df.index]]
            if len(nxt) and (nxt.index[0].date() < now_et.date() or t_ >= dtime(16, 30)):
                hi = float(nxt["High"].iloc[0])
                e["hi"] = round((hi / e["ref"] - 1) * 100, 1)
                e["res"] = e["hi"] >= HIT["1"]
    book = book[-6000:]
    path.write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
    # 적중률: 엔진별 · 겹친 엔진 수별 (최근 20거래일)
    st = {}
    for hz in ("0", "p", "n", "1"):
        xs = [e for e in book if e["hz"] == hz and e["res"] is not None]
        days = sorted({e["day"] for e in xs})[-20:]
        xs = [e for e in xs if e["day"] in days]
        rate = lambda ys: {"k": sum(y["res"] for y in ys), "n": len(ys),
                           "r": round(sum(y["res"] for y in ys) / len(ys) * 100, 1) if ys else None}
        st[hz] = {"days": len(days), "all": rate(xs),
                  "eng": {k: rate([e for e in xs if k in e["eng"] and e["eng"][k] <= 10]) for k in ENG},
                  "by_n": {str(n): rate([e for e in xs if (e["n"] >= 3 if n == 3 else e["n"] == n)]) for n in (1, 2, 3)},
                  "focus": rate([e for e in xs if e["n"] >= 3 and not e["warn"]]),
                  "th": HIT.get(hz, HIT["0"])}
    return st


# ── 🎯 실제 적중 기록으로 순위 다시 매기기 ──
def _bucket(r: int) -> str:
    return "1-3" if r <= 3 else "4-5" if r <= 5 else "6-10" if r <= 10 else "11+"


def rerank(cat: dict, path: Path) -> dict:
    """지난 포착 기록에서 '엔진 × 순위 구간'별 실제 적중률을 구해서
    종목마다 가장 믿을 만한 근거(적중률이 높은 엔진·순위)를 붙이고 그 순서로 정렬.
    표본이 적은 칸은 전체 평균 쪽으로 당겨서(수축) 우연히 높게 나온 칸을 믿지 않음."""
    try:
        book = [e for e in json.loads(path.read_text(encoding="utf-8")) if e.get("res") is not None]
    except Exception:
        return {}
    table = {}
    for hz, pool in (("0", ("0", "p", "n")), ("1", ("1",))):
        B = [e for e in book if e["hz"] in pool]
        if len(B) < 30:
            continue
        base = sum(e["res"] for e in B) / len(B)
        cnt = {}
        for e in B:
            for k, r in e["eng"].items():
                c = cnt.setdefault((k, _bucket(r)), [0, 0])
                c[0] += e["res"]; c[1] += 1
        PRIOR = 8
        rate = {k: ((a + PRIOR * base) / (n + PRIOR), n) for k, (a, n) in cnt.items()}
        table[hz] = {"base": round(base * 100, 1), "n": len(B),
                     "cells": {f"{k}|{b}": [round(v * 100, 1), n] for (k, b), (v, n) in rate.items()}}
        z = (cat.get("hz") or {}).get(hz)
        if not z:
            continue
        for c in z["list"]:
            best = max(((rate.get((k, _bucket(v["rank"])), (base, 0)), k, v["rank"]) for k, v in c["eng"].items()),
                       key=lambda x: x[0][0], default=None)
            if best:
                (v_, n_), k_, r_ = best
                c["est"] = round(v_ * 100, 1)
                c["est_k"] = k_
                c["est_r"] = _bucket(r_)
                c["est_n"] = n_
        z["list"].sort(key=lambda c: (len(c["fall"]), -(c.get("est") or 0), -c["n"], c["avg"]))
    return table
