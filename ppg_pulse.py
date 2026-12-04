"""MAX30102 파형 기반 맥파 상태 모델.

판정 모드가 둘이다. 둘 다 절대 진폭은 쓰지 않는다.
- 실시간 모드(기본, 실제 상황): 개인 기준 없이 창마다 파형이 맥박다운지(주기성·맥박 대역 SNR·기저선 변화)만 본다.
  첫 창(약 7초)부터 판정한다.
- 개인화 모드(--personal): 착용 직후 20초에 잰 그 사람·그 부위의 기준에서 얼마나 달라졌는지(진폭 비, SNR 변화)를
  함께 본다. 맥이 약한 사람도 자기 기준과 비교하므로 맥이 약한 것과 사라진 것을 가를 수 있다.
no_contact / pulse / weak / absent 네 상태를 판정한다. 손가락과 손목에 같은 모델을 쓴다(성능은 부위마다 다르다. README "센서 위치").

PPG만으로는 움직임과 맥파를 구분하지 못하므로(외부 22명 데이터로 확인) 움직임 상태는 두지 않는다.
대신 absent가 연속으로 나올 때만 정지하고, 외부 데이터로 오작동 STOP 횟수를 검증한다.
"""
import argparse
import csv
import json
import random
import re
import zlib
from collections import deque
from datetime import date
from pathlib import Path
from time import monotonic
from uuid import uuid4

import joblib
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt
from serial import Serial, SerialException
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ppg_contact import SAMPLE_RATE, read_sample


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_pulse"
EXTERNAL_DIR = ROOT / "data_external"
SIMULATED_DIR = ROOT / "data_simulated"
PROFILE_DIR = ROOT / "profiles"          # enroll이 저장하는 개인 기준(개인 정보이므로 git에 올리지 않는다)
SITES = ("finger", "wrist", "arm")
PILOT_MODEL_PATH = ROOT / "pulse_model_pilot.joblib"
MODEL_PATH = ROOT / "pulse_model.joblib"
RESULTS_DIR = ROOT / "results"

WINDOW = 5 * SAMPLE_RATE    # 판정 창 5초
WARMUP = 2 * SAMPLE_RATE    # 필터 안정화용 앞 2초
STRIDE = SAMPLE_RATE        # 1초마다 판정
SETTLE = SAMPLE_RATE        # 자세를 잡은 뒤 버리는 1초
STATES = ("no_contact", "pulse", "weak", "absent")
PILOT_STATES = ("pulse", "weak", "absent")  # 시험 학습: 비접촉은 시뮬레이션하지 않는다
RAMP_SECONDS, RAMP_FADE = 70, (25, 35)          # 지연 시뮬레이션: 전체 길이와 맥박이 줄어드는 구간(초)
SIM_SCALES = (0.5, 0.35, 0.25)             # 시뮬레이션 약화 정도(맥박 대역 진폭 배율)
STATE_NAMES = {"no_contact": "비접촉", "pulse": "맥파 있음", "weak": "맥파 약화", "absent": "맥파 소실"}
PROMPTS = {
    "no_contact": "센서에서 손가락을 완전히 떼고",
    "pulse": "검지를 센서 창에 가볍게 올리고 움직이지 말고",
    "weak": "검지를 가볍게 올린 채 다른 손으로 검지 뿌리를 중간 힘으로 쥐고",
    "absent": "검지를 가볍게 올린 채 다른 손으로 검지 뿌리를 꽉 쥐고",
}
EXTERNAL_STATES = ("pulse", "motion", "icu", "wrist")  # 외부 데이터: 정상 맥파(손가락·손목), 움직임, ICU 환자(모두 맥파 소실이 아님)
WRIST_SESSION = re.compile(r"[A-Za-z0-9]+_k\d+")  # prepare_wf_ppg.py가 만드는 손목 세션 이름(사람_k번호)
WRIST_SECONDS = 50          # simulate: 손목은 세션마다 최대 이만큼만 쓴다(사람당 합계는 --max-seconds)
# 고정 규칙 R: 주기성과 SNR이 모두 낮으면 소실. 초기값은 외부 22명 정상 맥파 분포(주기성 5분위수 0.66,
# SNR 5분위수 11.6 dB)보다 충분히 낮게 잡았다. 직접 수집한 소실 데이터로 다시 맞춰야 한다.
RULE_PERIODICITY = 0.5
RULE_SNR_DB = 8.0
RAMP_PHASES = (  # (초, 라벨, 안내)
    (30, "pulse", "검지를 가볍게 올리고 유지(앞 20초가 개인 기준 진폭이 됩니다)"),
    (10, "ramp", "검지 뿌리를 점점 세게 쥐기"),
    (10, "absent", "꽉 쥔 채 유지"),
    (5, "release", "손을 풀고 가볍게 올린 채 유지"),
)
SAFETY = "안전: 압박은 한 번에 20초 이내로 하고, 저림·통증·변색이 있으면 즉시 손을 푸세요."

CSV_FIELDS = ("state", "seq", "red", "ir")
FEATURES = ("log_dc", "periodicity", "snr_db", "drift", "ac", "log_rel_ac", "d_snr_db")
CONTACT_COLS = [0]          # 접촉 판별: DC 수준만 사용
# 상태 판별: SNR · 기저선 변화(진폭 무관) + 개인 기준 대비 진폭(log_rel_ac) · 개인 기준 대비 SNR 변화(d_snr_db).
# 주기성은 손목에서 소실 모의와 거의 구분되지 않아(AUROC 0.54, 손가락 0.98) 상태 판별에서 뺐다.
STATE_COLS = [2, 3, 5, 6]
# 실시간 모드(개인 기준 없음): 창 하나의 파형만으로 판별한다. 개인 기준을 못 쓰므로 주기성도 함께 쓴다.
LIVE_COLS = [1, 2, 3]
LIVE_STOP_VALUES = (5, 8, 12)  # train이 비교하는 실시간 모드의 연속 N창
AC_COL = 4                 # 진폭(AC). 기준선(A)과 개인 기준 진폭에 쓴다
# 맥박 대역 진폭이 이보다 작으면(0.05 카운트, 1 LSB 미만) 파형이 없는 창이다(센서 멈춤·포화로 신호가 상수). 이런 창은
# SNR 0 dB·주기성 -1이라는 학습 범위 밖 값이 돼서 모델이 "맥파 있음"으로 잘못 보므로, 모델과 무관하게 소실로 본다.
FLAT_AC = 0.05
SNR_COL = 2                 # 맥박 대역 SNR. 개인 기준 SNR과 기준 게이트에 쓴다
BASELINE_WINDOWS = 20       # 착용 직후 개인 기준을 재는 창 수(1초 간격이므로 20초)
BASELINE_STATES = ("pulse", "icu", "wrist")  # 기준을 재는 정상 맥파 구간의 라벨
# 기준 구간의 SNR 중앙값이 이보다 낮으면 맥박이 잡음과 구분되지 않아 기준으로 쓰지 않는다.
# 소실 모의 창의 SNR 중앙값은 손가락·손목 모두 약 -4.5 dB이고 95분위는 0.9(손가락)~4.2 dB(손목)이다.
BASELINE_MIN_SNR_DB = 3.0
LAGS = range(SAMPLE_RATE * 60 // 180, SAMPLE_RATE * 60 // 40 + 1)  # 심박 40–180 bpm
SOS = butter(2, (0.5, 4.0), btype="bandpass", fs=SAMPLE_RATE, output="sos")
HIGHPASS = butter(2, 5.0, btype="highpass", fs=SAMPLE_RATE, output="sos")
FREQS = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
PULSE_BINS = (FREQS >= 0.7) & (FREQS <= 3.0)
NOISE_BINS = (FREQS >= 5.0) & (FREQS <= 12.0)
HANN = np.hanning(WINDOW)
WEAK_SCALES = (1.0, 0.5, 0.25, 0.125)


# ---------------------------------------------------------------- 특징

def periodicity(x):
    """심박 범위 지연에서 자기 자신과의 최대 상관(진폭과 무관, -1~1)."""
    best = -1.0
    for lag in LAGS:
        a, b = x[:-lag] - x[:-lag].mean(), x[lag:] - x[lag:].mean()
        denom = np.sqrt((a @ a) * (b @ b))
        if denom > 0:
            best = max(best, float(a @ b / denom))
    return best


def window_features(raw):
    """raw: IR 원시값 WARMUP + WINDOW개. 마지막 WINDOW개의 특징을 돌려준다.

    필터를 창마다 새로 돌리므로 학습·실시간·펌웨어가 같은 계산을 한다.
    """
    raw = np.asarray(raw, dtype=float)
    filtered = sosfilt(SOS, raw - raw[0])[WARMUP:]
    x = raw[WARMUP:]
    dc = max(float(x.mean()), 1.0)
    t = np.arange(WINDOW)
    slope, intercept = np.polyfit(t, x, 1)
    spectrum = np.abs(np.fft.rfft((x - slope * t - intercept) * HANN)) ** 2
    snr_db = 10 * np.log10((spectrum[PULSE_BINS].sum() + 1e-9) / (spectrum[NOISE_BINS].sum() + 1e-9))
    return np.array((np.log10(dc), periodicity(filtered), snr_db,
                     abs(slope) * WINDOW / dc, float(filtered.std())))


def windows_of(raw):
    for end in range(WARMUP + WINDOW, len(raw) + 1, STRIDE):
        yield end, window_features(raw[end - WARMUP - WINDOW:end])


def baseline_stats(features):
    """착용 직후 창들의 (AC 중앙값, SNR 중앙값). 그 사람(그 착용·그 부위)의 기준이다."""
    head = np.asarray(features)[:BASELINE_WINDOWS]
    return np.array([max(float(np.median(head[:, AC_COL])), 1e-9), float(np.median(head[:, SNR_COL]))])


def baseline_usable(base):
    """기준 구간의 SNR이 맥박과 잡음을 가를 만큼 높은가."""
    return bool(np.asarray(base)[..., 1] >= BASELINE_MIN_SNR_DB)


def add_relative(X, base):
    """5열 특징 뒤에 개인 기준 대비 두 값을 붙여 7열로 만든다: log(AC / 기준 AC)와 SNR - 기준 SNR(dB).

    사람마다 진폭이 최대 14.5배 달라도 자기 기준과 비교하면 같은 척도가 된다. 움직임은 기준보다 커지고
    맥파 소실은 작아져서, SNR로는 구분되지 않는 두 경우를 가르는 데 쓴다. SNR 변화는 부위 차이를 줄인다:
    손목은 정상일 때도 SNR이 손가락보다 10 dB 가까이 낮지만(중앙값 7.3 대 16.2), 자기 기준에서 얼마나
    떨어졌는지는 부위와 상관없이 같은 뜻이다. base는 (AC, SNR) 한 쌍 또는 행마다의 (n, 2) 배열이다.
    """
    X = np.atleast_2d(X)
    base = np.atleast_2d(base)
    return np.column_stack([X, np.log(np.maximum(X[:, AC_COL], 1e-9) / np.maximum(base[:, 0], 1e-9)),
                            X[:, SNR_COL] - base[:, 1]])


def person_baselines(X, y, groups, runs):
    """그룹(세션 또는 사람)마다 첫 정상 구간(BASELINE_STATES)의 처음 BASELINE_WINDOWS개 창으로 기준 (AC, SNR)을 구한다."""
    bases = {}
    for group in dict.fromkeys(groups):
        mask = (groups == group) & np.isin(y, BASELINE_STATES)
        if not mask.any():
            raise ValueError(f"{group}: 기준을 잴 정상 맥파({'·'.join(BASELINE_STATES)}) 구간이 없습니다.")
        bases[group] = baseline_stats(X[mask & (runs == runs[mask][0])])
    return bases


def relative_dataset(X, y, groups, runs, bases=None):
    """(7열 특징, 그룹별 기준). bases를 주면 그 기준을 쓴다(약화 데이터에도 약화 전 기준을 쓰기 위함)."""
    bases = bases or person_baselines(X, y, groups, runs)
    return add_relative(X, np.array([bases[g] for g in groups])), bases


def weaken(raw, scale, seed=0):
    """맥박 대역 성분을 scale배로 줄여 '맥이 약한 사람'(scale=0이면 맥파 소실)을 모의한다.

    줄어든 만큼 맥박 대역에 센서 노이즈를 채워 노이즈 밀도는 그대로 유지한다. 노이즈 크기는 5 Hz 위
    성분(거의 노이즈)으로 추정한 백색 노이즈 가정이다. 실제 소실·약화 데이터를 대신하지 못한다.
    """
    scale = np.asarray(scale, dtype=float)  # 숫자 하나 또는 샘플마다의 배율
    if np.all(scale == 1.0) or len(raw) < WARMUP + WINDOW:
        return raw
    centered = raw - raw.mean()
    band = sosfiltfilt(SOS, centered)
    nyquist = SAMPLE_RATE / 2
    sigma = sosfiltfilt(HIGHPASS, centered).std() / np.sqrt((nyquist - 5.0) / nyquist)
    noise = sosfiltfilt(SOS, np.random.default_rng(seed).normal(0, sigma, len(raw)))
    return raw - (1 - scale) * band + np.sqrt(np.maximum(0.0, 1 - scale ** 2)) * noise


# ---------------------------------------------------------------- 데이터 입출력

def person_id(text):
    if not re.fullmatch(r"[A-Za-z0-9]{1,20}", text):
        raise argparse.ArgumentTypeError("영문·숫자 1–20자로 입력하세요. 예: p1, hyejeong")
    return text


def record(port, count, deadline=None):
    deadline = deadline or monotonic() + 2 * count / SAMPLE_RATE + 5
    return [read_sample(port, deadline) for _ in range(count)]


def write_csv(path, rows, verbose=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    with pending.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_FIELDS)
        writer.writerows(rows)
    pending.replace(path)
    if verbose:
        print(f"저장 완료 {path.name}", flush=True)


def load_runs(path, split_on_label=True):
    """시퀀스가 끊기지 않은(필요하면 라벨도 같은) 구간마다 (라벨 배열, IR 배열)을 돌려준다."""
    runs, labels, values, previous = [], [], [], None
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            label, seq, ir = row["state"], int(row["seq"]), int(row["ir"])
            broken = previous is not None and seq != (previous + 1) % 2**32
            if values and (broken or (split_on_label and label != labels[-1])):
                runs.append((labels, np.asarray(values, dtype=float)))
                labels, values = [], []
            labels.append(label)
            values.append(ir)
            previous = seq
    if values:
        runs.append((labels, np.asarray(values, dtype=float)))
    return runs


def build_dataset(data_dir, scale=1.0, states=STATES):
    """(특징, 상태, 사람, 세션, 연속 구간 ID). 같은 구간 ID의 창은 1초 간격으로 이어진다."""
    X, y, people, sessions, runs = [], [], [], [], []
    for path in sorted(data_dir.glob("pulse_*.csv")):
        _, person, session, _ = path.stem.split("_")
        for index, (labels, raw) in enumerate(load_runs(path)):
            if labels[0] not in states:
                raise ValueError(f"{path.name}에 알 수 없는 상태 {labels[0]!r}가 있습니다.")
            for _, features in windows_of(weaken(raw, scale)):
                X.append(features)
                y.append(labels[0])
                people.append(person)
                sessions.append(f"{person}_{session}")
                runs.append(f"{path.stem}#{index}")
    if not X:
        raise ValueError(f"{data_dir}에 학습할 pulse_*.csv 데이터가 없습니다. collect부터 실행하세요.")
    return np.array(X), np.array(y), np.array(people), np.array(sessions), np.array(runs)


def rule_absent(X):
    """고정 규칙 R: 주기성과 SNR이 모두 낮은 창."""
    return (X[:, 1] < RULE_PERIODICITY) & (X[:, 2] < RULE_SNR_DB)


def count_stops(flags, run_ids, stop_windows):
    """구간마다 소실이 stop_windows번 연속된 횟수(= 규칙이 STOP을 낼 횟수)."""
    stops = streak = 0
    previous = None
    for flag, run_id in zip(flags, run_ids):
        if run_id != previous:
            streak, previous = 0, run_id
        streak = streak + 1 if flag else 0
        stops += streak == stop_windows
    return stops


def load_external(directory):
    """외부 22명 데이터(정상 맥파·움직임). 없으면 None."""
    if not directory.exists():
        print(f"\n외부 데이터 폴더 {directory}가 없어 오작동 검증을 건너뜁니다. prepare_ptt.py convert를 먼저 실행하세요.")
        return None
    X, y, people, sessions, runs = build_dataset(directory, states=EXTERNAL_STATES)
    # 기준: 사람마다 첫 정상 구간(pulse·icu)의 처음 20초. 손목 세션은 따로 착용한 것이므로 세션마다 잰다.
    groups = np.where(y == "wrist", sessions, people)
    X, bases = relative_dataset(X, y, groups, runs)
    return X, y, people, runs, groups, bases


def external_check(external, detectors):
    """외부 데이터(정상 맥파·움직임)에서 소실로 잘못 판정해 STOP이 나오는 횟수를 센다.

    detectors: [(이름, 창마다 소실 판정, 연속 N창, 기준 게이트 적용 여부)]. 게이트를 적용하는 판정기(개인화 모드)는
    기준 구간 SNR이 미달인 세션을 실제로는 판정하지 않으므로, 통과한 세션만의 값을 따로 보여 준다.
    접촉 모델은 센서 밝기(DC)에 의존해 장비가 다르면 쓸 수 없으므로, 진폭과 무관한 상태 모델만 검증한다.
    B·L(모델)은 외부 데이터를 학습에 쓰지 않은 독립 검증이다(시험 학습에서는 사람 단위로 분리한다).
    R(규칙)의 초기값은 같은 정상 맥파 분포를 보고 정했으므로 독립 검증이 아니다.
    """
    X, y, people, runs, groups, bases = external
    print(f"\n외부 데이터 오작동 검증 (사람 {len(np.unique(people))}명, 소실이 N창 연속이면 STOP)")
    print("구간            판정기                 N   소실 판정 창   오작동 STOP  (분량)")
    for label, name in (("pulse", "정상 맥파(손가락)"), ("motion", "움직임(걷기·달리기)"), ("icu", "ICU 환자(BIDMC)"),
                        ("wrist", "정상 맥파(손목)")):
        mask = y == label
        if not mask.any():
            continue
        for detector, absent, n, gated in detectors:
            print(f"{name:<14} {detector:<20} {n:>2} {absent[mask].mean():>10.2%}   {count_stops(absent[mask], runs[mask], n):>8}회  "
                  f"({mask.sum() / 3600:.1f}시간)")
            if not gated:
                continue
            found = list(dict.fromkeys(groups[mask]))
            passed = [g for g in found if baseline_usable(bases[g])]
            if len(passed) < len(found):
                keep = mask & np.isin(groups, passed)
                print(f"{'':<14} {detector + ', 게이트 통과':<20} {n:>2} {absent[keep].mean():>10.2%}   "
                      f"{count_stops(absent[keep], runs[keep], n):>8}회  "
                      f"({keep.sum() / 3600:.1f}시간, 세션 {len(passed)}/{len(found)}개 통과)")


# ---------------------------------------------------------------- 모델

def fit_model(X, y):
    touching = y != "no_contact"
    contact = None  # 비접촉 데이터가 없는 시험 학습에서는 접촉 모델을 만들지 않는다.
    if not touching.all():
        contact = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
        contact.fit(X[:, CONTACT_COLS], touching)
    state = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    state.fit(X[touching][:, STATE_COLS], y[touching])
    live = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    live.fit(X[touching][:, LIVE_COLS], y[touching])
    return {"contact": contact, "state": state, "state_live": live, "features": FEATURES,
            "baseline_windows": BASELINE_WINDOWS, "window": WINDOW, "warmup": WARMUP, "stride": STRIDE}


def predict_states(model, X, personal=True):
    """personal=True: 개인 기준을 붙인 7열 특징. False: 개인 기준 없는 실시간 모드(5열 이상이면 된다)."""
    X = np.atleast_2d(X)
    if personal:
        states = model["state"].predict(X[:, STATE_COLS])
    else:
        states = model["state_live"].predict(X[:, LIVE_COLS])
    states = np.where(X[:, AC_COL] < FLAT_AC, "absent", states)  # 파형이 없는(상수) 창은 모델 대신 소실로 본다
    if model["contact"] is None:
        return states
    touching = model["contact"].predict(X[:, CONTACT_COLS]).astype(bool)
    return np.where(touching, states, "no_contact")


def amplitude_ratio(X, y, sessions):
    """기준선 A: 같은 세션 'pulse' 창의 AC 중앙값 대비 비율(개인 기준 진폭 대비)."""
    ratio = np.full(len(X), np.nan)
    for session in np.unique(sessions):
        mask = sessions == session
        baseline = X[mask & (y == "pulse"), AC_COL]
        if len(baseline):
            ratio[mask] = X[mask, AC_COL] / max(float(np.median(baseline)), 1e-9)
    return ratio


def fit_threshold(ratio, y):
    """맥파 있음(pulse·weak)과 소실(absent)을 가장 잘 가르는 비율 임계값."""
    mask = np.isin(y, ("pulse", "weak", "absent")) & np.isfinite(ratio)
    truth = y[mask] == "absent"
    best, best_score = 0.0, -1.0
    for threshold in np.unique(ratio[mask]):
        score = balanced_accuracy_score(truth, ratio[mask] <= threshold)
        if score > best_score:
            best, best_score = float(threshold), score
    return best


def train(args):
    states = PILOT_STATES if args.pilot else STATES
    if args.pilot:
        if args.model == MODEL_PATH:
            args.model = PILOT_MODEL_PATH
        args.results = args.results / "pilot"
        print("시험 학습: 맥파 약화·소실이 실제 수집이 아닌 시뮬레이션 데이터입니다. 실제 성능을 보장하지 않습니다.")
    datasets = {scale: build_dataset(args.data, scale) for scale in WEAK_SCALES}
    X, y, people, sessions, runs = datasets[1.0]
    # 개인 기준 진폭은 약화 전 신호에서 잰다. 약화한 데이터는 "착용 때보다 약해진" 상황이 된다.
    _, bases = relative_dataset(X, y, sessions, runs)
    datasets = {scale: (relative_dataset(Xs, ys, ss, rs, bases)[0], ys, ps, ss, rs)
                for scale, (Xs, ys, ps, ss, rs) in datasets.items()}
    X = datasets[1.0][0]
    missing = sorted(set(states) - set(y))
    if missing:
        raise ValueError(f"수집되지 않은 상태가 있습니다: {', '.join(missing)}")

    groups, unit = people, "사람"
    if len(np.unique(people)) < 2:
        groups, unit = sessions, "세션"
        print("주의: 한 사람 데이터뿐이라 세션 단위로 검증합니다. 사람 간 일반화는 확인되지 않습니다.")
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("검증하려면 최소 2명 또는 2세션의 데이터가 필요합니다.")

    external = load_external(args.external)
    ext_absent = {mode: np.zeros(len(external[0]), dtype=bool) for mode in (True, False)} if external else None

    predicted = {scale: np.empty(len(y), dtype=object) for scale in WEAK_SCALES}
    predicted_live = {scale: np.empty(len(y), dtype=object) for scale in WEAK_SCALES}
    a_absent = {scale: np.zeros(len(y), dtype=bool) for scale in WEAK_SCALES}
    for train_idx, test_idx in GroupKFold(n_splits=min(n_groups, 5)).split(X, y, groups):
        model = fit_model(X[train_idx], y[train_idx])
        threshold = fit_threshold(amplitude_ratio(X[train_idx], y[train_idx], sessions[train_idx]),
                                  y[train_idx])
        for scale, (Xs, ys, _, ss, _) in datasets.items():
            predicted[scale][test_idx] = predict_states(model, Xs[test_idx])
            predicted_live[scale][test_idx] = predict_states(model, Xs[test_idx], personal=False)
            ratio = amplitude_ratio(Xs[test_idx], ys[test_idx], ss[test_idx])
            a_absent[scale][test_idx] = ratio <= threshold
        if external:  # 학습 데이터에 같은 사람이 있으면 그 사람을 뺀 모델로 검증한다
            held_out = np.isin(external[2], np.unique(people[test_idx]))
            for personal in (True, False):
                ext_absent[personal][held_out] = predict_states(model, external[0][held_out], personal) == "absent"

    labels = list(states)
    print(f"\n{unit} {n_groups}개 / 5초 창 {len(y)}개 / {unit} 단위 교차검증")
    print(f"{len(labels)}상태 균형 정확도 {balanced_accuracy_score(y, predicted[1.0].astype(str)):.1%}")
    print(classification_report(y, predicted[1.0].astype(str), labels=labels, zero_division=0))
    print("혼동행렬 (행=실제, 열=예측):", " ".join(labels))
    print(confusion_matrix(y, predicted[1.0].astype(str), labels=labels))

    present, absent = np.isin(y, ("pulse", "weak")), y == "absent"
    rows = []
    print("\n모의 약한 맥 비교  A=개인 기준 진폭 비율 임계값  B=파형 모델  R=고정 규칙(주기성·SNR)")
    print("맥 세기   맥 있음을 맥 있음으로 (A / B / R)        소실을 소실로 (A / B / R)")
    for scale in WEAK_SCALES:
        b_pred = predicted[scale].astype(str)
        r_absent = rule_absent(datasets[scale][0])
        row = (scale,
               float(np.mean(~a_absent[scale][present])), float(np.mean(np.isin(b_pred[present], ("pulse", "weak")))),
               float(np.mean(~r_absent[present])),
               float(np.mean(a_absent[scale][absent])), float(np.mean(b_pred[absent] == "absent")),
               float(np.mean(r_absent[absent])))
        rows.append(row)
        print(f"{scale:>6.1%}   {row[1]:>8.1%} / {row[2]:>6.1%} / {row[3]:<6.1%}      "
              f"{row[4]:>8.1%} / {row[5]:>6.1%} / {row[6]:.1%}")
    print("모의 약한 맥은 녹화한 맥파 성분을 줄여 만든 데이터입니다. 실제 약한 맥 사용자 결과가 아닙니다.")

    wrist = np.array([bool(WRIST_SESSION.fullmatch(s)) for s in sessions])
    if wrist.any() and not wrist.all():
        for title, preds in (("개인화 모드 B", predicted), ("실시간 모드 L(개인 기준 없음, 기준 게이트도 없음)", predicted_live)):
            print(f"\n위치별 {title}  맥 있음을 맥 있음으로 / 소실을 소실로")
            print("맥 세기       손가락              손목")
            for scale in WEAK_SCALES:
                pred = preds[scale].astype(str)
                cells = [f"{np.mean(np.isin(pred[present & m], ('pulse', 'weak'))):>6.1%} / "
                         f"{np.mean(pred[absent & m] == 'absent'):>6.1%}" for m in (~wrist, wrist)]
                print(f"{scale:>6.1%}   {cells[0]}     {cells[1]}")
        print("실시간 모드는 개인 기준이 없어서, '맥 있음을 맥 있음으로'가 낮은 칸(맥이 처음부터 약한 경우)에서는 약한 맥을 소실로 "
              "오판한다. 약한 맥과 소실을 가르려면 개인화 모드의 기준이 필요하다.")

    # 처음부터 약한 사람: 기준 구간 자체가 약해서 게이트(SNR 미달)에 걸리는 비율
    print(f"\n기준 게이트(기준 SNR {BASELINE_MIN_SNR_DB:.0f} dB 미만이면 측정 거부)에 걸리는 세션 비율 (처음부터 맥이 약한 경우)")
    print("맥 세기       손가락    손목")
    for scale, (Xs, ys, _, ss, rs) in datasets.items():
        rejected = {}
        for group in np.unique(ss):
            mask = (ss == group) & (ys == "pulse")
            if mask.any():
                first = mask & (rs == rs[mask][0])
                rejected[group] = not baseline_usable(baseline_stats(Xs[first]))
        flags = np.array(list(rejected.values()))
        site = np.array([bool(WRIST_SESSION.fullmatch(g)) for g in rejected])
        cells = [f"{flags[site == w].mean():>6.0%}" if (site == w).any() else "    - " for w in (False, True)]
        print(f"{scale:>6.1%}   {cells[0]}    {cells[1]}")

    args.results.mkdir(parents=True, exist_ok=True)
    curve = args.results / "weak_pulse_curve.csv"
    with curve.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pulse_scale", "A_present_ok", "B_present_ok", "R_present_ok",
                         "A_absent_ok", "B_absent_ok", "R_absent_ok"))
        writer.writerows(rows)
    print(f"비교 결과 저장 {curve}")

    model = fit_model(X, y)
    if external:  # 학습 데이터에 없는 사람은 최종 모델로 검증한다
        fresh = ~np.isin(external[2], people)
        for personal in (True, False):
            ext_absent[personal][fresh] = predict_states(model, external[0][fresh], personal) == "absent"
        detectors = [("B 개인화", ext_absent[True], args.stop_seconds, True)]
        detectors += [("L 실시간", ext_absent[False], n, False) for n in sorted({*LIVE_STOP_VALUES, args.live_stop_seconds})]
        detectors += [("R 고정 규칙", rule_absent(external[0]), args.stop_seconds, False)]
        external_check(external, detectors)
    model["stop_windows"] = args.stop_seconds
    model["stop_windows_live"] = args.live_stop_seconds
    model["pilot"] = args.pilot
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"모델 저장 완료 {args.model}")


def latency(args):
    """정상 맥파가 서서히 사라지는 상황을 사람마다 시뮬레이션해, 그 사람을 뺀 모델의 STOP 지연을 잰다.

    사람마다 원본 정상 맥파 70초: 25초까지 정상, 25~35초에 맥박 대역이 1에서 0으로 선형 감소, 이후 소실.
    지연은 맥박이 완전히 사라진 35초부터 STOP까지의 시간이다. 음수이면 완전히 사라지기 전에 정지한 것이다.
    """
    X, y, people, sessions, runs = build_dataset(args.data)
    X, _ = relative_dataset(X, y, sessions, runs)
    sources = {}
    site_of = {}
    for path in sorted(args.source.glob("pulse_*_01.csv")):
        _, person, activity, _ = path.stem.split("_")
        wrist = bool(WRIST_SESSION.fullmatch(f"{person}_{activity}"))
        if person in sources or person not in people or not (wrist or activity == "sit"):
            continue
        for labels, raw in load_runs(path):
            if labels[0] == ("wrist" if wrist else "pulse") and len(raw) >= RAMP_SECONDS * SAMPLE_RATE:
                sources[person], site_of[person] = raw[:RAMP_SECONDS * SAMPLE_RATE], "손목" if wrist else "손가락"
                break
    if len(sources) < 2:
        raise ValueError("70초 이상 이어진 정상 맥파를 가진 사람이 2명 미만입니다.")
    envelope = np.ones(RAMP_SECONDS * SAMPLE_RATE)
    start, end = RAMP_FADE[0] * SAMPLE_RATE, RAMP_FADE[1] * SAMPLE_RATE
    envelope[start:end] = np.linspace(1, 0, end - start)
    envelope[end:] = 0.0

    # 판정기마다 {사람: (창 끝 시각, 소실 판정, 판정을 시작하는가)}. 개인화 모드(B)와 R은 기준 게이트를 통과해야 시작한다.
    absent_series = {"B 개인화": {}, "L 실시간": {}, "R 고정 규칙": {}}
    persons = np.array(sorted(sources))
    for train_idx, test_idx in GroupKFold(n_splits=min(len(np.unique(people)), 5)).split(X, y, people):
        model = fit_model(X[train_idx], y[train_idx])
        for person in set(people[test_idx]) & set(persons):
            raw = weaken(sources[person], envelope, zlib.crc32(person.encode()))
            ends, features = zip(*windows_of(raw))
            ends, features = np.array(ends), np.array(features)
            times = ends / SAMPLE_RATE
            live_absent = predict_states(model, features, personal=False) == "absent"  # 개인 기준 없이 첫 창부터
            # 기준: 맥박이 줄어들기 시작하기 전(25초까지) 창
            base = baseline_stats(features[ends <= RAMP_FADE[0] * SAMPLE_RATE])
            features = add_relative(features, base)
            usable = baseline_usable(base)  # 기준 SNR이 낮으면 개인화 모드는 실제로는 판정을 시작하지 않는다
            absent_series["B 개인화"][person] = (times, predict_states(model, features) == "absent", usable)
            absent_series["L 실시간"][person] = (times, live_absent, True)
            absent_series["R 고정 규칙"][person] = (times, rule_absent(features), usable)

    print(f"\n맥파 소실 지연 시뮬레이션 ({RAMP_FADE[0]}~{RAMP_FADE[1]}초 선형 감소, 이후 소실)")
    print("개인화 모드(B)·R은 기준 게이트를 통과한 사람만, 실시간 모드(L)는 모두 판정한다.")
    print("위치    연속 N창  판정기        STOP이 안 난 사람  지연 중앙값(초)  10~90% 범위(초)   소실 전 조기 STOP")
    rows = []
    for site in dict.fromkeys(site_of.values()):
        everyone = [p for p in sources if site_of[p] == site]
        passed = [p for p in everyone if absent_series["B 개인화"][p][2]]
        print(f"{site}: {len(everyone)}명 중 {len(passed)}명이 기준 게이트 통과")
        for n in args.stop_values:
            for detector, series in absent_series.items():
                group = [p for p in everyone if series[p][2]]
                delays, early, missed = [], 0, 0
                for person in group:
                    times, absent, _ = series[person]
                    streak, stop_time = 0, None
                    for time, flag in zip(times, absent):
                        streak = streak + 1 if flag else 0
                        if streak == n:
                            stop_time = time
                            break
                    if stop_time is None:
                        missed += 1
                        continue
                    delays.append(stop_time - RAMP_FADE[1])
                    early += stop_time < RAMP_FADE[1]
                if not delays:
                    print(f"{site:<4} {n:>7}  {detector:<12} {missed:>4}/{len(group)}명")
                    continue
                low, mid, high = np.percentile(delays, (10, 50, 90))
                rows.append((site, n, detector, len(group), missed, mid, low, high, early / len(group)))
                print(f"{site:<4} {n:>7}  {detector:<12} {missed:>4}/{len(group):<3}명      {mid:>9.1f}      {low:>6.1f}~{high:<6.1f}      {early / len(group):>6.0%}")
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / "latency.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "stop_windows", "detector", "people", "missed_people", "median_delay_s", "p10_s", "p90_s", "early_stop_fraction"))
        writer.writerows(rows)
    print(f"지연 평가 저장 {path}")
    print("맥박이 사라지는 과정은 시뮬레이션이며, 지연은 5초 창과 연속 조건의 영향을 받습니다. 실제 조임에서의 지연이 아닙니다.")


def simulate(args):
    """외부 정상 맥파(pulse)로 맥파 약화·소실 시험 데이터를 만든다. 실제 수집 데이터가 아니다."""
    if args.out.resolve() == DATA_DIR.resolve():
        raise ValueError("시뮬레이션 데이터를 실제 수집 폴더에 만들 수 없습니다. 다른 --out을 지정하세요.")
    counts = {"pulse": 0, "weak": 0, "absent": 0}
    left = {}        # 손목: 사람마다 남은 샘플 수(세션이 여러 개여도 사람당 합계는 --max-seconds)
    weak_runs = 0    # 약화 배율을 구간마다 돌려 쓴다. 사람마다 구간이 적어도 모든 배율이 학습에 고루 들어간다
    for path in sorted(args.source.glob("pulse_*_01.csv")):
        _, person, activity, _ = path.stem.split("_")
        wrist = bool(WRIST_SESSION.fullmatch(f"{person}_{activity}"))
        if not wrist and activity != "sit":
            continue
        rows = {state: [] for state in counts}
        if wrist:
            budget = min(left.setdefault(person, args.max_seconds * SAMPLE_RATE), WRIST_SECONDS * SAMPLE_RATE)
        else:
            budget = args.max_seconds * SAMPLE_RATE
        start, seq = budget, 0
        for index, (labels, raw) in enumerate(load_runs(path)):
            if labels[0] != ("wrist" if wrist else "pulse") or len(raw) < WARMUP + WINDOW:
                continue
            raw = raw[:budget]
            if len(raw) < WARMUP + WINDOW:
                break
            budget -= len(raw)
            seed = zlib.crc32(f"{person}{activity}{index}".encode())
            variants = {"pulse": raw,
                        "weak": weaken(raw, SIM_SCALES[weak_runs % len(SIM_SCALES)], seed),
                        "absent": weaken(raw, 0.0, seed + 1)}
            weak_runs += 1
            for state, values in variants.items():
                rows[state] += [(state, seq + i, int(round(v * 0.6)), max(0, int(round(v))))
                                for i, v in enumerate(values)]
            seq += len(raw) + 10  # 구간 사이에 시퀀스 간격을 둬서 서로 이어지지 않게 한다
            if budget <= 0:
                break
        if wrist:
            left[person] -= start - budget
        for number, state in enumerate(counts, 1):
            if rows[state]:
                write_csv(args.out / f"pulse_{person}_{activity}_{number:02}.csv", rows[state], verbose=False)
                counts[state] += len(rows[state])
    if not any(counts.values()):
        raise ValueError(f"{args.source}에 pulse_*_sit_01.csv가 없습니다. prepare_ptt.py convert를 먼저 실행하세요.")
    print(f"저장 완료 {args.out}  " + ", ".join(f"{state} {n // SAMPLE_RATE}초" for state, n in counts.items()))
    print("약화·소실은 정상 맥파에서 맥박 대역만 줄여 만든 시뮬레이션입니다. 실제 수집 데이터가 아닙니다.")


# ---------------------------------------------------------------- 실행 명령

def collect(args):
    print(SAFETY)
    session = uuid4().hex[:8]
    with Serial(args.port, 115200, timeout=0.2) as port:
        read_sample(port, monotonic() + 5)
        for repeat in range(1, args.repeats + 1):
            rows = []
            order = random.sample(STATES, len(STATES))
            for index, state in enumerate(order, 1):
                input(f"[{repeat}/{args.repeats} · {index}/{len(order)}] {PROMPTS[state]} Enter를 누르세요. ")
                port.reset_input_buffer()
                print(f"{args.seconds}초간 유지하세요.", flush=True)
                record(port, SETTLE)
                rows += [(state, *sample) for sample in record(port, args.seconds * SAMPLE_RATE)]
                print("완료. 손을 푸세요.", flush=True)
            write_csv(args.data / f"pulse_{args.person}_{session}_{repeat:02}.csv", rows)


def ramp(args):
    print(SAFETY)
    session = uuid4().hex[:8]
    total = sum(seconds for seconds, _, _ in RAMP_PHASES) * SAMPLE_RATE
    with Serial(args.port, 115200, timeout=0.2) as port:
        read_sample(port, monotonic() + 5)
        for trial in range(1, args.trials + 1):
            input(f"[{trial}/{args.trials}] 검지를 센서에 가볍게 올리고 Enter를 누르세요. 안내에 따라 움직이세요. ")
            port.reset_input_buffer()
            record(port, SETTLE)
            rows, deadline = [], monotonic() + 2 * total / SAMPLE_RATE + 5
            for seconds, label, guide in RAMP_PHASES:
                print(f"→ {guide} ({seconds}초)", flush=True)
                rows += [(label, *sample) for sample in record(port, seconds * SAMPLE_RATE, deadline)]
            print("완료. 손을 푸세요.", flush=True)
            write_csv(args.data / f"ramp_{args.person}_{session}_{trial:02}.csv", rows)


def load_model(path):
    model = joblib.load(path)
    if tuple(model.get("features", ())) != FEATURES or "state_live" not in model:
        raise ValueError(f"{path.name}은 이전 특징 구성(또는 실시간 모드가 없는 모델)입니다. train으로 다시 학습하세요.")
    return model


def warn_if_pilot(model):
    if model.get("pilot"):
        print("주의: 시험 학습 모델입니다. 약화·소실이 시뮬레이션 데이터로 학습돼 실제 성능을 보장하지 않습니다.")


class StopRule:
    """맥파 소실이 stop_windows번 연속되면 STOP, 이후 맥파가 돌아오면 재조임 신호."""

    def __init__(self, stop_windows):
        self.stop_windows, self.absent_run, self.stopped = stop_windows, 0, False

    def update(self, state):
        self.absent_run = self.absent_run + 1 if state == "absent" else 0
        if not self.stopped and self.absent_run >= self.stop_windows:
            self.stopped = True
            return "STOP"
        if self.stopped and state == "pulse":
            return "RETIGHTEN"
        return ""


def timeline(args):
    model = load_model(args.model)
    warn_if_pilot(model)
    rule = StopRule(args.stop_seconds or (model["stop_windows"] if args.personal else model["stop_windows_live"]))
    out_rows, stop_time, ramp_start, base = [], None, None, None
    for labels, raw in load_runs(args.file, split_on_label=False):
        if ramp_start is None and "ramp" in labels:
            ramp_start = labels.index("ramp") / SAMPLE_RATE
        windows = list(windows_of(raw))
        if args.personal:
            quiet = [f for end, f in windows if labels[end - 1] == "pulse"]  # 압박 전 가볍게 올린 구간
            if quiet:
                base = baseline_stats(quiet)
                if not baseline_usable(base):
                    print(f"주의: 기준 구간의 SNR이 {base[1]:.1f} dB로 {BASELINE_MIN_SNR_DB:.0f} dB 미만입니다. "
                          "live --personal에서는 이 기준을 쓰지 않고 위치를 조정하라고 안내합니다.")
            if base is None:
                raise ValueError(f"{args.file.name}에 기준을 잴 pulse 구간이 없습니다. ramp로 수집한 파일을 쓰세요.")
        for end, features in windows:
            if args.personal:
                features = add_relative(features, base)[0]
            state = str(predict_states(model, features, args.personal)[0])
            event = rule.update(state)
            seconds = end / SAMPLE_RATE
            if event == "STOP" and stop_time is None:
                stop_time = seconds
            out_rows.append((f"{seconds:.0f}", labels[end - 1], state, event,
                             f"{features[1]:.2f}", f"{features[2]:.1f}"))
            print(f"{seconds:5.0f}s  구간 {labels[end - 1]:<8} 판정 {STATE_NAMES[state]:<6} {event}")
    if stop_time is None:
        print("STOP이 나오지 않았습니다.")
    elif ramp_start is not None:
        print(f"압박 시작 {ramp_start:.0f}s → STOP {stop_time:.0f}s (창 끝 기준, 차이 {stop_time - ramp_start:.0f}s)")
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / f"timeline_{args.file.stem}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time_s", "phase", "state", "event", "periodicity", "snr_db"))
        writer.writerows(out_rows)
    print(f"타임라인 저장 {path}")


class WearBaseline:
    """착용 직후 BASELINE_WINDOWS개 창으로 개인 기준(진폭 AC와 SNR)을 잡는다.

    기준을 잡는 동안과, 그 구간의 SNR이 BASELINE_MIN_SNR_DB 미만이라 맥박이 잡음과 구분되지 않을 때는
    상태를 판정하지 않는다. 기준을 못 잡은 채로 자동 정지를 쓰면 오작동이나 소실 놓침이 생길 수 있어서다.
    """

    def __init__(self, windows=BASELINE_WINDOWS, fixed=None):
        """fixed: 저장해 둔 개인 기준(enroll). 주면 기준을 재지 않고 처음부터 그 기준을 쓴다."""
        self.windows, self.fixed = windows, fixed
        self.reset()

    def reset(self):
        self.collected, self.base = [], self.fixed

    def update(self, features):
        """창 특징(5열) 하나를 넣는다. (7열 특징 또는 None, 안내 문구)를 돌려준다."""
        if self.base is None:
            self.collected.append(features)
            if len(self.collected) < self.windows:
                return None, f"기준 측정 중 {len(self.collected)}/{self.windows}"
            base = baseline_stats(self.collected)
            self.reset()
            if not baseline_usable(base):
                return None, (f"맥파가 잘 잡히지 않아(SNR {base[1]:.1f} dB < {BASELINE_MIN_SNR_DB:.0f} dB) 기준을 잴 수 없습니다. "
                              "센서 위치·압력을 조정하세요(다시 측정)")
            self.base = base
        return add_relative(features, self.base)[0], ""


def touching(model, features):
    """접촉 모델이 있으면 접촉 여부, 없으면(시험 학습 모델) 항상 접촉으로 본다."""
    if model["contact"] is None:
        return True
    return bool(model["contact"].predict(np.asarray(features)[CONTACT_COLS].reshape(1, -1))[0])


def serial_windows(port):
    """시리얼에서 1초마다 5초 창의 특징을 낸다. 시퀀스가 끊기면 버퍼를 비우고 다시 채운다."""
    buffer, since, previous = deque(maxlen=WARMUP + WINDOW), 0, None
    port.reset_input_buffer()
    while True:
        seq, _, ir = read_sample(port, monotonic() + 5)
        if previous is not None and seq != (previous + 1) % 2**32:
            buffer.clear()
        previous = seq
        buffer.append(ir)
        since += 1
        if len(buffer) < buffer.maxlen or since < STRIDE:
            continue
        since = 0
        yield window_features(buffer)


def profile_path(person, site):
    return PROFILE_DIR / f"{person}_{site}.json"


def make_profile(measurements, person, site):
    """재착용마다 잰 (AC, SNR) 기준들의 중앙값을 개인 프로필로 만든다. 하나라도 게이트를 못 넘으면 ValueError."""
    stats = np.array(measurements, dtype=float)
    if len(stats) == 0 or not all(baseline_usable(row) for row in stats):
        raise ValueError("기준 SNR이 3 dB 미만인 측정이 있어 프로필을 만들 수 없습니다.")
    base = np.median(stats, axis=0)
    return {"person": person, "site": site, "ac": float(base[0]), "snr": float(base[1]), "repeats": len(stats),
            "measurements": stats.tolist(), "baseline_windows": BASELINE_WINDOWS, "sample_rate": SAMPLE_RATE,
            "created": date.today().isoformat()}


def load_profile(path):
    """(기준 (AC, SNR), 프로필). 센서 설정이 다르거나 기준이 게이트 미달이면 ValueError."""
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if profile.get("sample_rate") != SAMPLE_RATE:
        raise ValueError(f"{path}: 샘플링 속도가 다른 프로필입니다. enroll을 다시 하세요.")
    base = np.array([profile["ac"], profile["snr"]], dtype=float)
    if not baseline_usable(base):
        raise ValueError(f"{path}: 기준 SNR {base[1]:.1f} dB가 {BASELINE_MIN_SNR_DB:.0f} dB 미만이라 쓸 수 없습니다.")
    return base, profile


def enroll(args):
    """구매 후 한 번 하는 개인 진단: 센서를 새로 착용하는 측정을 여러 번 해서 기준의 중앙값을 프로필로 저장한다.

    한 번만 재면 그 착용의 우연(압력·위치)이 기준이 돼서 이후 오작동이 늘어난다. 분석용 실험(손목 27명)에서
    한 번 저장하면 오작동이 시간당 8.8회, 세 번의 중앙값은 0.4회였다(착용마다 새로 재면 1.4~2.0회).
    """
    print("센서는 가볍게 대기만 하고 압박하지 마세요. 측정마다 센서를 떼었다가 새로 착용합니다.")
    measurements, attempts = [], 0
    with Serial(args.port, 115200, timeout=0.2) as port:
        while len(measurements) < args.repeats:
            attempts += 1
            if attempts > 2 * args.repeats:
                raise ValueError("맥파가 잘 잡히지 않아 프로필을 만들지 못했습니다. 센서 위치·압력을 바꿔 다시 하세요.")
            input(f"[{len(measurements) + 1}/{args.repeats}] 센서를 새로 착용하고 가만히 있을 준비가 되면 Enter를 누르세요. ")
            collected = []
            for features in serial_windows(port):
                collected.append(features)
                print(f"기준 측정 중 {len(collected)}/{BASELINE_WINDOWS}", flush=True)
                if len(collected) == BASELINE_WINDOWS:
                    break
            base = baseline_stats(collected)
            if not baseline_usable(base):
                print(f"맥파가 잘 잡히지 않아(SNR {base[1]:.1f} dB < {BASELINE_MIN_SNR_DB:.0f} dB) 이 측정은 버립니다. "
                      "센서 위치·압력을 조정하세요.")
                continue
            measurements.append(base)
            print(f"측정 {len(measurements)}: 진폭 {base[0]:.1f}, SNR {base[1]:.1f} dB", flush=True)
    profile = make_profile(measurements, args.person, args.site)
    ratio = max(m[0] for m in measurements) / min(m[0] for m in measurements)
    path = args.profiles / f"{args.person}_{args.site}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"프로필 저장 {path}  (진폭 {profile['ac']:.1f}, SNR {profile['snr']:.1f} dB, 측정 간 진폭 비 최대/최소 {ratio:.1f}배)")
    print("측정 간 진폭 비가 클수록 착용마다 신호가 달라 기준이 불안정하다는 뜻입니다.")


def live(args):
    model = load_model(args.model)
    warn_if_pilot(model)
    stored = None
    if args.profile:
        stored, profile = load_profile(args.profile)
        args.personal = True
    rule = StopRule(args.stop_seconds or (model["stop_windows"] if args.personal else model["stop_windows_live"]))
    baseline = WearBaseline(model.get("baseline_windows", BASELINE_WINDOWS), fixed=stored)
    windows = 0
    if stored is not None:
        print(f"개인화 모드(저장된 기준 {profile['person']}·{profile['site']}, {profile['created']}): 버퍼가 차면(약 7초) "
              "바로 판정합니다. 종료하려면 Ctrl+C를 누르세요.", flush=True)
    elif args.personal:
        print(f"개인화 모드(착용마다 기준 측정): 버퍼를 채운 뒤(약 7초) 개인 기준을 {baseline.windows}초 동안 잽니다. "
              "이 동안은 판정하지 않으니 센서를 가볍게 대고 가만히 있으세요. 종료하려면 Ctrl+C를 누르세요.", flush=True)
    else:
        print("실시간 모드: 버퍼가 차면(약 7초) 바로 판정합니다. 개인 기준은 쓰지 않아서 맥이 처음부터 약한 사람은 "
              "소실과 구분되지 않을 수 있습니다. 종료하려면 Ctrl+C를 누르세요.", flush=True)
    with Serial(args.port, 115200, timeout=0.2) as port:
        for features in serial_windows(port):
            windows += 1
            if not touching(model, features):
                baseline.reset()  # 착용마다 재는 모드는 다시 착용하면 기준을 새로 잰다(저장한 기준은 유지)
                print(STATE_NAMES["no_contact"], flush=True)
            elif not args.personal:
                state = str(predict_states(model, features, personal=False)[0])
                event = rule.update(state)
                print(f"{STATE_NAMES[state]:<6} 주기성 {features[1]:.2f}  SNR {features[2]:5.1f}dB  {event}", flush=True)
            else:
                extended, note = baseline.update(features)
                if extended is None:
                    print(note, flush=True)
                else:
                    state = str(predict_states(model, extended)[0])
                    event = rule.update(state)
                    print(f"{STATE_NAMES[state]:<6} 주기성 {features[1]:.2f}  SNR {features[2]:5.1f}dB  "
                          f"기준 대비 진폭 {np.exp(extended[5]):.2f}배  SNR 변화 {extended[6]:+5.1f}dB  {event}", flush=True)
            if args.windows is not None and windows >= args.windows:
                break


def main():
    parser = argparse.ArgumentParser(description="MAX30102 파형 기반 맥파 상태 모델")
    commands = parser.add_subparsers(dest="command", required=True)
    for handler in (collect, ramp, enroll, train, simulate, latency, timeline, live):
        command = commands.add_parser(handler.__name__)
        command.set_defaults(handler=handler)
        if handler in (collect, ramp, enroll, live):
            command.add_argument("--port", default="COM16")
        if handler in (collect, ramp, enroll):
            command.add_argument("--person", type=person_id, required=True)
        if handler is enroll:
            command.add_argument("--site", choices=SITES, required=True, help="센서를 붙이는 부위(부위마다 따로 진단)")
            command.add_argument("--repeats", type=int, default=3, choices=range(1, 6), metavar="1-5",
                                 help="새로 착용하며 재는 횟수(기준은 그 중앙값, 기본 3)")
            command.add_argument("--profiles", type=Path, default=PROFILE_DIR)
        if handler in (collect, ramp, train):
            command.add_argument("--data", type=Path, default=DATA_DIR)
        if handler in (train, timeline, live):
            command.add_argument("--model", type=Path, default=MODEL_PATH)
            command.add_argument("--stop-seconds", type=int, default=5 if handler is train else None,
                                 help="개인화 모드에서 맥파 소실이 몇 초 연속되면 STOP할지(실시간 모드는 --live-stop-seconds)"
                                 if handler is train else "맥파 소실이 몇 초 연속되면 STOP할지(생략하면 모델에 저장된 값)")
        if handler is train:
            command.add_argument("--live-stop-seconds", type=int, default=8,
                                 help="실시간 모드(개인 기준 없음)에서 맥파 소실이 몇 초 연속되면 STOP할지")
        if handler in (timeline, live):
            command.add_argument("--personal", action="store_true",
                                 help="개인화 모드: 착용 직후 개인 기준을 재고 그 기준 대비로 판정(기본은 기준 없는 실시간 모드)")
        if handler in (train, timeline):
            command.add_argument("--results", type=Path, default=RESULTS_DIR)
        if handler is latency:
            command.add_argument("--data", type=Path, default=SIMULATED_DIR)
            command.add_argument("--source", type=Path, default=EXTERNAL_DIR)
            command.add_argument("--results", type=Path, default=RESULTS_DIR / "pilot")
            command.add_argument("--stop-values", type=int, nargs="+", default=[3, 5, 8, 12], help="비교할 연속 N창")
        if handler is simulate:
            command.add_argument("--source", type=Path, default=EXTERNAL_DIR)
            command.add_argument("--out", type=Path, default=SIMULATED_DIR)
            command.add_argument("--max-seconds", type=int, default=150, help="사람마다 사용할 정상 맥파 최대 길이(초)")
        if handler is train:
            command.add_argument("--pilot", action="store_true",
                                 help="시뮬레이션 약화·소실 데이터로 하는 시험 학습(실제 모델이 아님)")
            command.add_argument("--external", type=Path, default=EXTERNAL_DIR,
                                 help="prepare_ptt.py convert로 만든 외부 데이터 폴더(오작동 검증용)")
        if handler is collect:
            command.add_argument("--repeats", type=int, default=2, choices=range(1, 6), metavar="1-5")
            command.add_argument("--seconds", type=int, default=20, choices=range(10, 31), metavar="10-30")
        if handler is ramp:
            command.add_argument("--trials", type=int, default=2, choices=range(1, 6), metavar="1-5")
        if handler is timeline:
            command.add_argument("file", type=Path, help="ramp로 수집한 CSV 파일")
        if handler is live:
            command.add_argument("--windows", type=int, help="생략하면 Ctrl+C까지 계속 판정")
            command.add_argument("--profile", type=Path, help="enroll로 저장한 개인 프로필(주면 개인화 모드, 기준 측정 없이 바로 판정)")

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, SerialException, ValueError, KeyError, EOFError) as error:
        parser.exit(1, f"오류  {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\n중지했습니다. 이미 저장된 파일은 사용할 수 있습니다.\n")


if __name__ == "__main__":
    main()
