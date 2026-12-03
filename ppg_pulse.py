"""MAX30102 파형 기반 맥파 상태 모델.

진폭 크기 대신 파형이 맥박다운지(주기성, 맥박 대역 SNR)를 보고
no_contact / pulse / weak / absent / poor_signal 다섯 상태를 판정한다.
"""
import argparse
import csv
import random
import re
from collections import deque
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
MODEL_PATH = ROOT / "pulse_model.joblib"
RESULTS_DIR = ROOT / "results"

WINDOW = 5 * SAMPLE_RATE    # 판정 창 5초
WARMUP = 2 * SAMPLE_RATE    # 필터 안정화용 앞 2초
STRIDE = SAMPLE_RATE        # 1초마다 판정
SETTLE = SAMPLE_RATE        # 자세를 잡은 뒤 버리는 1초
STATES = ("no_contact", "pulse", "weak", "absent", "poor_signal")
STATE_NAMES = {"no_contact": "비접촉", "pulse": "맥파 있음", "weak": "맥파 약화",
               "absent": "맥파 소실", "poor_signal": "신호 불량"}
PROMPTS = {
    "no_contact": "센서에서 손가락을 완전히 떼고",
    "pulse": "검지를 센서 창에 가볍게 올리고 움직이지 말고",
    "weak": "검지를 가볍게 올린 채 다른 손으로 검지 뿌리를 중간 힘으로 쥐고",
    "absent": "검지를 가볍게 올린 채 다른 손으로 검지 뿌리를 꽉 쥐고",
    "poor_signal": "검지를 센서에 올린 채 천천히 문지르듯 움직이고",
}
RAMP_PHASES = (  # (초, 라벨, 안내)
    (10, "pulse", "검지를 가볍게 올리고 유지"),
    (10, "ramp", "검지 뿌리를 점점 세게 쥐기"),
    (10, "absent", "꽉 쥔 채 유지"),
    (5, "release", "손을 풀고 가볍게 올린 채 유지"),
)
SAFETY = "안전: 압박은 한 번에 20초 이내로 하고, 저림·통증·변색이 있으면 즉시 손을 푸세요."

CSV_FIELDS = ("state", "seq", "red", "ir")
FEATURES = ("log_dc", "periodicity", "snr_db", "drift", "ac")
CONTACT_COLS = [0]          # 접촉 판별: DC 수준만 사용
STATE_COLS = [1, 2, 3]      # 상태 판별: 진폭과 무관한 특징만 사용
AC_COL = 4                  # 비교용 기준선(A): 진폭
LAGS = range(SAMPLE_RATE * 60 // 180, SAMPLE_RATE * 60 // 40 + 1)  # 심박 40–180 bpm
SOS = butter(2, (0.5, 4.0), btype="bandpass", fs=SAMPLE_RATE, output="sos")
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


def weaken(raw, scale):
    """맥박 대역 성분만 scale배로 줄여 '맥이 약한 사람'을 모의한다. 센서 노이즈는 그대로 둔다."""
    if scale == 1.0 or len(raw) < WARMUP + WINDOW:
        return raw
    return raw - (1 - scale) * sosfiltfilt(SOS, raw - raw.mean())


# ---------------------------------------------------------------- 데이터 입출력

def person_id(text):
    if not re.fullmatch(r"[A-Za-z0-9]{1,20}", text):
        raise argparse.ArgumentTypeError("영문·숫자 1–20자로 입력하세요. 예: p1, hyejeong")
    return text


def record(port, count, deadline=None):
    deadline = deadline or monotonic() + 2 * count / SAMPLE_RATE + 5
    return [read_sample(port, deadline) for _ in range(count)]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    with pending.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_FIELDS)
        writer.writerows(rows)
    pending.replace(path)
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


def build_dataset(data_dir, scale=1.0):
    X, y, people, sessions = [], [], [], []
    for path in sorted(data_dir.glob("pulse_*.csv")):
        _, person, session, _ = path.stem.split("_")
        for labels, raw in load_runs(path):
            if labels[0] not in STATES:
                raise ValueError(f"{path.name}에 알 수 없는 상태 {labels[0]!r}가 있습니다.")
            for _, features in windows_of(weaken(raw, scale)):
                X.append(features)
                y.append(labels[0])
                people.append(person)
                sessions.append(f"{person}_{session}")
    if not X:
        raise ValueError(f"{data_dir}에 학습할 pulse_*.csv 데이터가 없습니다. collect부터 실행하세요.")
    return np.array(X), np.array(y), np.array(people), np.array(sessions)


# ---------------------------------------------------------------- 모델

def fit_model(X, y):
    contact = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    contact.fit(X[:, CONTACT_COLS], y != "no_contact")
    touching = y != "no_contact"
    state = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    state.fit(X[touching][:, STATE_COLS], y[touching])
    return {"contact": contact, "state": state, "features": FEATURES,
            "window": WINDOW, "warmup": WARMUP, "stride": STRIDE}


def predict_states(model, X):
    X = np.atleast_2d(X)
    touching = model["contact"].predict(X[:, CONTACT_COLS]).astype(bool)
    return np.where(touching, model["state"].predict(X[:, STATE_COLS]), "no_contact")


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
    datasets = {scale: build_dataset(args.data, scale) for scale in WEAK_SCALES}
    X, y, people, sessions = datasets[1.0]
    missing = sorted(set(STATES) - set(y))
    if missing:
        raise ValueError(f"수집되지 않은 상태가 있습니다: {', '.join(missing)}")

    groups, unit = people, "사람"
    if len(np.unique(people)) < 2:
        groups, unit = sessions, "세션"
        print("주의: 한 사람 데이터뿐이라 세션 단위로 검증합니다. 사람 간 일반화는 확인되지 않습니다.")
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        raise ValueError("검증하려면 최소 2명 또는 2세션의 데이터가 필요합니다.")

    predicted = {scale: np.empty(len(y), dtype=object) for scale in WEAK_SCALES}
    a_absent = {scale: np.zeros(len(y), dtype=bool) for scale in WEAK_SCALES}
    for train_idx, test_idx in GroupKFold(n_splits=min(n_groups, 5)).split(X, y, groups):
        model = fit_model(X[train_idx], y[train_idx])
        threshold = fit_threshold(amplitude_ratio(X[train_idx], y[train_idx], sessions[train_idx]),
                                  y[train_idx])
        for scale, (Xs, ys, _, ss) in datasets.items():
            predicted[scale][test_idx] = predict_states(model, Xs[test_idx])
            ratio = amplitude_ratio(Xs[test_idx], ys[test_idx], ss[test_idx])
            a_absent[scale][test_idx] = ratio <= threshold

    print(f"\n{unit} {n_groups}개 / 5초 창 {len(y)}개 / {unit} 단위 교차검증")
    print(f"5상태 균형 정확도 {balanced_accuracy_score(y, predicted[1.0].astype(str)):.1%}")
    print(classification_report(y, predicted[1.0].astype(str), labels=STATES, zero_division=0))
    print("혼동행렬 (행=실제, 열=예측):", " ".join(STATES))
    print(confusion_matrix(y, predicted[1.0].astype(str), labels=STATES))

    present, absent = np.isin(y, ("pulse", "weak")), y == "absent"
    rows = []
    print("\n모의 약한 맥 비교  A=개인 기준 진폭 비율 임계값  B=파형 모델")
    print("맥 세기   맥 있음을 맥 있음으로(A / B)   소실을 소실로(A / B)")
    for scale in WEAK_SCALES:
        b_pred = predicted[scale].astype(str)
        row = (scale,
               float(np.mean(~a_absent[scale][present])), float(np.mean(np.isin(b_pred[present], ("pulse", "weak")))),
               float(np.mean(a_absent[scale][absent])), float(np.mean(b_pred[absent] == "absent")))
        rows.append(row)
        print(f"{scale:>6.1%}   {row[1]:>10.1%} / {row[2]:<10.1%}       {row[3]:>8.1%} / {row[4]:.1%}")
    print("모의 약한 맥은 녹화한 맥파 성분을 줄여 만든 데이터입니다. 실제 약한 맥 사용자 결과가 아닙니다.")

    args.results.mkdir(parents=True, exist_ok=True)
    curve = args.results / "weak_pulse_curve.csv"
    with curve.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pulse_scale", "A_present_ok", "B_present_ok", "A_absent_ok", "B_absent_ok"))
        writer.writerows(rows)
    print(f"비교 결과 저장 {curve}")

    model = fit_model(X, y)
    model["stop_windows"] = args.stop_seconds
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"모델 저장 완료 {args.model}")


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
    model = joblib.load(args.model)
    rule = StopRule(args.stop_seconds or model["stop_windows"])
    out_rows, stop_time, ramp_start = [], None, None
    for labels, raw in load_runs(args.file, split_on_label=False):
        if ramp_start is None and "ramp" in labels:
            ramp_start = labels.index("ramp") / SAMPLE_RATE
        for end, features in windows_of(raw):
            state = str(predict_states(model, features)[0])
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


def live(args):
    model = joblib.load(args.model)
    rule = StopRule(args.stop_seconds or model["stop_windows"])
    buffer, since, previous, windows = deque(maxlen=WARMUP + WINDOW), 0, None, 0
    print("버퍼를 채우는 중입니다(약 7초). 종료하려면 Ctrl+C를 누르세요.", flush=True)
    with Serial(args.port, 115200, timeout=0.2) as port:
        port.reset_input_buffer()
        while args.windows is None or windows < args.windows:
            seq, _, ir = read_sample(port, monotonic() + 5)
            if previous is not None and seq != (previous + 1) % 2**32:
                buffer.clear()
            previous = seq
            buffer.append(ir)
            since += 1
            if len(buffer) < buffer.maxlen or since < STRIDE:
                continue
            since = 0
            features = window_features(buffer)
            state = str(predict_states(model, features)[0])
            event = rule.update(state)
            print(f"{STATE_NAMES[state]:<6} 주기성 {features[1]:.2f}  SNR {features[2]:5.1f}dB  {event}", flush=True)
            windows += 1


def main():
    parser = argparse.ArgumentParser(description="MAX30102 파형 기반 맥파 상태 모델")
    commands = parser.add_subparsers(dest="command", required=True)
    for handler in (collect, ramp, train, timeline, live):
        command = commands.add_parser(handler.__name__)
        command.set_defaults(handler=handler)
        if handler in (collect, ramp, live):
            command.add_argument("--port", default="COM16")
        if handler in (collect, ramp):
            command.add_argument("--person", type=person_id, required=True)
        if handler in (collect, ramp, train):
            command.add_argument("--data", type=Path, default=DATA_DIR)
        if handler in (train, timeline, live):
            command.add_argument("--model", type=Path, default=MODEL_PATH)
            command.add_argument("--stop-seconds", type=int, default=3 if handler is train else None,
                                 help="맥파 소실이 몇 초 연속되면 STOP할지")
        if handler in (train, timeline):
            command.add_argument("--results", type=Path, default=RESULTS_DIR)
        if handler is collect:
            command.add_argument("--repeats", type=int, default=2, choices=range(1, 6), metavar="1-5")
            command.add_argument("--seconds", type=int, default=20, choices=range(10, 31), metavar="10-30")
        if handler is ramp:
            command.add_argument("--trials", type=int, default=2, choices=range(1, 6), metavar="1-5")
        if handler is timeline:
            command.add_argument("file", type=Path, help="ramp로 수집한 CSV 파일")
        if handler is live:
            command.add_argument("--windows", type=int, help="생략하면 Ctrl+C까지 계속 판정")

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, SerialException, ValueError, KeyError, EOFError) as error:
        parser.exit(1, f"오류  {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\n중지했습니다. 이미 저장된 파일은 사용할 수 있습니다.\n")


if __name__ == "__main__":
    main()
