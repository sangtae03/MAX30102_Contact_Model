"""오토인코더 복원 오차와 파형 특징을 로지스틱 회귀(스태킹)로 합쳐 소실을 판정하는 비교 실험. PyTorch 필요.

각 "가지"가 점수를 내고, 가중치는 복원 오차가 아니라 소실 탐지 목적(소실 대 그 밖)으로 따로 학습한다.
  가지 1  주기성·SNR·기저선 변화(진폭과 무관, ppg_pulse.py의 특징)
  가지 2  개인 기준 대비 진폭: log(AC / 착용 직후 AC). 움직임은 기준보다 커지고 소실은 작아진다.
  가지 3  웨이블릿 오토인코더 복원 오차: log(오차 / 착용 직후 오차) (ppg_cnn.py)
라벨: 소실 = 모의 소실(맥박 대역 0배). 소실 아님 = 정상 맥파 + 모의 약화(0.5·0.25배) (+ 움직임, 변형에 따라).
오토인코더 점수는 그 사람을 학습에 쓰지 않은 모델로 낸 값(안쪽 교차검증)만 스태커 학습에 쓴다.

평가는 ppg_cnn.py와 같다. 사람 단위 교차검증으로 정상·움직임 오작동 STOP, 모의 약화·소실 판정 비율, 소실 지연을 재고,
ICU 환자(BIDMC 53명)는 22명 전체로 학습한 최종 모델로 독립 확인한다.
움직임을 학습에 넣은 변형에서는 움직임이 더는 독립 검증이 아니다(학습에 쓰지 않은 사람의 움직임이라는 뜻만 남는다).
"""
import argparse
import csv
import time
import zlib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import ppg_cnn as cnn
import ppg_pulse as pulse
from ppg_pulse import SAMPLE_RATE, STRIDE, WARMUP, WINDOW, weaken

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "stack"
COLUMNS = ("periodicity", "snr_db", "drift", "log_rel_ac", "log_rel_err")
AE_COL = 4
SIM_SCALES = cnn.SIM_SCALES          # (0.5, 0.25, 0.125, 0.0) 모의 약화·소실 배율
WEAK_TRAIN = (0.5, 0.25)             # '맥박 약함(소실 아님)'으로 학습하는 배율. 0.125는 회색 지대라 학습에서 뺀다.
WEAK_START = (0.5, 0.25, 0.125)      # 평소부터 약한 사람: 착용 직후 기준도 약화한 신호에서 잡는다
WEAK_RAMP = (0.5, 0.25)              # 평소부터 약한 사람의 맥박이 그 상태에서 완전히 사라지는 경우
RAMP_PRE_WINDOWS = (pulse.RAMP_FADE[0] * SAMPLE_RATE - (WARMUP + WINDOW)) // STRIDE + 1  # 감소 시작 전 창 수
# 이름: (사용 열, 움직임을 '소실 아님'으로 학습할지)
VARIANTS = {
    "A 특징3 (기존 방식)": ((0, 1, 2), False),
    "B 특징3 + 움직임학습": ((0, 1, 2), True),
    "C 특징3 + 상대진폭 + 움직임학습": ((0, 1, 2, 3), True),
    "D 특징3 + AE": ((0, 1, 2, 4), False),
    "E 특징3 + 상대진폭 + AE": ((0, 1, 2, 3, 4), False),
    "F 특징3 + 상대진폭 + AE + 움직임학습": ((0, 1, 2, 3, 4), True),
    "G 특징3 + 상대진폭": ((0, 1, 2, 3), False),
}
AE_ONLY = "AE 단독 (99.5분위 임계)"


# ---------------------------------------------------------------- 구간과 점수

class Run:
    """한 구간: 원시 신호를 만드는 함수와 창별 파형 특징(1초 간격)."""

    def __init__(self, key, make_raw):
        self.key, self.make_raw = key, make_raw
        self.features = np.array([f for _, f in pulse.windows_of(make_raw())])


def build_runs(person, kinds):
    runs = {"pulse": [], "motion": [], "sim": {scale: [] for scale in SIM_SCALES}, "ramp": None, "wramp": {}}
    for i, raw in enumerate(kinds["pulse"]):
        runs["pulse"].append(Run((person, "pulse", i), lambda raw=raw: raw))
        for scale in SIM_SCALES:
            runs["sim"][scale].append(Run((person, "sim", scale, i), lambda raw=raw, i=i, scale=scale:
                                          weaken(raw, scale, zlib.crc32(f"{person}{i}".encode()))))
    for i, raw in enumerate(kinds["motion"]):
        runs["motion"].append(Run((person, "motion", i), lambda raw=raw: raw))
    source = next((r for r in kinds["pulse"] if len(r) >= pulse.RAMP_SECONDS * SAMPLE_RATE), None)
    if source is not None:
        runs["ramp"] = Run((person, "ramp"), lambda: cnn.ramp_signal(source, person))
        for scale in WEAK_RAMP:  # 처음부터 scale배로 약한 신호가 25~35초에 사라진다
            runs["wramp"][scale] = Run((person, "wramp", scale), lambda scale=scale: cnn.ramp_signal(
                weaken(source, scale, zlib.crc32(f"{person}w{scale}".encode())), person))
    return runs


def log_errors(models, run):
    """오토인코더 로그 복원 오차(구성원 평균). 평탄한 창은 매우 큰 값."""
    values = [np.log(np.clip(cnn.window_errors(model, run.key, run.make_raw), 1e-9, 1e6)) for model in models]
    result = np.mean(values, axis=0)
    if len(result) != len(run.features):
        raise ValueError(f"{run.key}: 창 수 불일치 {len(result)} 대 {len(run.features)}")
    return result


def baselines(models, run, count=cnn.BASELINE_SECONDS):
    """착용 직후 구간의 (AC 중앙값, 로그 복원 오차 중앙값)."""
    return (max(float(np.median(run.features[:count, 4])), 1e-9),
            float(np.median(log_errors(models, run)[:count])))


def matrix(models, run, base_ac, base_err):
    f = run.features
    return np.column_stack([f[:, 1], f[:, 2], f[:, 3], np.log(np.maximum(f[:, 4], 1e-9) / base_ac),
                            log_errors(models, run) - base_err])


def score_person(models, runs, evaluation=False):
    """한 사람의 모든 구간을 특징 행렬로. 기준은 같은 사람의 첫 정상 구간 처음 20초."""
    base_ac, base_err = baselines(models, runs["pulse"][0])
    out = {"pulse": [matrix(models, r, base_ac, base_err) for r in runs["pulse"]],
           "motion": [matrix(models, r, base_ac, base_err) for r in runs["motion"]],
           "sim": {scale: [matrix(models, r, base_ac, base_err) for r in runs["sim"][scale]] for scale in SIM_SCALES}}
    if evaluation:
        # 평소부터 약한 사람: 기준을 정상 맥파가 아니라 약화한 신호 자신의 처음 20초에서 잡는다
        out["weakstart"] = {scale: [matrix(models, r, *baselines(models, r)) for r in runs["sim"][scale]]
                            for scale in WEAK_START}
        if runs["ramp"] is not None:
            out["ramp"] = matrix(models, runs["ramp"], *baselines(models, runs["ramp"], RAMP_PRE_WINDOWS))
            out["wramp"] = {scale: matrix(models, run, *baselines(models, run, RAMP_PRE_WINDOWS))
                            for scale, run in runs["wramp"].items()}
    return out


# ---------------------------------------------------------------- 스태커

def training_matrix(scored, persons, with_motion):
    X, y = [], []

    def add(arrays, label):
        for array in arrays:
            X.append(array)
            y.append(np.full(len(array), label))

    for p in persons:
        s = scored[p]
        add(s["pulse"], 0)
        for scale in WEAK_TRAIN:
            add(s["sim"][scale], 0)
        add(s["sim"][0.0], 1)
        if with_motion:
            add(s["motion"], 0)
    return np.vstack(X), np.concatenate(y)


def fit_detectors(scored, persons, percentile):
    detectors, stackers = {}, {}
    for name, (cols, with_motion) in VARIANTS.items():
        X, y = training_matrix(scored, persons, with_motion)
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        model.fit(X[:, cols], y)
        detectors[name] = lambda A, m=model, c=list(cols): m.predict_proba(A[:, c])[:, 1] >= 0.5
        stackers[name] = model
    normal = np.concatenate([a[:, AE_COL] for p in persons for a in scored[p]["pulse"]])
    threshold = float(np.percentile(normal, percentile))
    detectors[AE_ONLY] = lambda A, t=threshold: A[:, AE_COL] > t
    return detectors, stackers


def stop_delay(flags, n):
    """맥박이 완전히 사라진 시각부터 STOP까지(초). STOP이 안 나면 None."""
    streak = 0
    for k, flag in enumerate(flags):
        streak = streak + 1 if flag else 0
        if streak == n:
            return (WARMUP + WINDOW + k * STRIDE) / SAMPLE_RATE - pulse.RAMP_FADE[1]
    return None


def new_tally(stops):
    return {"normal": [], "motion": [], "icu": [], "sim": {scale: [] for scale in SIM_SCALES},
            "delay": {n: [] for n in stops}, "weakstart": {scale: [] for scale in WEAK_START},
            "wdelay": {scale: {n: [] for n in stops} for scale in WEAK_RAMP}}


def evaluate(detectors, scored, persons, tally, stops):
    for p in persons:
        s = scored[p]
        for name, detect in detectors.items():
            t = tally[name]
            t["normal"] += [detect(a) for a in s["pulse"]]
            t["motion"] += [detect(a) for a in s["motion"]]
            for scale in SIM_SCALES:
                t["sim"][scale] += [detect(a) for a in s["sim"][scale]]
            for scale in WEAK_START:
                t["weakstart"][scale] += [detect(a) for a in s["weakstart"][scale]]
            if "ramp" in s:
                flags = detect(s["ramp"])
                for n in stops:
                    t["delay"][n].append(stop_delay(flags, n))
                for scale, A in s["wramp"].items():
                    flags = detect(A)
                    for n in stops:
                        t["wdelay"][scale][n].append(stop_delay(flags, n))


# ---------------------------------------------------------------- 실행

def run(args):
    cnn.use_device(args.device)
    cnn.CACHE = {}
    started = time.time()
    people, ptt, icu, train_images = cnn.prepare(args.external)
    if args.quick:  # 동작 확인용: 사람 8명, ICU 3명, 2 epoch
        ptt, icu = ptt[:8], icu[:3]
        args.folds, args.inner, args.epochs = 2, 2, 2
    cfg = cnn.Config(args.latent, args.width, args.epochs, args.lr, args.seed)
    stops = tuple(args.stop_values)

    def say(text):
        print(f"[{(time.time() - started) / 60:5.1f}분] {text}", flush=True)

    runs = {p: build_runs(p, people[p]) for p in ptt}
    icu_runs = {p: Run((p, "icu", 0), lambda raw=people[p]["icu"][0]: raw) for p in icu}
    say(f"파형 특징 계산 완료: 정상 맥파 {len(ptt)}명, ICU {len(icu)}명, 오토인코더 {cfg} x {args.members}개")

    def autoencoders(person_list, salt):
        images = np.concatenate([train_images[p] for p in person_list])
        return [cnn.fit(images, cfg._replace(seed=cfg.seed + salt + 1000 * m)) for m in range(args.members)]

    tally = {name: new_tally(stops) for name in (*VARIANTS, AE_ONLY)}
    fold_sets = [[p for i, p in enumerate(ptt) if i % args.folds == k] for k in range(args.folds)]
    for k, held in enumerate(fold_sets):
        rest = [p for p in ptt if p not in held]
        scored = {}
        for j in range(args.inner):  # 스태커 학습용 점수: 그 사람을 뺀 오토인코더로
            inner_held = rest[j::args.inner]
            models = autoencoders([p for p in rest if p not in inner_held], 100 * k + j + 1)
            for p in inner_held:
                scored[p] = score_person(models, runs[p])
        models = autoencoders(rest, 100 * k)  # 평가용: 학습에 쓰지 않은 사람의 점수
        for p in held:
            scored[p] = score_person(models, runs[p], evaluation=True)
        detectors, _ = fit_detectors(scored, rest, args.percentile)
        evaluate(detectors, scored, held, tally, stops)
        say(f"폴드 {k + 1}/{args.folds} 완료 (스태커 학습 {len(rest)}명, 평가 {len(held)}명)")

    # 최종: 22명 전체. 스태커 학습용 점수는 교차검증으로, ICU 평가용 오토인코더는 전체로 학습한다.
    scored = {}
    for j in range(args.folds):
        part = ptt[j::args.folds]
        models = autoencoders([p for p in ptt if p not in part], 5000 + j)
        for p in part:
            scored[p] = score_person(models, runs[p])
    detectors, stackers = fit_detectors(scored, ptt, args.percentile)
    final = autoencoders(ptt, 9000)
    for p in icu:
        base_ac, base_err = baselines(final, icu_runs[p])
        A = matrix(final, icu_runs[p], base_ac, base_err)
        for name, detect in detectors.items():
            tally[name]["icu"].append(detect(A))
    say("최종 모델과 ICU 평가 완료")
    report(args, tally, stackers, stops)


def report(args, tally, stackers, stops):
    hours = {kind: cnn.flag_stats(tally[AE_ONLY][kind], 5)[2] for kind in ("normal", "motion", "icu")}
    rows = []
    for n in stops:
        print(f"\n오작동 STOP (소실이 {n}창 연속이면 STOP)   분량: 정상 {hours['normal']:.1f}시간, "
              f"움직임 {hours['motion']:.1f}시간, ICU {hours['icu']:.1f}시간")
        print(f"{'판정기':<34} {'정상':>5} {'움직임':>6} {'ICU':>5}   지연 중앙값  지연 10~90%    미검출")
        for name, t in tally.items():
            counts = [cnn.flag_stats(t[kind], n)[1] for kind in ("normal", "motion", "icu")]
            delays = [d for d in t["delay"][n] if d is not None]
            missed = len(t["delay"][n]) - len(delays)
            median = float(np.median(delays)) if delays else float("nan")
            low, high = (np.percentile(delays, (10, 90)) if delays else (float("nan"),) * 2)
            print(f"{name:<34} {counts[0]:>5} {counts[1]:>6} {counts[2]:>5}   {median:>8.1f}초  "
                  f"{low:>5.1f}~{high:<5.1f}  {missed:>3}/{len(t['delay'][n])}")
            rows.append((name, n, *counts, median, missed))
    print("\n모의 약화·소실 판정 비율 (학습에 쓰지 않은 사람의 정상 맥파에서 만든 시뮬레이션. 0.0배가 소실, 0.5·0.25배는 맥박 있음)")
    print(f"{'판정기':<34} " + " ".join(f"{scale:>7.3f}배" for scale in SIM_SCALES))
    sims = []
    for name, t in tally.items():
        rates = [float(np.concatenate(t["sim"][scale]).mean()) for scale in SIM_SCALES]
        sims.append((name, *rates))
        print(f"{name:<34} " + " ".join(f"{rate:>8.1%}" for rate in rates))
    n = 5 if 5 in stops else stops[0]
    print(f"\n평소부터 약한 사람 (기준도 약화한 신호에서 잡음, {n}창 연속). 소실 판정 창 비율 / 오작동 STOP 횟수({hours['normal']:.1f}시간), "
          f"이어서 그 상태에서 맥박이 완전히 사라질 때 지연 중앙값 / 놓친 사람")
    print(f"{'판정기':<34} " + " ".join(f"{scale:>5.3f}배 비율/STOP" for scale in WEAK_START) + "   "
          + " ".join(f"{scale:>4.2f}배 소실 지연/놓침" for scale in WEAK_RAMP))
    weak = []
    for name, t in tally.items():
        parts, row = [], [name]
        for scale in WEAK_START:
            rate, count = cnn.flag_stats(t["weakstart"][scale], n)[:2]
            parts.append(f"{rate:>7.1%} /{count:>4}")
            row += [rate, count]
        tail = []
        for scale in WEAK_RAMP:
            delays = [d for d in t["wdelay"][scale][n] if d is not None]
            missed = len(t["wdelay"][scale][n]) - len(delays)
            median = float(np.median(delays)) if delays else float("nan")
            tail.append(f"{median:>6.1f}초 /{missed:>3}/{len(t['wdelay'][scale][n])}")
            row += [median, missed]
        weak.append(tuple(row))
        print(f"{name:<34} " + " ".join(f"{part:>15}" for part in parts) + "   " + "   ".join(tail))
    print("\n최종 스태커의 가중치 (표준화한 입력 기준, 양수일수록 소실 쪽)")
    for name, model in stackers.items():
        cols = VARIANTS[name][0]
        weights = model[-1].coef_[0]
        print(f"{name:<34} " + "  ".join(f"{COLUMNS[c]} {w:+.2f}" for c, w in zip(cols, weights)))
    args.results.mkdir(parents=True, exist_ok=True)
    with (args.results / "stack_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("detector", "stop_windows", "normal_stops", "motion_stops", "icu_stops", "delay_median_s", "missed"))
        writer.writerows(rows)
    with (args.results / "stack_sim.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("detector", *[f"sim_{scale}" for scale in SIM_SCALES]))
        writer.writerows(sims)
    with (args.results / "stack_weak.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("detector", *[f"weakstart_{scale}_{field}" for scale in WEAK_START for field in ("rate", "stops")],
                         *[f"wramp_{scale}_{field}" for scale in WEAK_RAMP for field in ("delay_median_s", "missed")]))
        writer.writerows(weak)
    print(f"\n저장 완료 {args.results}")


def main():
    parser = argparse.ArgumentParser(description="오토인코더 + 파형 특징 스태킹 비교")
    parser.add_argument("--external", type=Path, default=cnn.EXTERNAL_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner", type=int, default=4, help="스태커 학습용 오토인코더 점수를 내는 안쪽 교차검증 수")
    parser.add_argument("--members", type=int, default=1, help="오토인코더 구성원 수(시드만 다름, 로그 오차 평균)")
    parser.add_argument("--percentile", type=float, default=99.5, help="AE 단독 판정기의 임계 분위수")
    parser.add_argument("--stop-values", type=int, nargs="+", default=(3, 5, 8, 12))
    parser.add_argument("--latent", type=int, default=32)
    parser.add_argument("--width", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true", help="동작 확인용으로 일부 사람만 2 epoch 돌린다")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"오류  {error}\n")


if __name__ == "__main__":
    main()
