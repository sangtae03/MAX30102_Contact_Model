"""WF-PPG(손목·손가락 동시 측정)에서 같은 특징·같은 규칙이 부위에 따라 어떻게 달라지는지 확인한다.

기본 실행: 손가락 채널로 정한 고정 규칙(주기성·SNR)이 손목 신호에서 맥박이 있는데도 소실로 판정하는 비율을 센다.
--separability: 변환한 손가락·손목 데이터(data_external)에서 주기성·SNR이 정상 맥파와 소실 모의를 얼마나 가르는지 본다.
데이터: figshare 10.6084/m9.figshare.27011998 (CC BY 4.0). external_data/wf_ppg/data/ 아래에 풀어 두면 된다.
센서마다 샘플링 속도가 달라서(69~629 Hz) 시간 기준 40 ms 구간 평균으로 25 Hz를 만든다.
"""
import argparse
import zlib
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import ppg_pulse as pulse

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "external_data" / "wf_ppg" / "data" / "WF-PPG (3rd)"
STEP = 0.04
CHANNELS = {"손목 IR": "PPG_Wrist_IR", "손가락 IR(AC)": "PPG_Finger_IR_AC"}


def resample(time, values):
    """40 ms 구간 평균. 구간에 샘플이 없으면 보간한다. 20% 넘게 비면 None."""
    ok = np.isfinite(time) & np.isfinite(values)
    time, values = time[ok], values[ok]
    bins = np.floor((time - time[0]) / STEP).astype(int)
    count = np.bincount(bins)
    mean = np.bincount(bins, weights=values) / np.maximum(count, 1)
    good = count > 0
    if (~good).mean() > 0.2:
        return None
    index = np.arange(len(mean))
    return np.interp(index, index[good], mean[good])


def check(args):
    files = sorted(args.data.glob("*/*_preprocessed_*.csv"))
    if not files:
        raise ValueError(f"{args.data}에 WF-PPG 세션 파일이 없습니다.")
    features = {name: [] for name in CHANNELS}
    for path in files:
        with path.open(encoding="utf-8") as stream:
            columns = next(stream).strip().split(",")
        table = np.genfromtxt(path, delimiter=",", skip_header=1)
        for name, column in CHANNELS.items():
            x = resample(table[:, columns.index("Time")], table[:, columns.index(column)])
            if x is None:
                continue
            for end in range(pulse.WARMUP + pulse.WINDOW, len(x) + 1, args.stride * pulse.SAMPLE_RATE):
                features[name].append(pulse.window_features(x[end - pulse.WARMUP - pulse.WINDOW:end]))
    print(f"세션 {len(files)}개 / 5초 창 간격 {args.stride}초 / 소실 규칙 R: 주기성<{pulse.RULE_PERIODICITY} 그리고 SNR<{pulse.RULE_SNR_DB} dB")
    for name, rows in features.items():
        X = np.array(rows)
        quantile = lambda column: " ".join(f"{v:6.2f}" for v in np.percentile(X[:, column], (5, 50, 95)))
        print(f"{name:>12}: 창 {len(X):6d} | 주기성 5·50·95분위 {quantile(1)} | SNR dB {quantile(2)} | "
              f"맥박이 있는데 소실로 판정 {pulse.rule_absent(X).mean():.1%}")


def separability(args):
    """위치별로 특징 하나가 정상 맥파와 소실 모의(맥박 대역을 노이즈로 바꾼 신호)를 얼마나 가르는지(AUROC)."""
    pooled = {"손가락(PTT)": ([], []), "손목(WF-PPG)": ([], [])}
    need = pulse.WARMUP + pulse.WINDOW + pulse.BASELINE_WINDOWS * pulse.SAMPLE_RATE
    for path in sorted(args.external.glob("pulse_*_01.csv")):
        _, person, activity, _ = path.stem.split("_")
        wrist = bool(pulse.WRIST_SESSION.fullmatch(f"{person}_{activity}"))
        if not wrist and activity != "sit":
            continue
        real, simulated = pooled["손목(WF-PPG)" if wrist else "손가락(PTT)"]
        for index, (labels, raw) in enumerate(pulse.load_runs(path)):
            if labels[0] != ("wrist" if wrist else "pulse") or len(raw) < need:
                continue
            seed = zlib.crc32(f"{person}{activity}{index}".encode())
            for target, signal in ((real, raw), (simulated, pulse.weaken(raw, 0.0, seed))):
                # 기준 구간(앞 20창)은 빼고, 창 3개 걸러 하나씩 쓴다
                target += [f for k, (_, f) in enumerate(pulse.windows_of(signal))
                           if k >= pulse.BASELINE_WINDOWS and k % 3 == 0]
    print("정상 맥파 대 소실 모의: 특징 하나만으로 가르는 정도(AUROC, 1.0이 완벽, 0.5가 무작위)")
    print(f"{'위치':<14} {'창 수':>7}  {'주기성 AUROC':>12}  {'SNR AUROC':>9}   정상 맥파 SNR 5·50·95분위 / 소실 모의 SNR 5·50·95분위")
    for name, (real, simulated) in pooled.items():
        if not real:
            print(f"{name:<14} 데이터 없음(prepare_ptt.py·prepare_wf_ppg.py convert 필요)")
            continue
        R, S = np.array(real), np.array(simulated)
        truth = np.r_[np.zeros(len(R)), np.ones(len(S))]
        auroc = [roc_auc_score(truth, -np.r_[R[:, column], S[:, column]]) for column in (1, 2)]
        quantile = lambda X: " ".join(f"{v:6.1f}" for v in np.percentile(X[:, 2], (5, 50, 95)))
        print(f"{name:<14} {len(R):>7}  {auroc[0]:>12.3f}  {auroc[1]:>9.3f}   {quantile(R)} / {quantile(S)}")


def main():
    parser = argparse.ArgumentParser(description="WF-PPG 손목 대 손가락 비교")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--stride", type=int, default=4, help="창 간격(초)")
    parser.add_argument("--separability", action="store_true", help="위치별 주기성·SNR 구분력(변환한 data_external 사용)")
    parser.add_argument("--external", type=Path, default=pulse.EXTERNAL_DIR)
    args = parser.parse_args()
    try:
        (separability if args.separability else check)(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"오류  {error}\n")


if __name__ == "__main__":
    main()
