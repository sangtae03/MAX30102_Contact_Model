"""WF-PPG(손목·손가락 동시 측정)에서 같은 특징·같은 규칙이 부위에 따라 어떻게 달라지는지 확인한다.

손가락 채널로 정한 고정 규칙(주기성·SNR)이 손목 신호에서 맥박이 있는데도 소실로 판정하는 비율을 센다.
데이터: figshare 10.6084/m9.figshare.27011998 (CC BY 4.0). external_data/wf_ppg/data/ 아래에 풀어 두면 된다.
센서마다 샘플링 속도가 달라서(69~629 Hz) 시간 기준 40 ms 구간 평균으로 25 Hz를 만든다.
"""
import argparse
from pathlib import Path

import numpy as np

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


def main():
    parser = argparse.ArgumentParser(description="WF-PPG 손목 대 손가락 비교")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--stride", type=int, default=4, help="창 간격(초)")
    args = parser.parse_args()
    try:
        check(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"오류  {error}\n")


if __name__ == "__main__":
    main()
