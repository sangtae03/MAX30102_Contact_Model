"""WF-PPG 손목 세션을 ppg_pulse.py 학습·검증 형식으로 변환한다.

손가락 데이터(prepare_ptt.py)만으로는 손목처럼 맥파가 약하고 잡음이 큰 부위를 배울 수 없어서 쓴다.
- 손목 IR(PPG_Wrist_IR)을 40 ms 구간 평균으로 25 Hz로 만든다(우리 센서의 "100 SPS 4개 평균"과 같은 창).
- 세션마다 파일 하나: pulse_w<사람>_k<세션>_01.csv, 라벨 wrist. 세션은 따로 착용한 것이므로 기준도 세션마다 잰다.
- 라벨은 "맥박이 있는 정상 측정"이다. 이 데이터셋에는 맥파 약화·소실 라벨이 없다.

데이터: figshare 10.6084/m9.figshare.27011998 (CC BY 4.0). external_data/wf_ppg/data/ 아래에 풀어 둔다.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from check_wf_ppg import DATA_DIR, resample
from ppg_pulse import EXTERNAL_DIR, SAMPLE_RATE, WARMUP, WINDOW

MIN_SECONDS = 40  # 기준 20초와 판정에 쓸 최소 길이


def convert(args):
    files = sorted(args.src.glob("*/*_preprocessed_*.csv"))
    if not files:
        raise ValueError(f"{args.src}에 WF-PPG 세션 파일이 없습니다.")
    args.out.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    seconds = 0
    for path in files:
        subject, session = path.parent.name, path.stem.split("_")[0]
        if not (subject.isalnum() and session.isdigit()):
            raise ValueError(f"{path}: 예상한 <사람>/<번호>_preprocessed_01.csv 형식이 아닙니다.")
        with path.open(encoding="utf-8") as stream:
            columns = next(stream).strip().split(",")
        table = np.genfromtxt(path, delimiter=",", skip_header=1)
        time = table[:, columns.index("Time")]
        ir = resample(time, table[:, columns.index("PPG_Wrist_IR")])
        red = resample(time, table[:, columns.index("PPG_Wrist_R")])
        if ir is None or red is None or min(len(ir), len(red)) < max(MIN_SECONDS * SAMPLE_RATE, WARMUP + WINDOW):
            skipped += 1
            continue
        count = min(len(ir), len(red))
        target = args.out / f"pulse_w{subject}_k{session}_01.csv"
        pending = target.with_suffix(".tmp")
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("state", "seq", "red", "ir"))
            writer.writerows(("wrist", i, max(0, int(round(red[i]))), max(0, int(round(ir[i])))) for i in range(count))
        pending.replace(target)
        written += 1
        seconds += count // SAMPLE_RATE
    print(f"저장 완료 {args.out}  손목 세션 {written}개 ({seconds / 3600:.1f}시간), 건너뜀 {skipped}개")


def main():
    parser = argparse.ArgumentParser(description="WF-PPG 손목 데이터 변환")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("convert")
    command.add_argument("--src", type=Path, default=DATA_DIR)
    command.add_argument("--out", type=Path, default=EXTERNAL_DIR)
    args = parser.parse_args()
    try:
        convert(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"오류  {error}\n")


if __name__ == "__main__":
    main()
