"""PhysioNet BIDMC PPG and Respiration Dataset(ICU 환자 53명, 125 Hz)를 ppg_pulse.py 형식으로 변환한다.

- 125 Hz를 5샘플씩 평균해 25 Hz로 만든다. 우리 센서의 "100 SPS 4개 평균"과 같은 40 ms 평균 창이다.
- PLETH는 기록마다 0~1로 정규화돼 있어 절대 진폭을 알 수 없다. 우리 형식(정수 카운트)에 맞춰
  70000 + 1000 * PLETH 로 바꾼다. 이 값은 가정이며, 진폭과 무관한 특징(주기성·SNR)에는 영향이 없다.
- 라벨은 모두 icu다. ICU 환자이므로 맥박이 있다고 보지만 아티팩트 구간도 섞여 있을 수 있다.
  오작동 STOP 검증에서 "맥이 약한 실제 환자"의 참고 자료로만 쓴다.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "external_data" / "bidmc"
OUT_DIR = ROOT / "data_external"
TARGET_RATE = 25
BASE, SPAN = 70000, 1000


def convert(args):
    args.out.mkdir(parents=True, exist_ok=True)
    total = skipped = 0
    for path in sorted(args.src.glob("bidmc_*_Signals.csv")):
        number = int(path.name.split("_")[1])
        with path.open(encoding="utf-8") as stream:
            names = [name.strip() for name in next(stream).split(",")]
        data = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(0, names.index("PLETH")))
        rate = round(1 / float(np.median(np.diff(data[:, 0]))))
        if rate % TARGET_RATE:
            raise ValueError(f"{path.name}: {rate} Hz는 {TARGET_RATE} Hz로 나누어떨어지지 않습니다.")
        factor = rate // TARGET_RATE
        pleth = data[: len(data) // factor * factor, 1].reshape(-1, factor).mean(axis=1)

        rows = []
        for second in range(len(pleth) // TARGET_RATE):
            block = pleth[second * TARGET_RATE:(second + 1) * TARGET_RATE]
            if np.isnan(block).any():
                skipped += 1
                continue
            for k, value in enumerate(block):
                ir = int(round(BASE + SPAN * value))
                rows.append(("icu", second * TARGET_RATE + k, int(round(ir * 0.6)), ir))
        target = args.out / f"pulse_b{number:02}_icu_01.csv"
        pending = target.with_suffix(".tmp")
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("state", "seq", "red", "ir"))
            writer.writerows(rows)
        pending.replace(target)
        total += len(rows)
    print(f"저장 완료 {args.out}  icu {total // TARGET_RATE}초 (NaN 때문에 제외한 초 {skipped})")


def main():
    parser = argparse.ArgumentParser(description="BIDMC PPG 데이터셋 변환")
    parser.add_argument("--src", type=Path, default=SOURCE_DIR)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    try:
        convert(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"오류  {error}\n")


if __name__ == "__main__":
    main()
