"""PhysioNet Pulse Transit Time PPG 데이터셋을 ppg_pulse.py 학습 형식으로 변환한다.

- WFDB 212 형식을 직접 해독하고 헤더 체크섬으로 검증한다(wfdb 패키지 불필요).
- 500 Hz 신호를 20샘플씩 평균해 25 Hz로 만든다. 우리 센서의 "100 SPS 4개 평균"과 같은 40 ms 평균 창이다.
- 가속도로 움직임을 구해 라벨을 붙인다. 애매한 구간은 시퀀스를 건너뛰어 학습에서 제외한다.
  sit  + 움직임 작음 → pulse
  walk/run + 움직임 큼 → motion (맥파 소실이 아닌 움직임. 오작동 STOP 검증용)

이 데이터셋에는 맥파 약화·소실·비접촉 라벨이 없다.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "external_data" / "physionet_ptt"
OUT_DIR = ROOT / "data_external"
TARGET_RATE = 25
SIGNAL_LINE = re.compile(
    r"(\S+)\s+(\d+)\s+([-\d.eE+]+)\(([-\d]+)\)/(\S+)\s+(\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(\d+)\s+(\S+)")


def read_header(path):
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    name, count, rate, length = lines[0].split()[:4]
    signals = {}
    for line in lines[1:1 + int(count)]:
        match = SIGNAL_LINE.match(line)
        if not match or match.group(2) != "212":
            raise ValueError(f"{path.name}: 지원하지 않는 신호 줄 {line!r}")
        gain, baseline = float(match.group(3)), int(match.group(4))
        signals[match.group(11)] = {
            "index": len(signals), "gain": gain, "baseline": baseline,
            "initial": int(match.group(8)), "checksum": int(match.group(9)),
        }
    comment = next((line for line in lines if line.startswith("#")), "")
    return {"name": name, "count": int(count), "rate": int(rate), "length": int(length),
            "signals": signals, "comment": comment}


def read_adc(path, header):
    """212 형식(3바이트에 12비트 2개)을 (샘플 수, 채널 수) 정수 배열로 푼다."""
    raw = np.fromfile(path, dtype=np.uint8).astype(np.int32)
    total = header["count"] * header["length"]
    pairs = raw[: len(raw) // 3 * 3].reshape(-1, 3)
    if len(pairs) * 2 < total:
        raise ValueError(f"{path.name}: 파일이 헤더보다 짧습니다.")
    first = pairs[:, 0] | ((pairs[:, 1] & 0x0F) << 8)
    second = pairs[:, 2] | ((pairs[:, 1] & 0xF0) << 4)
    samples = np.empty(len(pairs) * 2, dtype=np.int32)
    samples[0::2], samples[1::2] = first, second
    samples = np.where(samples > 2047, samples - 4096, samples)[:total]
    adc = samples.reshape(header["length"], header["count"])
    for name, signal in header["signals"].items():
        column = adc[:, signal["index"]]
        checksum = int(column.sum()) & 0xFFFF
        if column[0] != signal["initial"] or checksum != signal["checksum"] & 0xFFFF:
            raise ValueError(f"{path.name}: {name} 체크섬 불일치, 해독을 믿을 수 없습니다.")
    return adc


def physical(adc, signal):
    return (adc[:, signal["index"]] - signal["baseline"]) / signal["gain"]


def downsample(values, factor):
    usable = len(values) // factor * factor
    return values[:usable].reshape(-1, factor).mean(axis=1)


def seconds_of_motion(header, adc):
    """1초마다 가속도 3축의 표준편차 크기(g)."""
    per_second = header["rate"]
    axes = [physical(adc, header["signals"][axis]) for axis in ("a_x", "a_y", "a_z")]
    usable = len(axes[0]) // per_second * per_second
    blocks = np.stack([a[:usable].reshape(-1, per_second) for a in axes])
    return np.sqrt((blocks.std(axis=2) ** 2).sum(axis=0))


def dilate(flags, radius):
    out = flags.copy()
    for shift in range(1, radius + 1):
        out[shift:] |= flags[:-shift]
        out[:-shift] |= flags[shift:]
    return out


def stats(args):
    for activity in ("sit", "walk", "run"):
        values = []
        for header_path in sorted(args.src.glob(f"s*_{activity}.hea")):
            header = read_header(header_path)
            values.append(seconds_of_motion(header, read_adc(header_path.with_suffix(".dat"), header)))
        merged = np.concatenate(values)
        quantiles = np.percentile(merged, (5, 25, 50, 75, 95, 99))
        print(f"{activity:>4} 기록 {len(values)}개 / 초 {len(merged)}개  움직임(g) 분위 5·25·50·75·95·99: "
              + " ".join(f"{q:.4f}" for q in quantiles))


def convert(args):
    args.out.mkdir(parents=True, exist_ok=True)
    channel, red_channel = args.channel, args.red_channel
    written = {"pulse": 0, "motion": 0}
    for header_path in sorted(args.src.glob("s*_*.hea")):
        header = read_header(header_path)
        subject, activity = header["name"].split("_")
        if args.records and header["name"] not in args.records:
            continue
        adc = read_adc(header_path.with_suffix(".dat"), header)
        factor = header["rate"] // TARGET_RATE
        ir = downsample(physical(adc, header["signals"][channel]), factor)
        red = downsample(physical(adc, header["signals"][red_channel]), factor)
        motion = seconds_of_motion(header, adc)

        seconds = min(len(motion), len(ir) // TARGET_RATE)
        motion = motion[:seconds]
        calm = ~dilate(motion > args.calm, args.margin)
        shaking = motion > args.shaking
        state = np.full(seconds, "", dtype=object)
        if activity == "sit":
            state[calm] = "pulse"
        else:
            state[shaking] = "motion"

        rows = []
        for second in np.flatnonzero(state != ""):
            for k in range(TARGET_RATE):
                i = second * TARGET_RATE + k
                rows.append((state[second], i, max(0, int(round(red[i]))), max(0, int(round(ir[i])))))
        if not rows:
            continue
        path = args.out / f"pulse_{subject}_{activity}_01.csv"
        pending = path.with_suffix(".tmp")
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("state", "seq", "red", "ir"))
            writer.writerows(rows)
        pending.replace(path)
        for label in written:
            written[label] += sum(1 for row in rows if row[0] == label)
        print(f"{path.name}: {len(rows) // TARGET_RATE}초 ({len(rows)}샘플)")
    print(f"저장 완료 {args.out}  pulse {written['pulse'] // TARGET_RATE}초, "
          f"motion {written['motion'] // TARGET_RATE}초")


def main():
    parser = argparse.ArgumentParser(description="PTT PPG 데이터셋 변환")
    commands = parser.add_subparsers(dest="command", required=True)
    for handler in (stats, convert):
        command = commands.add_parser(handler.__name__)
        command.set_defaults(handler=handler)
        command.add_argument("--src", type=Path, default=SOURCE_DIR)
    convert_parser = commands.choices["convert"]
    convert_parser.add_argument("--out", type=Path, default=OUT_DIR)
    convert_parser.add_argument("--channel", default="pleth_2", help="IR로 사용할 채널(말단 마디)")
    convert_parser.add_argument("--red-channel", default="pleth_1")
    convert_parser.add_argument("--calm", type=float, required=True, help="이 값 이하의 초만 정지로 인정(g)")
    convert_parser.add_argument("--shaking", type=float, required=True, help="이 값을 넘는 초를 움직임으로 인정(g)")
    convert_parser.add_argument("--margin", type=int, default=2, help="움직임 전후로 제외할 초")
    convert_parser.add_argument("--records", nargs="*", help="예: s1_sit s2_walk (생략하면 전체)")

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"오류  {error}\n")


if __name__ == "__main__":
    main()
