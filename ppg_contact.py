import argparse
import csv
from pathlib import Path
from statistics import median, quantiles
from time import monotonic
from uuid import uuid4

import joblib
from serial import Serial, SerialException
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "contact_model.joblib"
SAMPLE_RATE = 25
WINDOW_SAMPLES = 2 * SAMPLE_RATE
ADC_MAX = (1 << 18) - 1
LABELS = ("open", "contact")
CSV_FIELDS = ("label", "seq", "red", "ir")


def read_sample(port, deadline):
    while monotonic() < deadline:
        line = port.readline().strip()
        if line.startswith(b"ERR,"):
            raise ValueError(f"펌웨어 오류 {line.decode('ascii', errors='replace')}")
        fields = line.split(b",")
        if len(fields) != 4 or fields[0] != b"PPG":
            continue
        try:
            sequence, red, ir = map(int, fields[1:])
        except ValueError:
            continue
        if 0 <= sequence < 2**32 and 0 <= red <= ADC_MAX and 0 <= ir <= ADC_MAX:
            return sequence, red, ir
    raise TimeoutError("PPG 원시값을 받지 못했습니다. COM 포트와 스트리밍 펌웨어를 확인하세요.")


def read_contiguous(port, count):
    deadline = monotonic() + max(5, 2 * count / SAMPLE_RATE + 2)
    samples = []
    while len(samples) < count:
        sample = read_sample(port, deadline)
        if samples and sample[0] != (samples[-1][0] + 1) % 2**32:
            samples.clear()
        samples.append(sample)
    return samples


def summarize(samples):
    _, red, ir = zip(*samples)
    red_quantiles = quantiles(red, n=10)
    ir_quantiles = quantiles(ir, n=10)
    return (median(red), median(ir), red_quantiles[8] - red_quantiles[0],
            ir_quantiles[8] - ir_quantiles[0])


def probe(args):
    with Serial(args.port, 115200, timeout=0.2) as port:
        started = monotonic()
        samples = read_contiguous(port, WINDOW_SAMPLES)
    _, red, ir = zip(*samples)
    print(f"{len(samples)} 연속 샘플 / {monotonic() - started:.2f}초")
    print(f"RED {min(red)}–{max(red)}   IR {min(ir)}–{max(ir)}")


def collect(args):
    prompts = {"open": "센서에서 손가락을 떼고", "contact": "센서 창에 검지를 가볍게 올리고"}
    args.data.mkdir(parents=True, exist_ok=True)
    session_id = uuid4().hex[:12]
    with Serial(args.port, 115200, timeout=0.2) as port:
        read_sample(port, monotonic() + 5)
        for trial in range(args.pairs):
            recordings = {}
            order = LABELS if trial % 2 == 0 else tuple(reversed(LABELS))
            for label in order:
                input(f"[{trial + 1}/{args.pairs}] {prompts[label]} Enter를 누르세요. ")
                port.reset_input_buffer()
                print("4초간 지금 상태를 유지하세요.", flush=True)
                read_contiguous(port, SAMPLE_RATE // 2)
                recordings[label] = read_contiguous(port, 2 * WINDOW_SAMPLES)

            path = args.data / f"capture_{session_id}_{trial + 1:02}.csv"
            pending = path.with_suffix(".tmp")
            with pending.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(CSV_FIELDS)
                for label, samples in recordings.items():
                    writer.writerows((label, *sample) for sample in samples)
            pending.replace(path)
            print(f"저장 완료 {path.name}")


def read_training_data(data_dir):
    features, labels, groups = [], [], []
    for path in sorted(data_dir.glob("capture_*.csv")):
        samples_by_label = {label: [] for label in LABELS}
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                samples = samples_by_label[row["label"]]
                sample = tuple(int(row[field]) for field in CSV_FIELDS[1:])
                if samples and sample[0] != (samples[-1][0] + 1) % 2**32:
                    raise ValueError(f"{path.name}의 {row['label']} 구간에 샘플 누락이 있습니다.")
                samples.append(sample)
        for label, samples in samples_by_label.items():
            if len(samples) < WINDOW_SAMPLES:
                raise ValueError(f"{path.name}의 {label} 데이터가 2초보다 짧습니다.")
            for start in range(0, len(samples) - WINDOW_SAMPLES + 1, WINDOW_SAMPLES):
                features.append(summarize(samples[start:start + WINDOW_SAMPLES]))
                labels.append(label)
                groups.append(path.stem)
    return features, labels, groups


def train(args):
    features, labels, groups = read_training_data(args.data)
    trial_count = len(set(groups))
    if trial_count < 3:
        raise ValueError("접촉과 비접촉을 함께 기록한 수집 구간이 3쌍 이상 필요합니다.")

    model = make_pipeline(StandardScaler(), LogisticRegression())
    folds = GroupKFold(n_splits=min(trial_count, 4))
    predicted = cross_val_predict(model, features, labels, groups=groups, cv=folds)
    print(f"구간 {trial_count}쌍 / 2초 창 {len(labels)}개")
    print(f"구간 단위 교차검증 균형 정확도 {balanced_accuracy_score(labels, predicted):.1%}")
    print(classification_report(labels, predicted, labels=LABELS, zero_division=0))

    model.fit(features, labels)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model)
    print(f"모델 저장 완료 {args.model}")


def live(args):
    model = joblib.load(args.model)
    contact_index = list(model.classes_).index("contact")
    with Serial(args.port, 115200, timeout=0.2) as port:
        windows = 0
        while args.windows is None or windows < args.windows:
            samples = read_contiguous(port, WINDOW_SAMPLES)
            features = summarize(samples)
            score = model.predict_proba([features])[0][contact_index]
            label = "접촉" if score >= 0.5 else "비접촉"
            print(f"{label}  접촉 점수 {score:.1%}  RED {features[0]:.0f}  IR {features[1]:.0f}", flush=True)
            windows += 1


def main():
    parser = argparse.ArgumentParser(description="MAX30102 접촉 판별 모델")
    commands = parser.add_subparsers(dest="command", required=True)
    for handler in (probe, collect, train, live):
        command = commands.add_parser(handler.__name__)
        command.set_defaults(handler=handler)
        if handler in (probe, collect, live):
            command.add_argument("--port", default="COM16")
        if handler in (collect, train):
            command.add_argument("--data", type=Path, default=DATA_DIR)
        if handler in (train, live):
            command.add_argument("--model", type=Path, default=MODEL_PATH)
        if handler is collect:
            command.add_argument("--pairs", type=int, default=4, choices=range(1, 13), metavar="1-12")
        if handler is live:
            command.add_argument("--windows", type=int, help="생략하면 Ctrl+C까지 계속 판별")

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, SerialException, ValueError, KeyError, EOFError) as error:
        parser.exit(1, f"오류  {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\n중지했습니다. 이미 저장된 수집 구간은 사용할 수 있습니다.\n")


if __name__ == "__main__":
    main()
