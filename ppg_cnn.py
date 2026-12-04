"""웨이블릿 스칼로그램 + 합성곱 인코더-디코더(오토인코더)로 맥박다움을 재는 비지도 모델. PyTorch 필요.

정상 맥파만으로 학습한다. 복원 오차가 크면 맥박다운 구조가 없는 것으로 본다. 오차의 절대 크기는 사람마다
다르므로, 착용 직후 정상 구간(20초)의 오차 중앙값을 개인 기준으로 삼아 "기준의 몇 배"가 임계 배수를
넘는 창이 연속으로 N번 나오면 맥파 소실(STOP)로 판정한다. 소실 라벨이 필요 없다.

입력: 5초 창을 0.5–4 Hz로 거른 뒤 창 안에서 표준편차 1로 정규화(진폭 제거) -> Morlet 웨이블릿 스칼로그램(24 x 120).

명령
  train         한 설정으로 사람 단위 교차검증 + 전체 학습 + 모델 저장
  sweep         설정(잠재 차원·폭·epoch·학습률·시드)을 시간 예산 안에서 돌며 results/cnn/sweep_w*.csv에 기록
  sweep-report  sweep 결과 요약(설정 순위와 축별 평균)
"""
import argparse
import csv
import itertools
import random
import sys
import time
import traceback
import zlib
from collections import namedtuple
from pathlib import Path

import numpy as np
import torch
from scipy.signal import fftconvolve, sosfilt
from sklearn.metrics import roc_auc_score
from torch import nn

import check_wf_ppg
import ppg_pulse as pulse
from ppg_pulse import SAMPLE_RATE, SOS, STRIDE, WARMUP, WINDOW, count_stops, load_runs, weaken

ROOT = Path(__file__).resolve().parent
EXTERNAL_DIR = ROOT / "data_external"
RESULTS_DIR = ROOT / "results" / "cnn"
MODEL_PATH = ROOT / "cnn_model.pt"

W0 = 6.0
CWT_FREQS = np.geomspace(0.5, 4.0, 24)
IMAGE_SHAPE = (24, 120)
LATENT = 16
WIDTH = 8
SIM_SCALES = (0.5, 0.25, 0.125, 0.0)
BASELINE_SECONDS = 20  # 착용 직후 정상 구간으로 보는 길이
DEVICE = torch.device("cpu")  # use_device()로 바꾼다
STOP_SWEEP = (3, 5, 8, 12)  # sweep에서 오작동 STOP을 세는 연속 창 수

Config = namedtuple("Config", "latent width epochs lr seed")
GRID = {"latent": (4, 8, 16, 32), "width": (4, 8, 16), "epochs": (20, 40, 80, 160),
        "lr": (1e-3, 3e-4), "seed": (0, 1, 2)}
RANK_METRIC = "sim_0.25_auroc"  # 설정 순위 기준. 움직임·ICU는 순위에 쓰지 않는다(독립 확인용으로 남김).


# ---------------------------------------------------------------- 웨이블릿

def _morlet_kernels():
    kernels = []
    for freq in CWT_FREQS:
        scale = W0 * SAMPLE_RATE / (2 * np.pi * freq)  # 샘플 단위
        t = np.arange(-int(4 * scale), int(4 * scale) + 1)
        kernels.append(np.exp(1j * W0 * t / scale) * np.exp(-0.5 * (t / scale) ** 2) / np.sqrt(scale))
    return kernels


KERNELS = _morlet_kernels()


def scalogram(raw):
    """raw: IR 원시값 WARMUP + WINDOW개 -> (24, 120) float32. 맥박 성분이 전혀 없는 평탄한 창이면 None."""
    filtered = sosfilt(SOS, np.asarray(raw, dtype=float) - raw[0])[WARMUP:]
    spread = filtered.std()
    if spread < 1e-9:
        return None
    filtered = filtered / spread
    rows = [np.abs(fftconvolve(filtered, kernel, mode="same")) for kernel in KERNELS]
    return np.log1p(np.stack(rows))[:, 2:2 + IMAGE_SHAPE[1]].astype(np.float32)


def run_scalograms(raw, stride):
    """한 구간의 모든 창 -> (끝 시각(초), 이미지 배열, 평탄 여부 배열)."""
    ends, images, flat = [], [], []
    for end in range(WARMUP + WINDOW, len(raw) + 1, stride):
        image = scalogram(raw[end - WARMUP - WINDOW:end])
        ends.append(end / SAMPLE_RATE)
        flat.append(image is None)
        images.append(np.zeros(IMAGE_SHAPE, np.float32) if image is None else image)
    if not images:
        return np.array([]), np.zeros((0, *IMAGE_SHAPE), np.float32), np.array([], bool)
    return np.array(ends), np.stack(images), np.array(flat)


# ---------------------------------------------------------------- 모델

class ConvAE(nn.Module):
    def __init__(self, latent=LATENT, width=WIDTH):
        super().__init__()
        a, b, c = width, 2 * width, 4 * width
        self.channels = c
        self.encoder = nn.Sequential(
            nn.Conv2d(1, a, 3, 2, 1), nn.ReLU(),     # a x 12 x 60
            nn.Conv2d(a, b, 3, 2, 1), nn.ReLU(),     # b x 6 x 30
            nn.Conv2d(b, c, 3, 2, 1), nn.ReLU(),     # c x 3 x 15
            nn.Flatten(), nn.Linear(c * 3 * 15, latent))
        self.expand = nn.Sequential(nn.Linear(latent, c * 3 * 15), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c, b, 3, 2, 1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(b, a, 3, 2, 1, output_padding=1), nn.ReLU(),
            nn.ConvTranspose2d(a, 1, 3, 2, 1, output_padding=1))

    def forward(self, x):
        return self.decoder(self.expand(self.encoder(x)).view(-1, self.channels, 3, 15))


def use_device(name):
    """'cpu', 'cuda', 'auto'(CUDA가 되면 cuda). 학습·평가 텐서를 이 장치로 보낸다."""
    global DEVICE
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA를 쓸 수 없습니다. CUDA용 torch(README의 GPU 설치)와 NVIDIA 드라이버가 필요합니다.")
    DEVICE = torch.device(name)


def fit(images, cfg):
    torch.manual_seed(cfg.seed)
    model = ConvAE(cfg.latent, cfg.width).to(DEVICE)  # 초기 가중치는 CPU에서 만든 뒤 옮겨 장치와 무관하게 같다
    data = torch.from_numpy(images)[:, None].to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    generator = torch.Generator().manual_seed(cfg.seed)
    model.train()
    for _ in range(cfg.epochs):
        order = torch.randperm(len(data), generator=generator).to(DEVICE)
        for start in range(0, len(data), 128):
            batch = data[order[start:start + 128]]
            loss = nn.functional.mse_loss(model(batch), batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def errors_of(model, images, flat):
    """창마다 복원 오차. 평탄한 창은 맥박이 없다는 뜻이므로 무한대."""
    if not len(images):
        return np.array([])
    out = []
    with torch.no_grad():
        for start in range(0, len(images), 512):
            batch = torch.from_numpy(images[start:start + 512])[:, None].to(DEVICE)
            out.append(((model(batch) - batch) ** 2).mean(dim=(1, 2, 3)).cpu().numpy())
    errors = np.concatenate(out)
    errors[flat] = np.inf
    return errors


# ---------------------------------------------------------------- 데이터

def load_people(directory):
    people = {}
    for path in sorted(directory.glob("pulse_*_01.csv")):
        _, person, _, _ = path.stem.split("_")
        for labels, raw in load_runs(path):
            if len(raw) >= WARMUP + WINDOW:
                people.setdefault(person, {}).setdefault(labels[0], []).append(raw)
    return people


def prepare(directory):
    """(사람별 구간, PTT 사람 목록, ICU 사람 목록, PTT 사람별 학습 이미지)."""
    people = load_people(directory)
    ptt = sorted(p for p, d in people.items() if "pulse" in d and "motion" in d)
    icu = sorted(p for p, d in people.items() if "icu" in d)
    if len(ptt) < 5:
        raise ValueError(f"{directory}에 PTT 데이터(pulse·motion)가 5명 이상 있어야 합니다. prepare_ptt.py convert를 먼저 실행하세요.")
    train_images = {p: np.concatenate([run_scalograms(r, 2 * STRIDE)[1] for r in people[p]["pulse"]]) for p in ptt}
    return people, ptt, icu, train_images


CACHE = None  # sweep에서 {}로 켠다. 평가용 스칼로그램은 설정과 무관하므로 워커마다 한 번만 계산한다.


def eval_scalograms(key, make_raw, stride=STRIDE):
    """평가 구간의 (끝 시각, 이미지, 평탄 여부). key가 같으면 CACHE에서 재사용한다."""
    if CACHE is None:
        return run_scalograms(make_raw(), stride)
    if (key, stride) not in CACHE:
        CACHE[(key, stride)] = run_scalograms(make_raw(), stride)
    return CACHE[(key, stride)]


def window_errors(model, key, make_raw, stride=STRIDE):
    """한 구간의 창별 복원 오차."""
    return errors_of(model, *eval_scalograms(key, make_raw, stride)[1:])


def baseline_error(errors, stride_seconds=1):
    """착용 직후 정상 구간의 복원 오차 중앙값. 개인 기준으로 쓴다."""
    return max(float(np.median(errors[:max(3, BASELINE_SECONDS // stride_seconds)])), 1e-6)


def flag_stats(flags_by_run, stop_windows):
    flags = np.concatenate(flags_by_run) if flags_by_run else np.array([], bool)
    run_ids = np.concatenate([np.full(len(f), i) for i, f in enumerate(flags_by_run)]) if flags_by_run else flags
    return flags.mean() if len(flags) else float("nan"), count_stops(flags, run_ids, stop_windows), len(flags) / 3600


# ---------------------------------------------------------------- 학습·평가

def ramp_signal(raw, person):
    """맥박 대역이 25~35초에 1에서 0으로 줄어드는 70초 신호(소실 지연 시뮬레이션)."""
    envelope = np.ones(pulse.RAMP_SECONDS * SAMPLE_RATE)
    start, end = (s * SAMPLE_RATE for s in pulse.RAMP_FADE)
    envelope[start:end] = np.linspace(1, 0, end - start)
    envelope[end:] = 0.0
    return weaken(raw[:len(envelope)], envelope, zlib.crc32(person.encode()))


def ramp_delay(model, ratio, raw, person, stop_windows):
    times, images, flat = eval_scalograms((person, "ramp"), lambda: ramp_signal(raw, person))
    errors = errors_of(model, images, flat)
    baseline = baseline_error(errors[times <= pulse.RAMP_FADE[0]])  # 감소가 시작되기 전 정상 구간
    streak = 0
    for time_, flagged in zip(times, errors / baseline > ratio):
        streak = streak + 1 if flagged else 0
        if streak == stop_windows:
            return time_ - pulse.RAMP_FADE[1]
    return None


def cross_validate(people, ptt, train_images, cfg, folds, percentile, stop_windows, log=None):
    """사람 단위 교차검증. 학습에 쓰지 않은 사람의 정상·움직임·모의 소실 구간을 평가한다."""
    fold_sets = [[p for i, p in enumerate(ptt) if i % folds == k] for k in range(folds)]
    ratios, stats = [], {"pulse": [], "motion": []}
    sim_flags = {scale: [] for scale in SIM_SCALES}
    auroc = {name: [] for name in [f"소실모의 {s}" for s in SIM_SCALES] + ["움직임"]}
    delays, missed = [], 0

    for k, held in enumerate(fold_sets):
        rest = [p for p in ptt if p not in held]
        validation = rest[::5] or rest[:1]
        fit_people = [p for p in rest if p not in validation]
        model = fit(np.concatenate([train_images[p] for p in fit_people]), cfg._replace(seed=cfg.seed + k))

        def relative(person_list):
            """사람마다 (정상 구간별 오차 배열 목록, 개인 기준)."""
            out = {}
            for p in person_list:
                errors = [window_errors(model, (p, "pulse", i), lambda raw=raw: raw)
                          for i, raw in enumerate(people[p]["pulse"])]
                out[p] = (errors, baseline_error(errors[0]))
            return out

        val = relative(validation)
        ratio = float(np.percentile(np.concatenate([e / b for errs, b in val.values() for e in errs]), percentile))
        ratios.append(ratio)

        held_normal = relative(held)
        normal_flat = np.concatenate([e / b for errs, b in held_normal.values() for e in errs])
        motion_flat = []
        for p in held:
            errs, base = held_normal[p]
            stats["pulse"] += [e / base > ratio for e in errs]
            motion = [window_errors(model, (p, "motion", i), lambda raw=raw: raw)
                      for i, raw in enumerate(people[p]["motion"])]
            stats["motion"] += [e / base > ratio for e in motion]
            motion_flat += [e / base for e in motion]
        motion_flat = np.concatenate(motion_flat)
        for scale in SIM_SCALES:
            simulated = [window_errors(model, (p, "sim", scale, i),
                                       lambda raw=raw, p=p, i=i, scale=scale: weaken(raw, scale, zlib.crc32(f"{p}{i}".encode())))
                         / held_normal[p][1] for p in held for i, raw in enumerate(people[p]["pulse"])]
            sim_flags[scale] += [e > ratio for e in simulated]
            sim_flat = np.concatenate(simulated)
            auroc[f"소실모의 {scale}"].append(roc_auc_score(np.r_[np.zeros(len(normal_flat)), np.ones(len(sim_flat))],
                                                          np.clip(np.r_[normal_flat, sim_flat], 0, 1e6)))
        auroc["움직임"].append(roc_auc_score(np.r_[np.zeros(len(normal_flat)), np.ones(len(motion_flat))],
                                           np.clip(np.r_[normal_flat, motion_flat], 0, 1e6)))
        for p in held:
            raw = next((r for r in people[p]["pulse"] if len(r) >= pulse.RAMP_SECONDS * SAMPLE_RATE), None)
            if raw is not None:
                delay = ramp_delay(model, ratio, raw, p, stop_windows)
                if delay is None:
                    missed += 1
                else:
                    delays.append(delay)
        if log:
            log(k, len(fit_people), ratio, len(validation))
    return {"ratios": ratios, "stats": stats, "sim_flags": sim_flags, "auroc": auroc, "delays": delays, "missed": missed}


def icu_flags(model, ratio, people, icu):
    """ICU 환자마다 첫 구간의 소실 판정 배열(기록 처음 20초가 개인 기준)."""
    flags = []
    for p in icu:
        for raw in people[p]["icu"][:1]:
            errors = window_errors(model, (p, "icu", 0), lambda raw=raw: raw)
            flags.append(errors / baseline_error(errors) > ratio)
    return flags


def train(args):
    use_device(args.device)
    people, ptt, icu, train_images = prepare(args.external)
    print(f"정상 맥파 {len(ptt)}명 학습·검증, ICU {len(icu)}명 추가 검증, 5초 창 스칼로그램 {IMAGE_SHAPE}")
    cfg = Config(args.latent, args.width, args.epochs, args.lr, args.seed)
    n = args.stop_seconds

    def log(k, fit_count, ratio, validation_count):
        print(f"  폴드 {k + 1}/{args.folds}: 학습 {fit_count}명, 임계 배수 {ratio:.2f}배 (검증 {validation_count}명의 {args.percentile}분위)", flush=True)

    cv = cross_validate(people, ptt, train_images, cfg, args.folds, args.percentile, n, log)
    stats, sim_flags, auroc, delays, missed = cv["stats"], cv["sim_flags"], cv["auroc"], cv["delays"], cv["missed"]

    print(f"\n사람 단위 교차검증 (소실 판정 = 복원 오차가 개인 기준의 임계 배수 초과, {n}창 연속이면 STOP)")
    print("구간                소실 판정 창   오작동 STOP  (분량)")
    for key, name in (("pulse", "정상 맥파(앉음)"), ("motion", "움직임(걷기·달리기)")):
        rate, stops, hours = flag_stats(stats[key], n)
        print(f"{name:<16} {rate:>10.2%}   {stops:>8}회  ({hours:.1f}시간)")
    print("\n모의 약화·소실을 소실로 판정한 비율 (학습에 쓰지 않은 사람의 정상 맥파에서 만든 시뮬레이션)")
    for scale in SIM_SCALES:
        rate = flag_stats(sim_flags[scale], n)[0]
        print(f"  맥박 대역 {scale:>5.1%}배: {rate:.1%}   AUROC {np.mean(auroc[f'소실모의 {scale}']):.3f}")
    print(f"정상 맥파 대 움직임 AUROC {np.mean(auroc['움직임']):.3f}")
    if delays:
        print(f"\nSTOP 지연(맥박이 완전히 사라진 뒤): 중앙값 {np.median(delays):.1f}초, "
              f"10~90% {np.percentile(delays, 10):.1f}~{np.percentile(delays, 90):.1f}초, "
              f"STOP 안 난 사람 {missed}명 / {len(delays) + missed}명")

    ratio = float(np.median(cv["ratios"]))
    model = fit(np.concatenate([train_images[p] for p in ptt]), cfg)
    print(f"\n최종 모델: {len(ptt)}명 전체로 학습, 임계 배수 {ratio:.2f}배(폴드 중앙값)")
    if icu:
        rate, stops, hours = flag_stats(icu_flags(model, ratio, people, icu), n)
        print(f"ICU 환자(BIDMC) {len(icu)}명(기록 처음 20초를 개인 기준으로): 소실 판정 창 {rate:.2%}, 오작동 STOP {stops}회 ({hours:.1f}시간)")
    wrist_finger(model, ratio, args.wf, n)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "latent": cfg.latent, "width": cfg.width, "ratio": ratio,
                "baseline_seconds": BASELINE_SECONDS, "stop_windows": n, "image_shape": IMAGE_SHAPE}, args.model)
    print(f"모델 저장 완료 {args.model}")
    args.results.mkdir(parents=True, exist_ok=True)
    with (args.results / "cnn_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("metric", "value"))
        writer.writerow(("ratio", ratio))
        for scale in SIM_SCALES:
            writer.writerow((f"sim_{scale}_flag_rate", flag_stats(sim_flags[scale], n)[0]))
            writer.writerow((f"sim_{scale}_auroc", float(np.mean(auroc[f"소실모의 {scale}"]))))
        writer.writerow(("motion_auroc", float(np.mean(auroc["움직임"]))))
        writer.writerow(("normal_false_stops", flag_stats(stats["pulse"], n)[1]))
        writer.writerow(("motion_false_stops", flag_stats(stats["motion"], n)[1]))
        writer.writerow(("median_stop_delay_s", float(np.median(delays)) if delays else ""))


def wrist_finger(model, ratio, directory, stop_windows):
    """WF-PPG 손목·손가락 채널에서 맥박이 있는데 소실로 판정하는 비율(부위가 달라질 때의 한계 확인)."""
    files = sorted(directory.glob("*/*_preprocessed_*.csv"))
    if not files:
        print(f"WF-PPG 데이터가 없어 손목·손가락 비교를 건너뜁니다({directory}).")
        return
    flagged = {name: [] for name in check_wf_ppg.CHANNELS}
    for path in files[::2]:  # 시간 절약을 위해 세션을 하나 걸러 사용
        with path.open(encoding="utf-8") as stream:
            columns = next(stream).strip().split(",")
        table = np.genfromtxt(path, delimiter=",", skip_header=1)
        for name, column in check_wf_ppg.CHANNELS.items():
            x = check_wf_ppg.resample(table[:, columns.index("Time")], table[:, columns.index(column)])
            if x is not None and len(x) >= WARMUP + WINDOW:
                errors = errors_of(model, *run_scalograms(x, 2 * STRIDE)[1:])
                flagged[name].append(errors / baseline_error(errors, 2) > ratio)
    print("WF-PPG (같은 세션의 두 채널, 모두 맥박이 있는 건강한 사람):")
    for name, flags in flagged.items():
        print(f"  {name:>12}: 소실로 판정 {np.concatenate(flags).mean():.1%} (창 {sum(len(f) for f in flags)}개)")


# ---------------------------------------------------------------- 설정 탐색

def sweep_fields():
    fields = list(Config._fields) + ["ratio"]
    for name in ("normal", "motion", "icu"):
        fields += [f"{name}_flag_rate"] + [f"{name}_stops_n{n}" for n in STOP_SWEEP]
    for scale in SIM_SCALES:
        fields += [f"sim_{scale}_flag_rate", f"sim_{scale}_auroc"]
    return fields + ["motion_auroc", "delay_median_s", "delay_p90_s", "missed", "seconds"]


def sweep_configs(quick):
    if quick:  # 같은 설정을 두 번: 두 번째는 평가 캐시를 쓰므로 결과가 첫 번째와 같아야 한다
        return [Config(8, 4, 2, 1e-3, 0)] * 2
    configs = [Config(*values) for values in itertools.product(*GRID.values())]
    random.Random(2026).shuffle(configs)  # 모든 워커가 같은 순서를 쓰고, 워커마다 i::n 번째를 맡는다
    return configs


def run_config(cfg, data, args):
    people, ptt, icu, train_images = data
    start = time.time()
    cv = cross_validate(people, ptt, train_images, cfg, args.folds, args.percentile, args.stop_seconds)
    ratio = float(np.median(cv["ratios"]))
    model = fit(np.concatenate([train_images[p] for p in ptt]), cfg)
    icu_runs = icu_flags(model, ratio, people, icu)
    row = dict(cfg._asdict())
    row["ratio"] = ratio
    for name, runs in (("normal", cv["stats"]["pulse"]), ("motion", cv["stats"]["motion"]), ("icu", icu_runs)):
        row[f"{name}_flag_rate"] = flag_stats(runs, 5)[0] if runs else ""
        for n in STOP_SWEEP:
            row[f"{name}_stops_n{n}"] = flag_stats(runs, n)[1] if runs else ""
    for scale in SIM_SCALES:
        row[f"sim_{scale}_flag_rate"] = flag_stats(cv["sim_flags"][scale], 5)[0]
        row[f"sim_{scale}_auroc"] = float(np.mean(cv["auroc"][f"소실모의 {scale}"]))
    row["motion_auroc"] = float(np.mean(cv["auroc"]["움직임"]))
    delays = cv["delays"]
    row["delay_median_s"] = float(np.median(delays)) if delays else ""
    row["delay_p90_s"] = float(np.percentile(delays, 90)) if delays else ""
    row["missed"] = cv["missed"]
    row["seconds"] = round(time.time() - start, 1)
    return row


def keep_awake():
    """이 프로세스가 도는 동안 Windows가 절전으로 들어가지 않게 한다(프로세스가 끝나면 해제)."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def sweep(args):
    global CACHE
    CACHE = {}
    use_device(args.device)
    torch.set_num_threads(args.threads)
    keep_awake()
    data = prepare(args.external)
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / f"sweep_w{args.worker}.csv"
    done, rate = set(), 0.0  # rate: 지금까지 가장 느렸던 (초 / (epoch x 폭))
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                done.add(Config(int(row["latent"]), int(row["width"]), int(row["epochs"]), float(row["lr"]), int(row["seed"])))
                rate = max(rate, float(row["seconds"]) / (int(row["epochs"]) * int(row["width"])))
    mine = sweep_configs(args.quick)[args.worker::args.workers]
    deadline = time.time() + args.hours * 3600
    fields = sweep_fields()
    print(f"워커 {args.worker}/{args.workers}: 설정 {len(mine)}개 중 {len(done)}개 완료, 예산 {args.hours}시간, 스레드 {args.threads}", flush=True)
    failures = finished = 0
    for cfg in mine:
        if cfg in done:
            continue
        estimate = 1.3 * rate * cfg.epochs * cfg.width
        if time.time() + estimate > deadline:
            continue  # 남은 시간에 못 끝낼 설정은 건너뛴다(더 짧은 설정이 뒤에 있으면 그것을 돈다)
        try:
            row = run_config(cfg, data, args)
        except Exception:  # 무인 장시간 실행이므로 한 설정이 실패해도 기록하고 계속한다
            failures += 1
            with (args.results / f"sweep_errors_w{args.worker}.log").open("a", encoding="utf-8") as stream:
                stream.write(f"{cfg}\n{traceback.format_exc()}\n")
            print(f"  실패 {cfg} (연속 {failures}회)", flush=True)
            if failures >= 5:
                raise
            continue
        failures = 0
        finished += 1
        rate = max(rate, row["seconds"] / (cfg.epochs * cfg.width))
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        print(f"  {cfg} {row['seconds']:.0f}초  {RANK_METRIC} {row[RANK_METRIC]:.3f}  남은 {max(0, deadline - time.time()) / 3600:.2f}시간", flush=True)
    print(f"워커 {args.worker} 종료: 이번에 {finished}개 완료", flush=True)


def sweep_report(args):
    rows = []
    for path in sorted(args.results.glob("sweep_w*.csv")):
        with path.open(encoding="utf-8") as stream:
            rows += list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"{args.results}에 sweep_w*.csv가 없습니다. sweep을 먼저 실행하세요.")

    def number(row, key):
        return float(row[key]) if row[key] != "" else float("nan")

    def mean(rows_, key):
        return float(np.nanmean([number(r, key) for r in rows_]))

    print(f"완료한 학습 {len(rows)}회, 소요 {sum(number(r, 'seconds') for r in rows) / 3600:.1f}시간(워커 합계)")
    groups = {}
    for r in rows:
        groups.setdefault((r["latent"], r["width"], r["epochs"], r["lr"]), []).append(r)
    ranked = sorted(groups.items(), key=lambda item: -mean(item[1], RANK_METRIC))
    print(f"\n설정 순위 ({RANK_METRIC} 평균 기준, 시드 평균. 움직임·ICU 열은 순위에 쓰지 않은 참고값)")
    print("잠재  폭  epoch   lr     시드  AUROC(±)   정상STOP  움직임STOP  ICU STOP  지연(초)  AUROC움직임")
    for (latent, width, epochs, lr), group in ranked[:args.top]:
        spread = float(np.std([number(r, RANK_METRIC) for r in group])) if len(group) > 1 else float("nan")
        print(f"{latent:>4} {width:>3} {epochs:>6}  {float(lr):<6g} {len(group):>3}  "
              f"{mean(group, RANK_METRIC):.3f}±{spread:.3f}  {mean(group, 'normal_stops_n5'):>7.1f}  "
              f"{mean(group, 'motion_stops_n5'):>9.1f}  {mean(group, 'icu_stops_n5'):>8.1f}  "
              f"{mean(group, 'delay_median_s'):>7.1f}  {mean(group, 'motion_auroc'):.3f}")
    repeated = [np.std([number(r, RANK_METRIC) for r in group]) for group in groups.values() if len(group) > 1]
    if repeated:
        print(f"\n같은 설정·다른 시드의 {RANK_METRIC} 표준편차 평균 {np.mean(repeated):.3f} (설정 {len(repeated)}개). "
              "이보다 작은 차이는 시드 잡음일 수 있습니다.")
    print("\n축별 평균 (다른 축은 섞인 상태. 탐색이 무작위 부분집합이라 완전히 균형 잡히지는 않음)")
    for axis in ("epochs", "latent", "width", "lr"):
        print(f"  {axis}")
        for value in sorted({r[axis] for r in rows}, key=float):
            part = [r for r in rows if r[axis] == value]
            print(f"    {float(value):>8g}: 학습 {len(part):>3}회  {RANK_METRIC} {mean(part, RANK_METRIC):.3f}  "
                  f"움직임AUROC {mean(part, 'motion_auroc'):.3f}  정상STOP {mean(part, 'normal_stops_n5'):.1f}  "
                  f"움직임STOP {mean(part, 'motion_stops_n5'):.1f}  평균 {mean(part, 'seconds'):.0f}초")


def main():
    parser = argparse.ArgumentParser(description="웨이블릿 + 합성곱 오토인코더 맥박다움 모델")
    commands = parser.add_subparsers(dest="command", required=True)

    def common(command):
        command.add_argument("--external", type=Path, default=EXTERNAL_DIR)
        command.add_argument("--results", type=Path, default=RESULTS_DIR)
        command.add_argument("--folds", type=int, default=5)
        command.add_argument("--percentile", type=float, default=99.5, help="검증 정상 창의 (오차/개인 기준) 이 분위수를 임계 배수로")
        command.add_argument("--stop-seconds", type=int, default=5, help="소실이 몇 창 연속이면 STOP할지")
        command.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu", help="학습·평가 장치(웨이블릿 변환은 항상 CPU)")

    command = commands.add_parser("train", help="한 설정으로 학습·평가·저장")
    command.set_defaults(handler=train)
    common(command)
    command.add_argument("--wf", type=Path, default=check_wf_ppg.DATA_DIR)
    command.add_argument("--model", type=Path, default=MODEL_PATH)
    command.add_argument("--latent", type=int, default=LATENT)
    command.add_argument("--width", type=int, default=WIDTH, help="첫 합성곱의 채널 수(이후 2배, 4배)")
    command.add_argument("--epochs", type=int, default=40)
    command.add_argument("--lr", type=float, default=1e-3)
    command.add_argument("--seed", type=int, default=0)

    command = commands.add_parser("sweep", help="시간 예산 안에서 설정을 돌며 결과를 CSV에 기록")
    command.set_defaults(handler=sweep)
    common(command)
    command.add_argument("--hours", type=float, default=10.0, help="새 설정을 시작할 수 있는 시간 예산")
    command.add_argument("--worker", type=int, default=0)
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--threads", type=int, default=4, help="워커당 torch 스레드 수")
    command.add_argument("--quick", action="store_true", help="2 epoch짜리 설정 하나만 돌려 동작을 확인")

    command = commands.add_parser("sweep-report", help="sweep 결과 요약")
    command.set_defaults(handler=sweep_report)
    command.add_argument("--results", type=Path, default=RESULTS_DIR)
    command.add_argument("--top", type=int, default=10)

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"오류  {error}\n")


if __name__ == "__main__":
    main()
