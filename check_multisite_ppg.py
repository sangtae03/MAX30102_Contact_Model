"""실제 일상·야외 측정(여러 부위)에서 모델이 소실로 오판하는 정도를 센다.

정상 맥파만 있는 데이터라 STOP이 나오면 모두 오작동이다. 학습에 쓰지 않은 부위·사람이므로 독립 검증이다.
- Multi-site PPG(귓불·목·손가락(반지)·손목(시계) 동시 측정, 며칠간 일상 생활, 적외선 100 Hz): Hugging Face
  snowballlab/Multisite-PPG (CC BY-NC 4.0, 비상업 이용만). raw_data/P<번호>/ 아래의 P<번호>_<부위>_raw.npz 를
  external_data/multisite_ppg/raw_data/ 에 받아 둔다. 활동 기록은 시각이 측정 구간과 맞지 않아 쓰지 않는다.
- WildPPG(이마·가슴·손목·발목 동시 측정, 산행 등 야외 활동, 적외선 128 Hz): ETH SIPLAB, MIT 라이선스.
  polybox의 data/WildPPG_Part_*.mat(사람당 약 1.2 GB)를 external_data/wildppg_raw/ 에 받아 둔다.
  (Hugging Face의 WildPPG.mat은 창마다 정규화한 가공본이라 진폭·DC가 없어 쓰지 않는다.)
- W3-PPG(팔뚝 적외선 PPG, 128 Hz, 건강한 성인 48명이 앉기·서기·휴대폰·컴퓨터·물 마시기·걷기를 한 번 수행): Zenodo 24496086
  (CC BY-NC 4.0, 비상업 이용만). 참가자 CSV를 external_data/w3ppg/ 에 받아 둔다. Persimmon 시제품의 적외선 채널만 쓴다
  (Polar·Shimmer의 녹색 채널은 값이 음수까지 내려가 직류가 제거된 것으로 보여 뺐다). 사람마다 6~7분 기록 하나뿐이라
  120초 조각으로 나누고, 같은 사람의 여러 날 기록이 없어 '저장한 기준' 비교는 하지 않는다.
움직임은 같은 기기 가속도의 1초 표준편차 평균으로 재서 세 구간(적음·보통·많음)으로 나눈다.
적외선 신호를 40 ms 구간 평균으로 25 Hz로 바꿔 쓰고, 끊긴 곳(Multi-site는 1초 초과)은 이어 붙이지 않는다.
신호가 상수인 창(센서 멈춤·포화, ppg_pulse.FLAT_AC 미만)은 오작동으로 세지 않고 '평평' 비율로 따로 적는다. FLAT_AC가
MAX30102 ADC 단위를 가정하므로 0~1로 정규화된 WildPPG는 18비트 눈금(2^18)으로 환산해 쓴다.
"""
import argparse
import csv
import re
import zlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import check_wf_ppg as wf
import ppg_pulse as pulse

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "external_data" / "multisite_ppg" / "raw_data"
WILD_DIR = ROOT / "external_data" / "wildppg_raw"
W3_DIR = ROOT / "external_data" / "w3ppg"
SITES = {"Earring": "귓불", "Necklace": "목", "Ring": "손가락(반지)", "Watch": "손목(시계)",
         "head": "이마(야외)", "sternum": "가슴(야외)", "wrist": "손목(야외)", "ankle": "발목(야외)",
         "forearm": "팔뚝(실내)"}
WILD_SITES = ("head", "sternum", "wrist", "ankle")
SOURCES = {"Multi-site PPG": ("Earring", "Necklace", "Ring", "Watch"), "WildPPG": WILD_SITES, "W3-PPG": ("forearm",)}
GAP_MS = 1000
ADC_FULL_SCALE = 2 ** 18  # MAX30102의 18비트 ADC 눈금


def chunks_of(time, seconds):
    """끊김 없이 이어진 구간 안의 (시작, 끝) 인덱스 조각들(100 Hz 가정). 1초 넘게 끊기거나 시간이 거꾸로 간 곳에서 끊는다."""
    step = np.diff(time)
    cut = np.r_[0, np.where((step > GAP_MS) | (step < 0))[0] + 1, len(time)]
    size = seconds * 100
    return [(s, s + size) for a, b in zip(cut[:-1], cut[1:]) for s in range(a, b - size + 1, size)]


def analyze(model, seconds, ir, accel, rate, site, person):
    """5분 조각 하나를 25 Hz로 바꿔 두 모드의 소실 판정을 낸다. 맥박이 안 잡히는 조각(빈 구간 20% 초과)은 None."""
    x = wf.resample(seconds, ir)
    if x is None:
        return None
    features = np.array([f for _, f in pulse.windows_of(x)])
    # 신호가 상수인 창(센서 멈춤·포화)은 맥파가 있는 정상 구간이 아니므로 오작동으로 세지 않고 따로 보고한다
    flat = features[:, pulse.AC_COL] < pulse.FLAT_AC
    live = (pulse.predict_states(model, features, personal=False) == "absent") & ~flat
    base = pulse.baseline_stats(features)
    personal = None
    if pulse.baseline_usable(base):  # 조각의 앞 20창으로 기준을 잰 개인화(착용마다 측정) 모드
        personal = (pulse.predict_states(model, pulse.add_relative(features, base)) == "absent") & ~flat
        personal = personal[pulse.BASELINE_WINDOWS:]
    per_second = accel[:len(accel) // rate * rate].reshape(-1, rate)  # 초마다 가속도 크기의 표준편차
    return dict(site=site, person=person, motion=float(per_second.std(axis=1).mean()), live=live, personal=personal,
                snr=features[:, 2], features=features, flat=flat)


def multisite_rows(args, model):
    rows = []
    folders = sorted(args.data.glob("P*"), key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
    for folder in folders:
        person = folder.name
        rng = np.random.default_rng(int(re.sub(r"\D", "", person) or 0))
        for site in ("Earring", "Necklace", "Ring", "Watch"):
            path = folder / f"{person}_{site}_raw.npz"
            if not path.exists():
                continue
            data = np.load(path, allow_pickle=False)
            time, ir = data["timestamp"], data["ppg_ir"]
            accel = np.sqrt(data["accel_x"] ** 2 + data["accel_y"] ** 2 + data["accel_z"] ** 2)
            pieces = chunks_of(time, args.seconds)
            for index in sorted(rng.permutation(len(pieces))[:args.chunks]):
                begin, end = pieces[index]
                row = analyze(model, (time[begin:end] - time[begin]) / 1000.0, ir[begin:end], accel[begin:end], 100,
                              site, person)
                if row:
                    rows.append(row)
    return rows


def wildppg_rows(args, model):
    rows = []
    rate, size = 128, args.seconds * 128
    for path in sorted(args.wildppg.glob("WildPPG_Part_*.mat")):
        data = loadmat(path, squeeze_me=True, struct_as_record=False)
        person = f"W{data['id']}"
        rng = np.random.default_rng(zlib.crc32(person.encode()))
        # 기록 중단 구간(메모: "Index a to b ... should be excluded", MATLAB 1부터)은 모든 부위에서 뺀다
        skip = re.search(r"Index (\d+) to (\d+)", str(data["notes"]))
        bad = (int(skip.group(1)) - 1, int(skip.group(2))) if skip else None
        for site in ("head", "sternum", "wrist", "ankle"):
            device = data[site]
            # WildPPG는 0~1로 정규화된 값이다. 절대 크기를 쓰는 평평한 창 기준(FLAT_AC)이 MAX30102 ADC 단위를 가정하므로
            # 18비트 ADC 눈금(2^18)으로 환산해 맞춘다(다른 특징은 크기와 무관하다).
            ir = np.asarray(device.ppg_ir.v, dtype=float) * ADC_FULL_SCALE
            accel = np.sqrt(sum(np.asarray(getattr(device, f"acc_{axis}").v, dtype=float) ** 2 for axis in "xyz"))
            starts = [s for s in range(0, len(ir) - size + 1, size) if not bad or s + size <= bad[0] or s >= bad[1]]
            for index in sorted(rng.permutation(len(starts))[:args.chunks]):
                begin = starts[index]
                row = analyze(model, np.arange(size) / rate, ir[begin:begin + size], accel[begin:begin + size], rate,
                              site, person)
                if row:
                    rows.append(row)
    return rows


def w3ppg_rows(args, model):
    """W3-PPG: 팔뚝 적외선(Persimmon) 한 번의 6~7분 기록을 120초 조각으로 나눠 모두 쓴다(이미 128 Hz 균일 격자)."""
    rows = []
    rate, size = 128, args.w3_seconds * 128
    columns = ("time", "persimmon_ppg_infrared", "persimmon_acc_x", "persimmon_acc_y", "persimmon_acc_z")
    for path in sorted(args.w3ppg.glob("*.csv")):
        if path.name == "subject_data.csv":
            continue
        data = np.genfromtxt(path, delimiter=",", names=True, usecols=columns, dtype=float, encoding="utf-8")
        time, ir = data["time"], data["persimmon_ppg_infrared"]
        accel = np.sqrt(data["persimmon_acc_x"] ** 2 + data["persimmon_acc_y"] ** 2 + data["persimmon_acc_z"] ** 2)
        for begin in range(0, len(ir) - size + 1, size):
            end = begin + size
            row = analyze(model, time[begin:end] - time[begin], ir[begin:end], accel[begin:end], rate, "forearm", path.stem)
            if row:
                rows.append(row)
    return rows


def collect(args):
    """사람·부위마다 무작위 5분 조각을 25 Hz로 바꿔 창 특징과 판정을 낸다."""
    model = pulse.load_model(args.model)
    parts = ((args.data, "Multi-site PPG", multisite_rows), (args.wildppg, "WildPPG", wildppg_rows),
             (args.w3ppg, "W3-PPG", w3ppg_rows))
    rows = []
    for folder, source, make_rows in parts:
        if folder.exists():
            part = make_rows(args, model)
            for row in part:
                row["source"] = source
            rows += part
    if not rows:
        raise ValueError(f"{args.data}, {args.wildppg}, {args.w3ppg} 어디에도 데이터가 없습니다. 이 파일 위쪽 설명대로 받아 두세요.")
    return rows


def stops(flags, n):
    return pulse.count_stops(np.concatenate(flags), np.repeat(np.arange(len(flags)), [len(f) for f in flags]), n)


def stored_profile(rows, model):
    """개인화 모드(구매 후 한 번 진단)를 흉내 낸다: 사람·부위마다 가장 고요한(가속도가 작은) 3조각의 앞 20창 기준 중앙값을
    저장하고, 나머지 조각을 그 기준으로 판정한다. 기준 SNR이 3 dB 미만인 조각은 진단에서 버린다.
    (사람·부위, 진단 가능 여부, 나머지 조각들의 개인화 소실 판정, 같은 조각들의 실시간 소실 판정)을 낸다.
    같은 착용 안에서 시간이 지나며 기준이 맞는지를 보는 것이고, 다시 착용했을 때의 변화는 보지 못한다."""
    groups = {}
    for r in rows:
        groups.setdefault((r["site"], r["person"]), []).append(r)
    result = []
    for key, rs in groups.items():
        usable = [r for r in sorted(rs, key=lambda r: r["motion"])
                  if pulse.baseline_usable(pulse.baseline_stats(r["features"]))]
        if len(usable) < 3:
            result.append((key, False, [], []))
            continue
        picks = usable[:3]
        stored = np.median([pulse.baseline_stats(r["features"]) for r in picks], axis=0)
        rest = [r for r in rs if all(r is not p for p in picks)]
        personal = [(pulse.predict_states(model, pulse.add_relative(r["features"], stored)) == "absent") & ~r["flat"]
                    for r in rest]
        result.append((key, pulse.baseline_usable(stored), personal, [r["live"] for r in rest]))
    return result


def report(rows, args):
    print(f"사람 {len({r['person'] for r in rows})}명, {args.seconds}초 조각 {len(rows)}개 (사람·부위마다 최대 {args.chunks}개). 모델 {args.model.name}")
    print("실시간 모드(개인 기준 없음) / 개인화 모드(조각의 앞 20창으로 기준을 잼, 기준 SNR 3 dB 미만 조각은 판정 안 함)")
    print("평평한 창(신호가 상수: 센서 멈춤·포화)은 맥파가 없는 구간이라 오작동으로 세지 않고 '평평' 열에 따로 적는다(모델은 이 창을 소실로 판정한다).")
    print(f"{'부위':<12}{'시간':>6} {'평평':>6} | {'소실 판정 창':>10} {'N=5':>5} {'N=8':>5} {'N=12':>5} {'STOP/h(N=8)':>11} {'사람':>6} | "
          f"{'개인화 통과':>9} {'소실 판정 창':>10} {'N=5':>5} {'N=8':>5} | SNR 5·50·95분위(dB)")
    out = []
    for site, name in SITES.items():
        rs = [r for r in rows if r["site"] == site]
        if not rs:
            continue
        flags = [r["live"] for r in rs]
        hours = sum(len(f) for f in flags) / 3600
        st = {n: stops(flags, n) for n in (5, 8, 12)}
        people = len({r["person"] for r in rs if stops([r["live"]], 8)})
        ok = [r["personal"] for r in rs if r["personal"] is not None]
        p_hours = sum(len(f) for f in ok) / 3600
        p_st = {n: stops(ok, n) for n in (5, 8)} if ok else {5: 0, 8: 0}
        snr = np.percentile(np.concatenate([r["snr"] for r in rs]), (5, 50, 95)).round(1)
        flat_share = np.concatenate([r["flat"] for r in rs]).mean()
        print(f"{name:<12}{hours:>5.1f}h {flat_share:>6.1%} | {np.concatenate(flags).mean():>10.2%} {st[5]:>5} {st[8]:>5} {st[12]:>5} "
              f"{st[8] / hours:>11.2f} {people:>3}/{len({r['person'] for r in rs})} | {len(ok) / len(rs):>9.0%} "
              f"{(np.concatenate(ok).mean() if ok else float('nan')):>10.2%} {p_st[5]:>5} {p_st[8]:>5} | {snr}")
        out.append((name, round(hours, 2), round(float(flat_share), 5), round(float(np.concatenate(flags).mean()), 5), st[5], st[8], st[12], people,
                    len({r['person'] for r in rs}), round(p_hours, 2), p_st[5], p_st[8]))
    print("\n개인화 모드를 구매 후 한 번 진단하는 방식으로(사람·부위마다 가장 고요한 3조각의 기준 중앙값을 저장, 나머지 조각을 그 기준으로 판정)")
    print(f"{'부위':<12}{'진단 가능':>9} | {'시간':>6} {'개인화 소실 판정 창':>16} {'N=5':>5} {'N=8':>5} | {'같은 조각 실시간 소실 판정 창':>22} {'N=5':>5} {'N=8':>5}")
    stored = stored_profile(rows, pulse.load_model(args.model))
    stored_out = {}
    for site, name in SITES.items():
        mine = [s for s in stored if s[0][0] == site]
        if not mine or site == "forearm":  # W3-PPG는 사람마다 기록이 하나뿐이라 저장한 기준을 따로 시험할 수 없다
            continue
        ok = [s for s in mine if s[1]]
        personal = [f for s in ok for f in s[2]]
        live = [f for s in ok for f in s[3]]
        if not personal:
            print(f"{name:<12}{len(ok):>5}/{len(mine)}  | 진단 가능한 사람이 없습니다")
            continue
        p5, p8, l5, l8 = stops(personal, 5), stops(personal, 8), stops(live, 5), stops(live, 8)
        print(f"{name:<12}{len(ok):>5}/{len(mine)}  | {sum(len(f) for f in personal) / 3600:>5.1f}h {np.concatenate(personal).mean():>16.2%} "
              f"{p5:>5} {p8:>5} | {np.concatenate(live).mean():>22.2%} {l5:>5} {l8:>5}")
        stored_out[name] = (len(ok), len(mine), round(sum(len(f) for f in personal) / 3600, 2), p5, p8, l5, l8)
    for source in SOURCES:  # 가속도 단위가 달라 데이터셋마다 따로 나눈다
        part = [r for r in rows if r["source"] == source]
        if not part:
            continue
        motion = np.array([r["motion"] for r in part])
        low, high = np.percentile(motion, (100 / 3, 200 / 3))
        print(f"\n움직임 세기별 - {source}(실시간 모드, 모든 부위 합계. 가속도 1초 표준편차 평균의 3분위 경계 {low:.3f}, {high:.3f})")
        for name, keep in (("적음", motion <= low), ("보통", (motion > low) & (motion <= high)), ("많음", motion > high)):
            flags = [r["live"] for r, k in zip(part, keep) if k]
            if flags:
                hours = sum(len(f) for f in flags) / 3600
                print(f"  {name:<4}{hours:>6.1f}h  소실 판정 창 {np.concatenate(flags).mean():>6.2%}  N=8 STOP {stops(flags, 8)}회")
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / "multisite_check.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("site", "hours", "flat_window_rate", "live_absent_window_rate", "live_stops_n5", "live_stops_n8", "live_stops_n12",
                         "people_with_stop_n8", "people", "per_chunk_personal_hours", "per_chunk_personal_stops_n5",
                         "per_chunk_personal_stops_n8", "stored_people_ok", "stored_people", "stored_hours",
                         "stored_stops_n5", "stored_stops_n8", "same_chunks_live_stops_n5", "same_chunks_live_stops_n8"))
        writer.writerows(row + stored_out.get(row[0], ("", "", "", "", "", "", "")) for row in out)
    print(f"\n저장 {path}")
    print("정상 맥파만 있는 데이터라 STOP은 모두 오작동입니다. 소실을 얼마나 잡는지는 이 데이터로 알 수 없습니다.")


def main():
    parser = argparse.ArgumentParser(description="Multi-site PPG에서 부위별 오작동 STOP 확인")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="Multi-site PPG raw_data 폴더")
    parser.add_argument("--wildppg", type=Path, default=WILD_DIR, help="WildPPG_Part_*.mat 폴더")
    parser.add_argument("--w3ppg", type=Path, default=W3_DIR, help="W3-PPG 참가자 CSV 폴더")
    parser.add_argument("--w3-seconds", type=int, default=120, help="W3-PPG 조각 길이(초)")
    parser.add_argument("--model", type=Path, default=pulse.PILOT_MODEL_PATH)
    parser.add_argument("--chunks", type=int, default=24, help="사람·부위마다 쓸 무작위 조각 수")
    parser.add_argument("--seconds", type=int, default=300, help="조각 길이(초)")
    parser.add_argument("--results", type=Path, default=pulse.RESULTS_DIR / "pilot")
    args = parser.parse_args()
    try:
        report(collect(args), args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"오류  {error}\n")


if __name__ == "__main__":
    main()
