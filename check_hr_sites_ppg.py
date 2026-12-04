"""여덟 부위(손가락·이마·관자놀이·귀·팔뚝·손목)에서 잰 정상 맥 PPG로 실시간 모드의 오작동을 평가한다.

데이터: Kuo·Khalili, "PPG Heart Rate Estimation Dataset" (UBC, Borealis doi:10.5683/SP3/WVFKUM, CC BY-NC-SA 4.0, 비상업 이용만).
논문 "Predicting Heart Rate Estimation Accuracy: Analysis of Photoplethysmography Sensor Measurements on Eight Anatomical Sites"의
보조 데이터다. 참가자 8명이 가만히 있는 동안 IR 센서 3개(18비트 ADC 카운트 규모, 50 Hz)와 ECG를 같이 쟀다(시행마다 약 2분,
6000표본). 데이터 문서에는 센서 모델이 적혀 있지 않다.
시행1 손가락(검지 밑동, 왼 중지 끝, 오른 중지 끝) / 시행2 이마·왼 관자놀이·오른 관자놀이 / 시행3 귀 뒤 꼭지뼈·왼 귓불·오른 귓불 /
시행4 오른 팔뚝·왼 손목·오른 손목. 센서 순서는 참가자 노트북의 ppg_placements_subset(8명 모두 같음)에서 읽었다.

받는 법: Borealis에서 Participant_P1.zip ~ Participant_P8.zip을 받아 external_data/ubc_hr_sites/raw/ 에 둔다(압축은 풀지 않는다.
이 스크립트가 zip 안의 CSV만 메모리로 읽고, 같이 들어 있는 노트북·pkl은 열지 않는다). 평가에만 쓰고 학습에는 쓰지 않는다.

한계(중요): 모두 가만히 있는 건강한 사람의 정상 맥이다. 맥 소실(폐색)은 없으므로 검출률은 알 수 없고, 정상 맥을 소실로 잘못 판정하는
오작동(STOP)과 '소실' 판정 창 비율만 잰다. 시행 길이가 짧아 부위당 총 시간이 1시간도 안 된다.
"""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np

import check_occlusion_ppg as occ
import ppg_pulse as pulse

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "external_data" / "ubc_hr_sites" / "raw"
SITES = {
    1: [("FB", "검지 밑동"), ("FLT", "왼 중지 끝"), ("FRT", "오른 중지 끝")],
    2: [("FH", "이마"), ("TL", "왼 관자놀이"), ("TR", "오른 관자놀이")],
    3: [("MA", "귀 뒤 뼈"), ("EL", "왼 귓불"), ("ER", "오른 귓불")],
    4: [("FA", "오른 팔뚝"), ("WL", "왼 손목"), ("WR", "오른 손목")],
}
GROUPS = [("손가락", ["FB", "FLT", "FRT"]), ("머리(이마·관자놀이)", ["FH", "TL", "TR"]),
          ("귀", ["MA", "EL", "ER"]), ("팔뚝", ["FA"]), ("손목", ["WL", "WR"])]
STOP_VALUES = (5, 8, 12)


def read_csv(archive, member):
    return np.loadtxt(io.StringIO(archive.read(member).decode("utf-8", "replace")), delimiter=",", usecols=(0, 1, 2, 3), ndmin=2)


def collect(data_dir, model):
    rows, rejected = [], []
    for person in range(1, 9):
        path = data_dir / f"Participant_P{person}.zip"
        if not path.exists():
            continue
        with zipfile.ZipFile(path) as archive:
            for trial, sites in SITES.items():
                member = f"Participant_P{person}/experiment1_trial{trial}_ppg_ecg.csv"
                data = read_csv(archive, member)
                t = data[:, 0]
                for k, (code, name) in enumerate(sites, start=1):
                    ends, segs, feats = occ.stream_windows(t, data[:, k])
                    if len(feats) == 0:
                        rejected.append((person, code))
                        continue
                    flags = pulse.predict_states(model, feats, personal=False) == "absent"
                    flat = feats[:, pulse.AC_COL] < pulse.FLAT_AC
                    rows.append(dict(person=person, code=code, name=name, windows=len(flags), absent=int(flags.sum()), flat=int(flat.sum()),
                                     snr=float(np.median(feats[:, pulse.SNR_COL])),
                                     stops={n: len(occ.crossings(flags, segs, n)) for n in STOP_VALUES}))
    return rows, rejected


def summarize(rows, codes):
    picked = [r for r in rows if r["code"] in codes]
    if not picked:
        return None
    windows = sum(r["windows"] for r in picked)
    hours = windows / 3600
    out = dict(people=len({r["person"] for r in picked}), streams=len(picked), hours=hours,
               absent=sum(r["absent"] for r in picked) / windows, flat=sum(r["flat"] for r in picked) / windows,
               snr=float(np.median([r["snr"] for r in picked])))
    for n in STOP_VALUES:
        total = sum(r["stops"][n] for r in picked)
        out[f"stop{n}"] = total
        out[f"stop_h{n}"] = total / hours
        out[f"people{n}"] = len({r["person"] for r in picked if r["stops"][n] > 0})
    return out


def main():
    parser = argparse.ArgumentParser(description="여덟 부위 정상 맥 PPG에서 실시간 모드 오작동 평가")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--model", type=Path, default=pulse.PILOT_MODEL_PATH)
    parser.add_argument("--results", type=Path, default=pulse.RESULTS_DIR / "pilot")
    args = parser.parse_args()
    if not args.data.exists():
        parser.exit(1, f"오류  {args.data}가 없습니다. 이 파일 위쪽 설명대로 zip을 받아 두세요.\n")
    model = pulse.load_model(args.model)
    rows, rejected = collect(args.data, model)
    print(f"스트림 {len(rows)}개 평가, 쓸 수 없어 뺀 것 {len(rejected)}개 {rejected}")
    print("모두 가만히 있는 정상 맥 → 소실 판정과 STOP은 전부 오작동. 시간은 1초 간격 창 개수 기준.\n")
    head = f"{'부위':<16}{'사람':>4}{'시간(h)':>8}{'SNR중앙':>8}{'소실 판정 창':>12}{'평평 창':>8} | {'STOP N=5':>9}{'N=8':>5}{'N=12':>6}{'(N=8)/h':>9}{'N=8 사람':>9}"
    print(head)
    table = []
    for label, codes in GROUPS + [(name, [code]) for sites in SITES.values() for code, name in sites]:
        s = summarize(rows, codes)
        if s is None:
            continue
        table.append((label, codes, s))
        print(f"{label:<16}{s['people']:>4}{s['hours']:>8.2f}{s['snr']:>8.1f}{s['absent']:>12.2%}{s['flat']:>8.2%} | "
              f"{s['stop5']:>9}{s['stop8']:>5}{s['stop12']:>6}{s['stop_h8']:>9.2f}{s['people8']:>9}")
    print("\n사람별 '소실' 판정 창 비율(%): 팔뚝·손목·손가락")
    for code, name in (("FA", "오른 팔뚝"), ("WL", "왼 손목"), ("WR", "오른 손목"), ("FLT", "왼 중지 끝"), ("FRT", "오른 중지 끝")):
        per = {r["person"]: r["absent"] / r["windows"] for r in rows if r["code"] == code}
        print(f"{name:<10}" + " ".join(f"P{p}:{per[p]:>5.1%}" for p in sorted(per)))
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / "hr_sites_check.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "people", "streams", "hours", "median_snr_db", "absent_share", "flat_share"]
                        + [f"{p}{n}" for n in STOP_VALUES for p in ("stops_", "stops_per_h_", "people_with_stop_")])
        for label, codes, s in table:
            writer.writerow([label, s["people"], s["streams"], round(s["hours"], 4), round(s["snr"], 2), round(s["absent"], 5), round(s["flat"], 5)]
                            + [round(s[f"{p}{n}"], 4) for n in STOP_VALUES for p in ("stop", "stop_h", "people")])
    print(f"\n저장 {path}")


if __name__ == "__main__":
    main()
