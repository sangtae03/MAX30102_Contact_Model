"""동맥 폐색으로 맥파를 실제로 없앤 데이터(UBC)에서 실시간 모드와 개인화 모드의 소실 검출을 평가한다.

데이터: Khalili 외, "Detecting cardiac states with wearable photoplethysmograms and implications for out-of-hospital cardiac
arrest detection" (Scientific Reports 2024)의 공개 데이터. Borealis doi:10.5683/SP3/HF0OS9 (CC BY-NC-SA 4.0, 비상업 이용만).
Code & Data.zip을 받아 참가자 폴더(Participant_P*/)를 external_data/ubc_occlusion/data/ 에 풀어 둔다(CSV와 노트북만 쓴다).
평가에만 쓰고 학습에는 쓰지 않는다.

실험: E1은 기준 → 동맥 폐색(약 1분) → 해제를 120초 시행으로 3~5번, E2는 정상 맥박 시행, 시각은 참가자 노트북에 영상 기준으로
적혀 있다(노트북은 실행하지 않고 값 목록만 읽는다). 시행마다 센서 4곳을 동시에 쟀다: 1-PPG 장치(MAX30102형 열: IR_LED, RED_LED,
Temp)가 IR_LED 한 곳, 3-PPG 장치가 PPG1~3 세 곳이다. 부위는 참가자 노트북의 placements에 있다
(MFT 중지 끝, IFT 검지 끝, IFB 검지 밑동, WI 손목 안쪽, WO 손목 바깥쪽).

판정 방식:
- 폐색 창: 5초 창이 폐색 구간 안에 (양끝 MARGIN초를 뺀) 온전히 들어간 창. 정상 창: 기준·해제 구간 안에 온전히 들어간 창과 E2 전체.
- STOP이 폐색 구간(기준 끝 ~ 폐색 끝) 안에서 나면 검출, 지연은 영상 기준 폐색 시작에서 STOP까지다(폐색 라벨이 실제 맥 소실보다
  이를 수 있어 지연은 상한이 아니라 참고값이다). 정상 창에서 나는 STOP은 오작동이다.
- 개인화(저장한 기준): 사람·부위마다 첫 E1 시행의 기준 구간(정상 창)의 (진폭, SNR) 중앙값을 저장하고 나머지 시행을 그 기준으로 판정한다.
  기준 SNR이 게이트(3 dB) 미만이면 그 사람·부위는 개인화에서 뺀다. 같은 날 같은 착용이므로 재착용 변화는 반영하지 못한다.
  비교는 같은 시행들에 대한 실시간 판정과 한다.
"""
import argparse
import ast
import csv
import json
import re
from pathlib import Path

import numpy as np

import check_wf_ppg as wf
import ppg_pulse as pulse

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "external_data" / "ubc_occlusion" / "data"
SITE_NAMES = {"MFT": "중지 끝", "IFT": "검지 끝", "IFB": "검지 밑동", "WI": "손목 안쪽", "WO": "손목 바깥쪽"}
MARGIN = 2.0                 # 구간 경계에서 영상 라벨의 오차를 피하려고 뺀다(초)
STOP_VALUES = (5, 8, 12)
WINDOW_S = pulse.WINDOW / pulse.SAMPLE_RATE


def read_list(text, name, opener, closer):
    match = re.search(rf"^{name}\s*=\s*(\{opener})", text, re.M)
    if not match:
        return None
    depth = 0
    for j in range(match.start(1), len(text)):
        depth += text[j] == opener
        depth -= text[j] == closer
        if depth == 0:
            try:
                return ast.literal_eval(text[match.start(1):j + 1])
            except (ValueError, SyntaxError):
                return None
    return None


def parse_notebook(path):
    """참가자 노트북에서 부위·시각 보정·E1 구간 시각을 읽는다. 코드는 실행하지 않고 리터럴만 해석한다."""
    notebook = json.loads(Path(path).read_text(encoding="utf-8"))
    text = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    meta = {"placements": read_list(text, "placements", "{", "}")}
    for name in ("start_times", "exp1_baseline_time", "exp1_occlusion_time", "exp1_release_time"):
        meta[name] = read_list(text, name, "[", "]")
    return meta if all(meta.values()) else None


def read_streams(path, columns):
    data = np.loadtxt(path, delimiter=",", usecols=columns, ndmin=2)
    return data[:, 0], data[:, 1:]


def synced(one_path, three_path, shift):
    """노트북의 시각 맞춤. shift = t3 - t1. 양수면 1-PPG 앞부분, 음수면 3-PPG 앞부분을 잘라 0에서 시작하게 한다."""
    t1, ir = read_streams(one_path, (0, 1))
    t3, ppg = read_streams(three_path, (0, 1, 2, 3))
    if shift > 0:
        keep = t1 >= shift
        t1, ir = t1[keep] - t1[keep][0], ir[keep]
    else:
        keep = t3 >= -shift
        t3, ppg = t3[keep] - t3[keep][0], ppg[keep]
    return {"IR_LED": (t1, ir[:, 0]), "PPG1": (t3, ppg[:, 0]), "PPG2": (t3, ppg[:, 1]), "PPG3": (t3, ppg[:, 2])}


def stream_windows(t, x):
    """(창 끝 시각(초), 구간 번호, 특징). 1초 넘게 끊기거나 시간이 거꾸로 간 곳은 따로 처리한다."""
    cuts = np.r_[0, np.where((np.diff(t) > 1.0) | (np.diff(t) < 0))[0] + 1, len(t)]
    ends, segs, feats = [], [], []
    for index, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        if b - a < 8 * 50:
            continue
        series = wf.resample(t[a:b] - t[a], x[a:b])
        if series is None or len(series) < pulse.WARMUP + pulse.WINDOW:
            continue
        for end, f in pulse.windows_of(series):
            ends.append(t[a] + end * wf.STEP)
            segs.append(index)
            feats.append(f)
    return np.array(ends), np.array(segs), np.array(feats)


def crossings(flags, segs, n):
    """연속 소실이 n창에 도달하는 창의 인덱스들(= STOP이 나는 순간)."""
    found, streak, previous = [], 0, None
    for i, (flag, seg) in enumerate(zip(flags, segs)):
        if seg != previous:
            streak, previous = 0, seg
        streak = streak + 1 if flag else 0
        if streak == n:
            found.append(i)
    return found


def build_trials(data_dir):
    """사람·시행·부위별로 창 특징과 구간 라벨을 만든다. 반환: 시행 딕셔너리 목록."""
    trials = []
    for folder in sorted(data_dir.glob("Participant_P*"), key=lambda p: int(re.sub(r"\D", "", p.name))):
        person = folder.name.replace("Participant_", "")
        number = person[1:].lower()
        notebooks = [n for n in folder.glob("*.ipynb") if "checkpoint" not in str(n)]
        meta = parse_notebook(notebooks[0]) if notebooks else None
        if meta is None:
            print(f"! {person}: 노트북에서 구간 시각을 읽지 못해 건너뜀")
            continue
        site_of = {"IR_LED": meta["placements"]["IR_LED"], "PPG1": meta["placements"]["PPG1"],
                   "PPG2": meta["placements"]["PPG2"], "PPG3": meta["placements"]["PPG3"]}
        for k in range(len(meta["exp1_occlusion_time"])):
            one, three = folder / f"p{number}_E1T{k + 1}.csv", folder / f"p{number}_E1T{k + 1}_ecg.csv"
            if not (one.exists() and three.exists()) or k >= len(meta["start_times"]):
                continue
            t3, t1 = meta["start_times"][k]
            shift = t3 - t1
            base, occ, rel = (list(meta[name][k]) for name in ("exp1_baseline_time", "exp1_occlusion_time", "exp1_release_time"))
            if shift < 0:  # 노트북과 같게 3-PPG가 먼저 시작한 만큼 구간을 앞으로 당긴다
                base[1] += shift
                occ = [occ[0] + shift, occ[1] + shift]
                rel[0] += shift
            for channel, (t, x) in synced(one, three, shift).items():
                ends, segs, feats = stream_windows(t, x)
                if len(ends):
                    trials.append(dict(person=person, trial=f"E1T{k + 1}", order=k, site=site_of[channel], kind="E1", ends=ends, segs=segs,
                                       feats=feats, base=tuple(base), occ=tuple(occ), rel=tuple(rel)))
        for path in sorted(folder.glob(f"p{number}_E2*T*.csv")):
            if path.name.endswith("_ecg.csv"):
                continue
            three = path.with_name(path.stem + "_ecg.csv")
            if not three.exists():
                continue
            t1, ir = read_streams(path, (0, 1))
            t3, ppg = read_streams(three, (0, 1, 2, 3))
            streams = {"IR_LED": (t1, ir[:, 0]), "PPG1": (t3, ppg[:, 0]), "PPG2": (t3, ppg[:, 1]), "PPG3": (t3, ppg[:, 2])}
            for channel, (t, x) in streams.items():
                ends, segs, feats = stream_windows(t, x)
                if len(ends):
                    trials.append(dict(person=person, trial=path.stem.split("_")[1], order=100, site=site_of[channel], kind="E2", ends=ends,
                                       segs=segs, feats=feats))
    return trials


def zones(trial):
    """창마다 'normal'(정상 구간 안), 'occlusion'(폐색 구간 안), 'zone_detect'(검출로 세는 시점), 'other'."""
    ends = trial["ends"]
    if trial["kind"] == "E2":
        return np.full(len(ends), "normal"), np.zeros(len(ends), bool)
    (b0, b1), (o0, o1), (r0, r1) = trial["base"], trial["occ"], trial["rel"]
    start = ends - WINDOW_S
    normal = ((start >= b0) & (ends <= b1 - MARGIN)) | ((start >= r0 + MARGIN) & (ends <= r1))
    occlusion = (start >= o0 + MARGIN) & (ends <= o1 - MARGIN)
    label = np.where(normal, "normal", np.where(occlusion, "occlusion", "other"))
    detect = (ends > b1) & (ends <= o1)
    return label, detect


def stored_baselines(trials):
    """사람·부위마다 첫 E1 시행의 기준 구간(정상 창) 중앙값 (AC, SNR). 게이트를 못 넘으면 저장하지 않는다."""
    stored = {}
    first = {}
    for trial in trials:
        if trial["kind"] == "E1":
            key = (trial["person"], trial["site"])
            if key not in first or trial["order"] < first[key]["order"]:
                first[key] = trial
    for key, trial in first.items():
        label, _ = zones(trial)
        base_windows = trial["feats"][(label == "normal") & (trial["ends"] <= trial["base"][1])][:pulse.BASELINE_WINDOWS]
        if len(base_windows) >= 10:
            value = np.array([max(float(np.median(base_windows[:, pulse.AC_COL])), 1e-9), float(np.median(base_windows[:, pulse.SNR_COL]))])
            if pulse.baseline_usable(value):
                stored[key] = (value, trial["trial"])
    return stored


def evaluate(trials, model, mode, stored=None):
    """부위(site)별 집계. mode='live'면 모든 시행, mode='stored'면 저장한 기준이 있는 (사람, 부위)의 첫 시행을 뺀 시행."""
    result = {}
    for trial in trials:
        key = (trial["person"], trial["site"])
        if mode == "stored":
            if key not in stored or trial["trial"] == stored[key][1]:
                continue
            feats = pulse.add_relative(trial["feats"], stored[key][0])
            flags = pulse.predict_states(model, feats, personal=True) == "absent"
        else:
            flags = pulse.predict_states(model, trial["feats"], personal=False) == "absent"
        add_trial(result, trial, flags)
    return result


def evaluate_live_same(trials, model, stored):
    """개인화 비교용: 저장한 기준이 있는 (사람, 부위)의 첫 시행을 뺀 같은 시행들을 실시간 모드로 판정한다."""
    result = {}
    for trial in trials:
        key = (trial["person"], trial["site"])
        if key not in stored or trial["trial"] == stored[key][1]:
            continue
        add_trial(result, trial, pulse.predict_states(model, trial["feats"], personal=False) == "absent")
    return result


def add_trial(result, trial, flags):
    site = result.setdefault(trial["site"], dict(people=set(), trials=0, occ_windows=0, occ_absent=0, normal_windows=0, normal_absent=0,
                                                   detect={n: [] for n in STOP_VALUES}, false={n: 0 for n in STOP_VALUES}, e1=0))
    label, detect_zone = zones(trial)
    site["people"].add(trial["person"])
    site["normal_windows"] += int((label == "normal").sum())
    site["normal_absent"] += int(((label == "normal") & flags).sum())
    if trial["kind"] == "E1":
        site["trials"] += 1
        site["occ_windows"] += int((label == "occlusion").sum())
        site["occ_absent"] += int(((label == "occlusion") & flags).sum())
    for n in STOP_VALUES:
        hits = crossings(flags, trial["segs"], n)
        site["false"][n] += sum(1 for i in hits if label[i] == "normal")
        if trial["kind"] == "E1":
            found = [trial["ends"][i] - trial["occ"][0] for i in hits if detect_zone[i]]
            site["detect"][n].append(min(found) if found else None)


def summarize(result, order):
    rows = []
    for code in order:
        if code not in result:
            continue
        d = result[code]
        hours = d["normal_windows"] / 3600
        row = dict(site=code, people=len(d["people"]), trials=d["trials"], hours=hours,
                   occ_absent=d["occ_absent"] / max(d["occ_windows"], 1), normal_absent=d["normal_absent"] / max(d["normal_windows"], 1))
        for n in STOP_VALUES:
            delays = [v for v in d["detect"][n] if v is not None]
            row[f"detect{n}"] = len(delays) / max(len(d["detect"][n]), 1)
            row[f"delay{n}"] = float(np.median(delays)) if delays else float("nan")
            row[f"false{n}"] = d["false"][n]
            row[f"false_h{n}"] = d["false"][n] / hours if hours else float("nan")
        rows.append(row)
    return rows


def print_table(title, rows):
    print(f"\n{title}")
    print(f"{'부위':<14}{'사람':>4}{'폐색':>5}{'정상h':>7} | {'폐색 창 소실 판정':>15} {'정상 창 소실 판정':>15} | "
          f"{'검출 N=5':>9}{'지연(s)':>8} {'검출 N=8':>9}{'지연(s)':>8} {'검출 N=12':>10} | {'오작동 N=5':>10}{'N=8':>5}{'N=12':>6}{'(N=8)/h':>9}")
    for r in rows:
        print(f"{SITE_NAMES.get(r['site'], r['site']) + '(' + r['site'] + ')':<14}{r['people']:>4}{r['trials']:>5}{r['hours']:>7.2f} | "
              f"{r['occ_absent']:>15.1%} {r['normal_absent']:>15.2%} | {r['detect5']:>9.0%}{r['delay5']:>8.1f} {r['detect8']:>9.0%}{r['delay8']:>8.1f} "
              f"{r['detect12']:>10.0%} | {r['false5']:>10}{r['false8']:>5}{r['false12']:>6}{r['false_h8']:>9.2f}")


def main():
    parser = argparse.ArgumentParser(description="UBC 동맥 폐색 PPG에서 실시간·개인화 모드 소실 검출 평가")
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--model", type=Path, default=pulse.PILOT_MODEL_PATH)
    parser.add_argument("--results", type=Path, default=pulse.RESULTS_DIR / "pilot")
    args = parser.parse_args()
    if not args.data.exists():
        parser.exit(1, f"오류  {args.data}가 없습니다. 이 파일 위쪽 설명대로 받아 두세요.\n")
    model = pulse.load_model(args.model)
    trials = build_trials(args.data)
    order = list(SITE_NAMES)
    print(f"참가자 {len({t['person'] for t in trials})}명, 시행×부위 {len(trials)}개 (E1 {sum(t['kind'] == 'E1' for t in trials)}개, E2 {sum(t['kind'] == 'E2' for t in trials)}개)")
    print(f"구간 경계 {MARGIN:.0f}초는 뺀다. 검출은 STOP이 '기준 끝~폐색 끝' 안에 나는 시행의 비율, 지연은 영상 기준 폐색 시작부터 STOP까지(중앙값).")
    live = summarize(evaluate(trials, model, "live"), order)
    print_table("실시간 모드(개인 기준 없음): 모든 시행", live)
    stored = stored_baselines(trials)
    print(f"\n저장한 기준을 만들 수 있는 (사람, 부위): {len(stored)}개 (게이트 SNR {pulse.BASELINE_MIN_SNR_DB:.0f} dB 이상)")
    pers = summarize(evaluate(trials, model, "stored", stored), order)
    same = summarize(evaluate_live_same(trials, model, stored), order)
    print_table("개인화 모드(첫 시행 기준 구간으로 저장한 기준): 나머지 시행", pers)
    print_table("같은 시행을 실시간 모드로 판정", same)
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / "occlusion_check.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        keys = ["site", "people", "trials", "hours", "occ_absent", "normal_absent"] + [f"{p}{n}" for n in STOP_VALUES for p in ("detect", "delay", "false", "false_h")]
        writer.writerow(["mode"] + keys)
        for name, rows in (("live", live), ("stored", pers), ("live_same_trials", same)):
            for r in rows:
                writer.writerow([name] + [round(r[k], 5) if isinstance(r[k], float) else r[k] for k in keys])
    print(f"\n저장 {path}")


if __name__ == "__main__":
    main()
