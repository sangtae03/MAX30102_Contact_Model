# MAX30102 손가락 접촉 판별

ESP32-S3에서 적색·적외선 원시값을 읽고, PC에서 손가락 접촉과 비접촉을 판별합니다. 각 2초 구간의 적색·적외선 중앙값과 10–90백분위 범위를 로지스틱 회귀에 입력합니다.

## 연결과 펌웨어

| MAX30102 | ESP32-S3 |
|---|---|
| VIN | 3V3 |
| GND | GND |
| SDA | GPIO1 |
| SCL | GPIO2 |

`firmware/MAX30102_Stream/MAX30102_Stream.ino`가 `PPG,순번,RED,IR` 형식으로 초당 약 25쌍을 보냅니다. 다시 업로드할 때는 Arduino IDE에서 `ESP32S3 Dev Module`, `Flash Size 16MB`, `OPI PSRAM`, `USB Mode Hardware CDC and JTAG`, `USB CDC On Boot Enabled`를 선택하세요. Python이 COM 포트를 사용할 때는 Arduino 시리얼 모니터를 닫아 주세요. [MAX30102 데이터시트](https://www.analog.com/media/en/technical-documentation/data-sheets/max30102.pdf)

## VS Code에서 실행

이 폴더를 VS Code에서 열고 PowerShell 터미널을 사용하세요. 현재 보드는 `COM16`으로 연결됐고, 포트 번호가 바뀌면 아래 명령에서 바꿔 주세요.

첫 설정은 Python 3.11로 합니다. 가상 환경은 Windows 로컬 앱 데이터 폴더에 저장합니다.

```powershell
$modelEnv = Join-Path $env:LOCALAPPDATA 'HeroBand/MAX30102Model/.venv'
py -3.11 -m venv $modelEnv
$modelPython = Join-Path $modelEnv 'Scripts/python.exe'
& $modelPython -m pip install -r requirements.txt
```

가상 환경을 이미 설정했다면 새 터미널에서 아래 변수 두 줄부터 실행하세요.

```powershell
$modelEnv = Join-Path $env:LOCALAPPDATA 'HeroBand/MAX30102Model/.venv'
$modelPython = Join-Path $modelEnv 'Scripts/python.exe'
& $modelPython ppg_contact.py probe --port COM16
& $modelPython ppg_contact.py collect --port COM16
& $modelPython ppg_contact.py train
& $modelPython ppg_contact.py live --port COM16
```

- `probe`는 연속 샘플 50개의 원시값 범위를 확인합니다.
- `collect`는 화면 안내에 따라 한 상태를 약 4초씩 기록합니다. 손가락을 떼거나 센서 창에 가볍게 올린 상태에서 Enter를 누르고, 다음 안내가 나올 때까지 유지하세요. 접촉과 비접촉을 모두 기록한 구간마다 `data/`에 저장합니다.
- `train`은 같은 수집 구간이 학습과 검증에 동시에 들어가지 않도록 나눕니다. 최소 3쌍이 필요하고, 기본 수집은 4쌍입니다. 학습이 끝나면 같은 폴더에 `contact_model.joblib`을 만듭니다. [scikit-learn GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)
- `live`는 약 2초마다 접촉 상태와 접촉 점수를 출력합니다. 같은 프로젝트에서 학습한 모델 파일을 사용하고, 종료하려면 Ctrl+C를 누르세요.

## 파형 기반 맥파 상태 모델 (`ppg_pulse.py`)

진폭 크기 대신 파형이 맥박다운지를 보고 판정해서, 맥이 약한 사람도 같은 기준으로 분석하는 모델입니다. 같은 스트리밍 펌웨어를 사용합니다.

- 상태: `no_contact`(비접촉), `pulse`(맥파 있음), `weak`(맥파 약화), `absent`(맥파 소실), `poor_signal`(움직임 등 신호 불량)
- 판정: 5초 창을 1초마다 이동합니다. 접촉 여부는 IR 밝기(DC)로, 나머지 상태는 진폭과 무관한 특징인 주기성(자기상관), 맥박 대역 SNR, 기저선 변화로 판정합니다.
- 정지 규칙: `absent`가 3초 연속되면 `STOP`, 그 뒤 `pulse`로 돌아오면 `RETIGHTEN`을 출력합니다.

```powershell
& $modelPython ppg_pulse.py collect --port COM16 --person p1
& $modelPython ppg_pulse.py ramp --port COM16 --person p1
& $modelPython ppg_pulse.py train
& $modelPython ppg_pulse.py timeline data_pulse/ramp_p1_xxxxxxxx_01.csv
& $modelPython ppg_pulse.py live --port COM16
```

- `collect`는 다섯 상태를 무작위 순서로 각 20초씩, 기본 2회 기록해 `data_pulse/`에 저장합니다. `--person`에는 사람마다 다른 영문·숫자 ID를 넣으세요. 맥파 약화·소실은 검지를 센서에 가볍게 올린 채 다른 손으로 검지 뿌리를 쥐어 만듭니다. 압박은 한 번에 20초 이내로 하고, 저림·통증·변색이 있으면 즉시 푸세요.
- `ramp`는 가볍게 올림 10초 → 점점 세게 쥠 10초 → 꽉 쥔 채 유지 10초 → 풀기 5초를 연속으로 기록합니다. 학습에는 쓰지 않고 `timeline`의 시연·지연 평가에 씁니다.
- `train`은 사람 단위 교차검증 결과(5상태 정확도, 혼동행렬)를 출력합니다. 맥파 성분을 1/2·1/4·1/8로 줄인 모의 약한 맥에서 개인 기준 진폭 비율 임계값(A)과 파형 모델(B)을 비교해 `results/weak_pulse_curve.csv`에 저장하고, 모델은 `pulse_model.joblib`로 저장합니다. 사람이 한 명뿐이면 세션 단위로 검증하므로 사람 간 일반화는 확인되지 않습니다.
- `timeline`은 `ramp` 파일을 1초 단위로 판정하고, 압박 시작부터 `STOP`까지의 시간을 출력해 `results/`에 CSV로 저장합니다.
- `live`는 1초마다 상태, 주기성, SNR, 정지 신호를 출력합니다.
