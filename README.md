# CSI 기반 사람 스켈레톤 추정

ESP32 계열 노드 6개의 Wi-Fi CSI만으로 사람의 2D 관절 13개와 동작(서있기, 걷기, 넘어지기, 누워있기, 천천히 눕기, 기타)을 추정합니다. 과거 3.2초의 CSI만 사용하므로 실시간으로 동작합니다.

## 설치

Python 3.10, Windows 기준입니다.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

저장소에는 코드와 학습된 v3 모델(`outputs/runs/v3_posture/model.pt`)만 들어 있습니다. 원본 데이터(`data/`)와 결과 영상은 용량과 참가자 얼굴 노출 문제로 올리지 않았습니다. 실시간 실행에는 모델만 있으면 되고, 재학습하려면 `data/` 아래에 원래 폴더 구조(`csi/`, `labels/`, `video/`, `pose/`)대로 데이터를 넣어야 합니다. 포즈 추출에 쓰는 `weights/yolo11s-pose.pt`는 ultralytics에서 받아 `weights/`에 넣습니다.

## 실행

Windows, 프로젝트 폴더 기준입니다. 처음 10초는 보정 시간이므로 **사람이 서서 가만히 있어야 합니다.** ESC로 종료합니다.

기본 모델은 v5(`outputs/runs/v5_drift/model.pt`)이며 **그날 빈 방을 2분 녹화한 파일**로 보정합니다. 날짜나 환경이 바뀌어 생기는 CSI 기본값 차이가 누움 신호보다 커서, 처음 10초 서 있기로 보정하는 v3는 다른 날 눕기·넘어지기를 놓쳤습니다.

```powershell
# 0. 시작 전: 방을 비우고 2분 녹화 (수집 프로그램 폴더에서)
python csi_v2_receiver.py --session empty_today --duration 120 --no-csv

# 실시간 (권장): 수집 프로그램(csi_v2_receiver.py)은 끄고, 모델이 ESP의 UDP 5005번을 직접 받음. 디스크에 아무것도 저장하지 않음
.venv\Scripts\python.exe scripts\realtime.py --udp 5005 --empty-room <empty_today_raw.bin 경로>

# 빈 방 파일 없이 시작하면: 준비되었을 때 화면에서 E(또는 터미널에 e + Enter) -> 30초 안에 퇴장 -> 2분 측정 -> 시작.
# 측정한 빈 방은 outputs\empty_room\에 저장되어 다음에 --empty-room으로 다시 쓸 수 있음
.venv\Scripts\python.exe scripts\realtime.py --udp 5005

# 이전 모델(v3, 서 있기로 보정): 링크 30개가 모두 들어오면(마지막 ESP를 꽂으면) 음성 안내 후 10초 뒤 자동으로 10초 보정.
# 언제든 C(또는 c + Enter)로 다시 보정. 대기 시간은 --calib-delay, 음성 끄기는 --no-voice
.venv\Scripts\python.exe scripts\realtime.py --udp 5005 --model outputs\runs\v3_posture\model.pt

# 모델은 이 노트북에서 돌리고, 받은 패킷을 그대로 서버(AWS 등)에도 복사 전송
.venv\Scripts\python.exe scripts\realtime.py --udp 5005 --forward <서버IP>:<포트>

# 최근 10분만 1분 단위 .bin으로 저장하고 오래된 파일은 자동 삭제
.venv\Scripts\python.exe scripts\realtime.py --udp 5005 --record outputs\live --keep-minutes 10

# 수집 프로그램을 켠 채로 쓰려면: 그 프로그램이 쓰는 .bin(또는 폴더)을 따라 읽음 (수집 프로그램의 .bin은 계속 커짐)
.venv\Scripts\python.exe scripts\realtime.py --follow <수집 프로그램이 저장하는 폴더>

# 녹화 파일을 실제 속도로 재생하며 화면에 표시
.venv\Scripts\python.exe scripts\realtime.py --replay data\csi\23_test_01_raw.bin

# 결과 영상으로 저장 (창 없이)
.venv\Scripts\python.exe scripts\realtime.py --replay data\csi\23_test_01_raw.bin --no-window --save-video outputs\replay.mp4

# 수집 프로그램 없이 UDP를 직접 받기 (받은 패킷을 .bin으로 저장)
.venv\Scripts\python.exe scripts\realtime.py --udp 5005 --record outputs\live.bin

# 학습에서 뺀 세션 5의 실제 영상에 예측을 겹쳐 그리기
.venv\Scripts\python.exe scripts\visualize_holdout.py --out outputs\panels.jpg --video outputs\holdout5.mp4
```

UDP 패킷 하나에는 `.bin` 레코드에서 `[pc_time][length]`를 뺀 원본 패킷(매직 `0xC5B7`) 하나가 들어 있어야 합니다. 실제 수집 방식이 다르면 `scripts/realtime.py`의 `udp_stream`만 바꾸면 됩니다.

표시되는 좌표는 세션 1 카메라 화면 기준(1920x1080)입니다.

## 다시 학습하기

```powershell
.venv\Scripts\python.exe scripts\extract_pose.py        # 비디오에서 YOLO 포즈 추출 (이어서 처리 가능)
.venv\Scripts\python.exe scripts\register_camera.py     # 세션별 카메라 변환
.venv\Scripts\python.exe scripts\build_dataset.py       # CSI, 포즈, 레이블 시간 맞춤
# 학습 train 1~4, 검증 train 5 (가장 좋은 에폭을 고름), 테스트 test1
.venv\Scripts\python.exe scripts\train.py --train 1 2 3 4 --val 5 --name v3_posture --epochs 20 --val-every 2 --motion-input --posture-head --confusion-weight 1.0 --norm calib --threads 4 --dropout 0.25 --noise 0.2 --link-drop 0.1
.venv\Scripts\python.exe scripts\evaluate.py --folds --test-run v3_posture
```

현재 기본 모델은 `outputs/runs/v3_posture/model.pt`입니다. 동작 판정은 CSI 변화량, 예측 스켈레톤의 몸통 기울기, 몸 중심, 관절 속도를 함께 보고, 학습할 때 걷기와 누워있기를 섞으면 벌점을 받습니다.

### v5 (빈 방 보정, 발표·논문 기준 모델)

```powershell
.venv\Scripts\python.exe scripts\train.py --train 1 2 3 4 --val 5 --name v5_drift --epochs 20 --val-every 2 --motion-input --posture-head --confusion-weight 1.0 --norm empty --empty-file data/csi/17_n6_empty_raw.bin --drift-aug 2.5 --drift-sessions 1 2 3 --threads 4 --dropout 0.25 --noise 0.2 --link-drop 0.1
```

학습에 쓴 설정은 `model.pt` 안의 `args`에도 그대로 저장되어 있습니다. `outputs/dataset/session1~5.npz`, `test.npz`가 있으면 앞의 세 단계(YOLO 추출, 카메라 변환, 시간 맞춤)는 건너뛸 수 있습니다.

### v7 (전시장 현장 적응 + 영역 안 사람 감지, 전시 서버에 배포한 모델)

v5에서 이어서, 2026-11-11 전시장에서 음성 안내로 녹화한 데이터로 미세조정합니다. 영상이 없어 정답은 음성 안내 시각으로 붙이고(`adapt.py`의 `cue_labels`), 사람 감지 가중치(로지스틱 회귀, 30개 경로)도 같은 실행에서 `presence.json`으로 만듭니다.

```powershell
# 1) 녹화 (팀 서버에서 관찰 모드를 켜고 음성 안내, 끝나면 .bin을 내려받음)
.venv\Scripts\python.exe scripts\guided_session.py --plan plans/venue_adapt.csv --out outputs/live/venue_01 --raw data/csi/venue_01_raw.bin --model csipose_tcn_v5_drift
# 2) 미세조정 + 사람 감지 학습 (3번째 반복은 확인용으로 제외)
.venv\Scripts\python.exe scripts\adapt.py --raw data/csi/venue_01_raw.bin --events outputs/live/venue_01_events.csv --name v7_venue --slow-lie-boost 1.0 --height-weight 1.0 --pose-weight 0.5
# 3) 서버 저장소로 내보내기 (manifest의 sha256과 presence 가중치를 채움)
.venv\Scripts\python.exe scripts\export_server_model.py --run v7_venue --name csipose_tcn_v7_venue --server ..\CareWave-Motion-State --title "ESP 6대 전신 13관절 + 행동 6종 (TCN v7_venue 전시장 적응)"
```

- v8(배포 안 함)은 v7에서 이어서 두 녹화를 함께 씁니다: `--base outputs/runs/v7_venue/model.pt --raw data/csi/venue_01_raw.bin,data/csi/venue_02_raw.bin --events outputs/live/venue_01_events.csv,outputs/live/venue_02_events.csv --name v8_venue` (나머지 인자는 v7과 같음).
- v6(11/04 같은 방 다른 날 적응, 배포 안 함): `--raw data/csi/csi_mesh6_live_20261104_194006.bin --events outputs/live/adapt_01_events.csv --name v6_adapt`.
- 같은 명령이라도 torch 버전, CPU, 스레드 수에 따라 가중치는 완전히 같게 나오지 않을 수 있습니다. 결과 수치는 각 폴더의 `result.json`, 학습 기록은 `outputs/live/v*_train.log`에 있습니다.

노트북은 전원을 연결하고 다른 무거운 작업을 동시에 돌리지 마세요. 모델 하나에 전원 연결 시 약 10분, 배터리로는 40분 이상 걸렸습니다.

## 구조

| 파일 | 역할 |
|---|---|
| `csipose/csi_format.py` | `.bin` 파서. 포맷은 녹화 파일에서 역분석한 것 |
| `csipose/features.py` | 30개 링크의 CSI를 20Hz 특징으로 변환 (오프라인과 실시간 공용) |
| `csipose/model.py` | 인과적 TCN, 파라미터 약 40만 개 |
| `csipose/realtime.py` | 스트리밍 추론 |
| `csipose/metrics.py` | 평가와 넘어짐 경보 기준 |
| `outputs/runs/v3_posture/model.pt` | 현재 기본 모델 (train 1~4로 학습, train 5로 에폭 선택) |

## 정답 데이터

- 비디오에서 추정한 값이며 사람이 직접 찍은 값이 아닙니다.
- YOLO(`outputs/pose_raw`)를 우선 쓰고, 신뢰도 있는 값이 없는 순간은 MediaPipe(`data/pose`)로 채웁니다. 좌표는 뒤집지 않습니다.
- 카메라가 세션 4, 5에서 옮겨져, 세션마다 변환 하나로 세션 1 화면에 맞췄습니다.
- CSI와 영상의 시간은 레이블 기준이며, 움직임 상관으로 0.12초 이내 일치를 확인했습니다.

## 알려진 한계

- 같은 방, 같은 날의 데이터입니다. 다른 사람이나 다른 방, 노드 배치를 옮긴 경우의 성능은 확인되지 않았습니다.
- 빈 방 데이터가 없습니다. 사람이 없을 때의 출력은 의미가 없습니다.
- 서있기 구간에서 믿을 만한 값이 없거나 꺾인 다리 정답(세션별 11~25%)은 곧은 다리 자세로 대체해 학습합니다. 그래서 서있을 때의 곧은 다리는 측정값이 아니라 학습된 가정이 일부 섞여 있습니다. 이 대체 값은 점수 계산에서 제외됩니다.
- 창 표시 모드(`--no-window` 없이 실행)는 추론이 느려져 초당 약 4회만 출력되고, 원인은 찾지 못했습니다. 시연은 `--save-video` 영상이 안정적입니다.
- 화면이 꺼지면 노트북이 대기 모드로 들어가 긴 작업이 느려지거나 멈춥니다. 긴 작업 중에는 `scripts/keep_awake.py`를 함께 실행하세요.
- UDP 입력은 같은 PC 안에서 녹화 파일을 보내는 시험만 했고, 실제 노드와 연결해 보지 않았습니다.
