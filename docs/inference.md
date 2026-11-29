# 음성 주문과 진행률 기반 추론

음성 앱의 기본 backend는 `pipeline`입니다. 주문을 학습 데이터의 작업 문장 목록으로 바꾸고, 이 저장소의 결합 SmolVLA·진행률 모델로 실행합니다. 로봇의 관측·관절 명령·보정과 모델 전후처리는 설치된 LeRobot을 사용합니다.

```text
음성 주문 → 음료 선택 → 가루 / 물 / 머들러 넣기 / 머들러 꺼내기
                        ↓ 현재 작업 문장 + 관측
                    결합 학습 모델
                   ↙             ↘
         역정규화한 액션 → 로봇   진행률 → 웹 UI
                                  ↓ 95% 초과
                             현재 자세 유지 2초
                                  ↓
              일반 작업: 다음 문장 / 머들러 넣기: 손목 스냅
                                  ↓
                           머들러 꺼내기 완료
                                  ↓
                         UI: 음료 제조 완료
```

## 설정

[configs/inference/pipeline.json](../configs/inference/pipeline.json)을 수정합니다. 상대경로는 프로젝트 루트 기준입니다.

| 항목 | 기본값 | 의미 |
| --- | --- | --- |
| `model.source` | `https://huggingface.co/2chan/beverage-smolvla-progress-20261129-best` | 결합 정책 URL 또는 로컬 모델 폴더 |
| `model.revision` | `89704fd6e90949b1272625eabeaf2cb8430226e7` | 다운로드할 모델의 고정 commit |
| `model.cache_dir` | `.cache/huggingface/hub` | 로컬 다운로드 캐시 |
| `model.local_files_only` | `false` | `true`이면 미리 받은 캐시만 사용 |
| `hardware_config` | `configs/local/hardware.json` | 실제 장치 설정 |
| `device`, `fps` | `cuda`, `10` | 모델 장치와 목표 제어 주기 |
| `progress_threshold` | `0.95` | 진행률이 이 값을 **초과**할 때 완료 처리 |
| `progress_interval_steps` | `1` | 진행률을 다시 계산할 제어 틱 간격. 행동 대기열을 새로 채울 때도 계산 |
| `retrieve_completion_steps` | `0` | 머들러 회수에서 진행률 기준을 처음 넘은 뒤 추가로 보낼 정책 행동 수 |
| `transition_wait_seconds` | `2.0` | 완료 감지 뒤 현재 자세를 유지하는 시간 |
| `task_timeout_seconds` | `150.0` | 작업별 모델 추론 제한 시간. 초과하면 전체 작업을 중단 |
| `snap.joints` | `["right_wrist_roll.pos"]` | 오른팔 손목 회전 관절 |
| `snap.angle_degrees` | `10.0` | 스냅 시작 시 실제 각도를 기준으로 한 ±각도 |
| `snap.repetitions` | `5` | 기준각 → +각도 → −각도 → 기준각 왕복 횟수 |
| `snap.move_seconds` | `0.3` | 각 목표각으로 이동하는 보간 시간 |
| `snap.pause_seconds` | `0.1` | 각 목표각 도착 뒤 유지 시간 |
| `snap.tolerance_degrees` | `2.0` | 실제 관절값의 목표 도착 허용 오차 |
| `snap.settle_timeout_seconds` | `3.0` | 보간 뒤 목표에 도달하기까지 추가 제한 시간 |
| `return_to_initial_position` | `false` | 정상 완료 후 실행 시작 자세로 복귀 여부 |

진행률 기준은 한 번 넘으면 확정합니다. 2초 동안 계속 기준을 넘어야 한다는 조건은 없습니다. 대기 중에는 모델 액션을 보내지 않고 실제 측정한 현재 자세를 유지합니다. 마지막 꺼내기 작업에도 같은 완료 기준과 대기를 적용한 뒤 완료를 표시합니다. `retrieve_completion_steps`를 지정하면 회수 단계에서 기준을 넘은 뒤 그 횟수만큼 정책 행동을 더 보내고 자세를 유지합니다. 추가 행동에도 동일한 작업 상한과 중지 요청을 적용합니다.

진행률 계산 사이의 틱에는 대기열의 행동을 순서대로 실행하고 마지막으로 계산한 진행률을 표시합니다. 간격을 늘리면 다음 계산 시점까지 완료 확인이 지연될 수 있습니다.

스냅은 작업 목록에서 머들러 넣기 바로 다음이 꺼내기일 때 그 사이에 삽입합니다. 기준각은 스냅 시작 때 한 번 측정하며 누적 가산하지 않습니다. 다른 관절은 그 시점의 자세를 유지합니다. 각 목표의 도착 여부는 움직이도록 지정한 손목 관절의 실측값으로 판단합니다. 손목이 시간 안에 도착하지 않으면 회수로 넘어가기 전에 중단하고 반복 번호·목표값·실측값을 기록합니다. 꺼내기 작업을 시작할 때 모델의 액션 큐와 전후처리 상태를 초기화합니다.

중지·수동 작업 전환은 추론, 대기, 스냅 중에도 처리합니다. 시간 초과·잘못된 진행률·목표 도달 실패는 완료로 표시하지 않습니다. 소프트웨어 중지는 비상정지가 아닙니다. 중지 시 새 액션을 중단하고 장치를 해제하며, 기본 설정에서는 자동 복귀를 수행하지 않습니다.

## 실제 장치 준비

`configs/inference/hardware.example.json`을 `configs/local/hardware.json`으로 복사한 뒤 실제 포트·카메라·로봇 ID·보정 위치를 설정합니다. 예시 포트와 카메라 번호는 실제 장치 정보가 아닙니다. 기존 로컬 파일은 보존합니다.

`joint_names`는 학습 데이터의 state/action 순서와 같아야 합니다. `use_degrees`는 `true`여야 하며, 현재 결합 모델은 양팔 12개 관절과 `left_wrist`, `right_wrist`, `top` 카메라를 사용합니다. `max_relative_target`은 LeRobot의 틱당 목표 변화 제한입니다. 실제 장치에 맞는 `joint_limits`를 지정하면 모델 액션과 스냅 진폭을 검사합니다. `max_relative_target`에는 양팔 공통 숫자 또는 `left`와 `right`별 6개 모터 이름과 제한값을 담은 객체를 지정할 수 있습니다.

관절 배열은 예시의 왼팔 6개 → 오른팔 6개 순서를 그대로 사용합니다. 이름 집합이 같아도 순서가 바뀌면 거절합니다. 카메라는 RGB 출력이어야 하고, 설정된 해상도는 모델 입력 해상도와 일치해야 합니다. 초기 자세 목표가 설정된 관절 제한을 벗어나면 이동 전에 거절합니다.

서버는 주문을 받기 전에 Hugging Face 모델 파일을 준비합니다. 고정 revision이 모두 캐시되어 있으면 네트워크 확인 없이 재사용하며, config만 있는 불완전한 캐시는 전체 모델로 취급하지 않습니다. `python main.py prepare-model`로 로봇 없이 파일을 먼저 받을 수 있습니다. 주문별 자식 프로세스가 모델을 GPU에 로드하는 시간은 별도로 발생합니다.

보정 폴더에는 `<id>_left.json`, `<id>_right.json`이 필요합니다. 실행기는 대화형 보정을 시작하지 않으며 저장 보정과 모터 보정이 다르면 중단합니다. 독립적인 초기 자세 이동 버튼을 사용하려면 `home_positions`에 12개 관절의 목표값을 설정합니다.

## 실행

프로젝트 루트에서 실행합니다.

```powershell
# 로봇·가중치 없이 주문/상태/스냅/완료 흐름 확인
python main.py voice phone --dry-run

# 실제 설정 검사. 필요 시 config.json만 다운로드하며 가중치·모터는 열지 않음
python main.py voice run --task water --validate-only

# 모델 파일 준비 후 음성 주문 서버 시작 (실제 장치 연결은 주문 수신 후 수행)
python main.py voice phone

# 다른 파이프라인 설정 사용
python main.py voice phone --pipeline-config configs/inference/pipeline.json
```

음성 인식은 선택 의존성 `faster-whisper`가 필요합니다. 토큰과 음성 인식 설정은 [음성/UI 안내](voice.md)를 따릅니다. 시뮬레이션의 진행률과 액션은 가짜 값이며 실제 모델의 성능 검증을 의미하지 않습니다.

이전 외부 실행 방식은 `--backend external`을 명시하면 사용할 수 있습니다. 외부 backend의 `--end-detector`와 작업 시간 설정은 통합 파이프라인과 별개입니다. 통합 backend에서 사용하지 않는 외부 장치 옵션 대신 `pipeline.json`과 `hardware.json`을 수정합니다.

## 검증용 롤아웃 재현

공유 설정 [pipeline-rollout.json](../configs/inference/pipeline-rollout.json)은 모델 리비전을 고정하고 CUDA, 목표 30Hz, 진행률 계산 10틱, 95% 초과 후 2초 대기, 작업당 100초를 적용합니다. 머들러 회수는 완료 기준 이후 정책 행동 30회를 이어갑니다. 실물에서 검증한 범위는 머들러 삽입·젓기·회수입니다.

Windows에서 확인한 구성은 Python 3.12.14, LeRobot 0.6.1, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, Transformers 5.5.4, faster-whisper 1.2.1입니다. [설치 절차](../README.md#설치)를 따라 CUDA를 사용할 수 있는 환경에 프로젝트와 음성 옵션을 설치합니다.

[장치 설정 예시](../configs/inference/hardware-rollout.example.json)를 `configs/local/hardware-rollout.json`으로 복사합니다. 예시의 ID·포트·카메라 번호는 실제 장치에 맞추고, 해당 팔로워의 기존 보정 파일을 `configs/local/calibration/`에 둡니다. 팔·관절별 목표 차이 제한은 검증 장치에서 사용한 값입니다. 장치나 설치 조건이 달라지면 해당 장치의 값을 확인합니다.

첫 모델 준비는 Hugging Face에 접속할 수 있는 터미널에서 실행합니다. 모델은 해당 저장소의 `.cache/huggingface/hub/`에 저장됩니다.

```powershell
python main.py prepare-model --config configs/inference/pipeline-rollout.json
python main.py voice phone --pipeline-config configs/inference/pipeline-rollout.json --validate-only
```

머들러만 실물에서 확인하려면 주문 서버를 종료하고 빈 컵과 홀더의 머들러를 준비합니다. 아래 PowerShell 명령은 삽입·젓기 5회·회수를 실행합니다.

```powershell
$runMuddler = "import json,runpy,sys; from beverage_voice.tasks import MUDDLER_TASKS as t; sys.argv=['main.py','rollout','--config','configs/inference/pipeline-rollout.json','--tasks',json.dumps([t['insert'],t['retrieve']])]+sys.argv[1:]; runpy.run_path('main.py',run_name='__main__')"
python -c $runMuddler
```

폰 주문은 아래 명령으로 시작합니다. HTTPS 접속은 [음성 주문 안내](voice.md)를 참고합니다.

```powershell
python main.py voice phone --pipeline-config configs/inference/pipeline-rollout.json --tunnel --stt-model small --stt-device cpu
```

### 다른 Windows PC에서 실행 준비

같은 SO-101 팔로워 두 대를 옮겨 쓰는 경우, 보정은 기존 파일을 사용하고 COM 포트와 카메라 번호는 연결할 PC에서 다시 확인합니다. 다른 로봇을 쓰는 경우에는 위 장치 설정 예시와 해당 로봇의 보정 파일을 사용합니다.

#### 기존 PC에서 장치 묶음 내보내기

같은 로봇의 보정이나 장치 설정을 갱신할 때는 기존 PC의 프로젝트 루트에서 아래 명령으로 ZIP을 만듭니다. 같은 위치에 예전 ZIP이 있다면 다른 이름으로 옮긴 뒤 실행합니다.

```powershell
.\.venv\Scripts\python.exe main.py rollout-device export --bundle .cache/rollout-device.zip
```

ZIP에는 로컬 장치 설정, 양팔 보정 파일, 검사용 SHA-256이 들어 있습니다.

#### 새 PC에서 Python 환경 준비

Windows x64에 NVIDIA GPU 드라이버와 Python 3.12를 준비합니다. PowerShell에서 아래 명령으로 PR 브랜치를 받습니다.

```powershell
git clone --branch codex/rollout-stabilization https://github.com/cuk-robotics/beverage-autonomy.git
Set-Location beverage-autonomy
```

CUDA 12.8 빌드는 기존 검증 환경과 일치합니다. [PyTorch CUDA 12.8 wheel 목록](https://download.pytorch.org/whl/cu128/torch/)

```powershell
py -3.12 -m venv .venv
$python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
& $python -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.11.0+cu128" "torchvision==0.26.0+cu128"
& $python -m pip install -e ".[voice]" "transformers==5.5.4" "huggingface-hub==1.33.0" "faster-whisper==1.2.1"
& $python -m pip check
& $python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

`py` 런처가 Python 3.12를 찾지 못하면 설치한 Python 3.12의 `python.exe` 전체 경로를 직접 호출해 가상환경을 만듭니다.

#### 장치 묶음 내려받기

권한을 받은 Google 계정으로 로그인해 ZIP을 내려받습니다. [양팔 보정 및 장치 설정 ZIP 다운로드](https://drive.google.com/file/d/1tIQ0vnWyEFTn-6n0tPSp03Vi85lFbbo2/view?usp=sharing)

새 PC의 저장소 루트에 `.cache` 폴더를 만들고 내려받은 파일을 `.cache/rollout-device.zip`으로 저장합니다. 압축을 풀지 않은 상태로 아래 가져오기 명령에 사용합니다.

#### 포트와 카메라 확인 후 설정 가져오기

팔로워 USB 연결을 하나씩 확인해 왼팔과 오른팔의 포트를 구분합니다.

```powershell
& $python -m serial.tools.list_ports -v
```

OBS 가상 카메라를 시작합니다. 아래 코드가 저장한 사진으로 왼손목·오른손목·탑뷰 번호를 확인합니다. 검증용 설정과 같은 DirectShow 백엔드를 사용하며, 필요하면 `range(10)`의 범위를 늘립니다.

```powershell
@'
from pathlib import Path
import cv2

output = Path('.cache/rollout-camera-preview')
output.mkdir(parents=True, exist_ok=True)
for index in range(10):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        if camera.isOpened():
            ok, frame = camera.read()
            if ok:
                path = output / f'camera-{index}.jpg'
                cv2.imwrite(str(path), frame)
                print(path)
    finally:
        camera.release()
'@ | & $python -
```

아래 포트와 번호는 예시입니다. 새 PC에서 확인한 값을 대입합니다.

```powershell
& $python main.py rollout-device import --bundle .cache/rollout-device.zip --left-port COM3 --right-port COM4 --left-wrist 0 --right-wrist 1 --top 2
& $python main.py prepare-model --config configs/inference/pipeline-rollout.json
& $python main.py voice phone --pipeline-config configs/inference/pipeline-rollout.json --validate-only
```

가져오기는 보정·설정의 체크섬을 확인하고, 기존 로컬 파일과 내용이 다르면 중단합니다. 처음 모델을 내려받고 음성 모델을 시작할 때는 Hugging Face에 접속할 수 있어야 합니다. 장치 없이 주문 흐름을 먼저 확인할 수 있습니다.

```powershell
& $python main.py voice phone --dry-run --stt-model small --stt-device cpu
```

폰 접속을 준비하려면 [음성 주문 안내](voice.md)에 따라 `cloudflared`를 설치합니다. 시뮬레이션 서버를 종료한 뒤 아래 명령으로 실제 장치에 연결할 주문 서버를 시작합니다.

```powershell
& $python main.py voice phone --pipeline-config configs/inference/pipeline-rollout.json --tunnel --stt-model small --stt-device cpu
```

## 구성과 이벤트

대화형 터미널은 현재 진행률과 관절 목표 제한 횟수·최근 값을 두 줄에 갱신합니다. 작업 종료 시 두 줄의 최종 값을 남깁니다. 출력이 파일이나 파이프로 이어질 때는 일반 로그와 JSON 이벤트를 줄 단위로 출력합니다.

- `src/inference/controller.py`: 작업 전환·대기·스냅 제어, 장치와 무관한 상태 흐름.
- `src/inference/adapters.py`: 결합 모델 전후처리, 관측과 액션 매핑, 공식 LeRobot 연결.
- `src/inference/runtime.py`: 작업 목록과 표준 입력 명령을 받는 자식 프로세스.
- `src/inference/simulation.py`: 로봇/모델 없는 시뮬레이션.

자식은 `BEVERAGE {JSON}` 형태로 `ready`, `task_start`, `progress`, `transition_wait`, `snap_start`, `snap_progress`, `snap_end`, `task_end`, `done`을 전달합니다. `progress`는 0~1입니다. UI는 진행률을 퍼센트로 표시하고 스냅 중에는 현재 반복 횟수를 표시합니다. 작업이 모두 끝나고 장치 해제까지 완료된 뒤에만 `done.reason=complete`로 음료 제조 완료를 표시합니다.
