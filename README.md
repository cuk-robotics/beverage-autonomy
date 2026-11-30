# Beverage Autonomy

SO-101 양팔 음료 로봇의 데이터 관리·SmolVLA 학습·진행률 기반 추론·음성 주문 UI를 관리합니다. 기본 실행기는 이 저장소의 결합 모델을 직접 사용합니다.

## 실행 흐름

```text
폰 음성 / 팀 화면 주문
  → 커피 또는 말차 선택
  → 가루 붓기 → 물 붓기 → 머들러 넣기
  → 오른팔 손목 스냅 → 머들러 꺼내기
  → UI에 "음료 제조 완료"

각 모델 작업:
실시간 관절값 + 카메라 영상 + 현재 작업 문장
  → 결합 SmolVLA 모델
  ├─ 액션: 역정규화 → LeRobot → 양팔 모터
  └─ 진행률: UI 표시 → 기준 초과 청크 실행·재확인 / 최대 5초 → 다음 작업
```

진행률은 액션 청크 생성 때 함께 예측합니다. **95%를 처음 초과한 청크를 실행**하고 다음 청크 예측도 기준을 초과하면 전환합니다. 미달이면 계속 실행·재확인하되 최초 초과 후 **최대 5초**에 전환합니다. 머들러 넣기 뒤에는 오른팔 `wrist_roll`을 스냅 시작 시 각도에서 **+10° → −10° → 기준각**으로 **5회** 왕복한 다음 꺼내기를 수행합니다. 마지막 작업도 같은 완료 조건을 확인한 뒤 장치를 해제하고 완료 상태를 표시합니다.

## 폴더 구성

```text
main.py                         모든 명령의 진입점
pyproject.toml                  패키지·의존성·음성 옵션 설치 설정
src/
  common/                       경로·체크포인트·공통 모델 로딩
  data/                         다운로드·병합·검증·영상 로더
  smolvla/                      액션 정책 학습
  head/                         진행률 헤드 학습·평가·시각화
  inference/                    모델/로봇 어댑터·작업 전환·손목 스냅
apps/voice_control/
  beverage_voice/               음성 인식·주문 서버·자식 실행기·웹 UI
  robot_side/                   선택적인 외부 로봇 실행기 연동 자료
  .env.example                  화면 토큰·외부 실행기 설정 예시
plugins/
  lerobot_policy_smolvla_progress/  공식 LeRobot용 결합 정책 플러그인
configs/
  data/                         데이터셋 링크
  smolvla/                      액션 모델과 학습 설정
  head/                         진행률 학습·평가·시각화 설정
  inference/                    파이프라인 설정과 실제 장치 설정 예시
docs/
  inference.md                  모델·로봇 실행과 전체 설정 상세
  voice.md                      화면·음성·접속·HTTP/이벤트 규격
datasets/                       로컬 데이터셋과 catalog, Git 제외
artifacts/
  checkpoints/                  학습·결합 시 생성되는 모델과 메타데이터, Git 제외
  logs/                         실행 시 생성되는 음성/작업 기록, Git 제외
  results/                      평가·시각화 실행 시 생성되는 결과, Git 제외
```

별도 테스트 코드·재생 결과·평가 JSON·시각화 그래프와 영상·임시 미리보기 파일은 삭제했습니다. `artifacts/results/`는 현재 없으며 평가·시각화를 실행할 때 다시 생성됩니다. `head-test`와 `head-visualize`는 학습 모델을 평가하는 실행 기능입니다. `--dry-run`은 장치 없이 UI 흐름을 확인하는 실행 옵션이며 `src/inference/simulation.py`를 사용합니다.

## 설치

Python **3.12 이상**과 공식 LeRobot **0.6.1**을 사용합니다. Windows PowerShell에서 프로젝트 루트 기준으로 실행합니다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[voice]"
```

학습·추론만 사용할 때는 `python -m pip install -e .`로 설치합니다. `voice` 옵션은 로컬 음성 인식용 `faster-whisper`를 추가합니다. 의존성은 `pyproject.toml` 한 곳에서 관리하며, LeRobot 정책 자동 발견을 위해 프로젝트를 설치해야 합니다. CUDA 사용에는 해당 PC에 맞는 PyTorch·드라이버 환경이 필요합니다.

## 먼저 UI 확인

```powershell
python main.py voice phone --dry-run
```

이 모드는 실제 모터·카메라·학습 가중치를 사용하지 않습니다. 서버가 안내하는 사용자 화면(`/`)과 팀 화면(`/team`)을 같은 PC 브라우저에서 열고, 팀 화면의 커피·말차 버튼으로 작업 전환·스냅·완료 상태를 확인할 수 있습니다. 마이크 주문은 음성 패키지와 Whisper 모델이 준비되어야 합니다. 시뮬레이션 성공은 실제 모델 성능이나 로봇 동작 성공을 의미하지 않습니다.

화면 토큰은 `apps/voice_control/.env.example`을 참고해 앱의 `.env` 또는 환경 변수로 지정합니다. 비워두면 실행마다 생성합니다. 폰 접속과 HTTPS, 화면 권한, 음성 설정은 [음성/UI 안내](docs/voice.md)를 따릅니다.

## 실제 로봇 준비와 실행

1. `configs/inference/hardware.example.json`을 `configs/local/hardware.json`으로 복사합니다. 기존 로컬 설정은 보존합니다.
2. 실제 양팔 포트, 로봇 ID, 카메라 번호·해상도, 보정 폴더를 설정합니다. 보정 파일은 `<id>_left.json`, `<id>_right.json`입니다.
3. 학습 때의 관절 순서·각도 단위·카메라 이름과 배치를 확인합니다. 독립적인 초기 자세 이동을 사용할 때만 `home_positions`에 12개 관절 목표값을 설정합니다.
4. 아래 설정 검사 후 실제 운영 서버를 실행합니다.

```powershell
# 설정·파일·모델 입력 계약 검사만 수행: 모터와 가중치를 열지 않음
python main.py voice run --task water --validate-only

# 실제 주문 서버: 주문을 받으면 모델을 로드하고 로봇에 연결
python main.py voice phone
```

추론에는 **학습 데이터셋이 필요하지 않습니다.** 결합 모델, 실행 환경, 해당 로봇의 보정 파일과 장치 설정을 사용합니다. 입력은 실시간 관절값과 카메라 영상입니다. 결합 모델은 config의 Hugging Face 주소에서 처음 한 번 다운로드하며, 서버가 주문을 받기 전에 모델 파일을 준비합니다. 이후 고정 revision의 파일이 캐시에 있으면 네트워크 조회 없이 재사용합니다. 토크나이저·VLM 설정도 최초 사용 시 캐시가 필요합니다.

### 주요 설정

`configs/inference/pipeline.json`에서 변경합니다. 상대경로는 프로젝트 루트 기준입니다.

| 항목 | 기본값 | 의미 |
| --- | --- | --- |
| `model.source` | 아래 Hugging Face 모델 URL | 결합 모델 주소 또는 로컬 모델 폴더 |
| `model.revision` | `89704fd6e90949b1272625eabeaf2cb8430226e7` | 재현을 위한 고정 commit |
| `model.cache_dir` | `.cache/huggingface/hub` | 다운로드 캐시 위치 |
| `model.local_files_only` | `false` | `true`이면 다운로드 없이 캐시만 사용 |
| `hardware_config` | `configs/local/hardware.json` | 실제 장치·보정 설정 |
| `device`, `fps` | `cuda`, `30` | 추론 장치·목표 제어 주기 |
| `completion.progress_threshold` | `0.95` | 완료 판단 기준, 0~1 |
| `completion.grace_seconds` | `5.0` | 최초 기준 초과 후 전환까지 최대 시간 |
| `inference.actions_per_chunk` | `50` | 결과 청크당 사용하는 액션 수 |
| `inference.chunk_size_threshold` | `0.5` | 큐의 남은 비율이 이 값 이하이면 다음 청크를 계산 |
| `inference.aggregate_fn_name` | `weighted_average` | 같은 실행 스텝의 기존 액션 30%·새 액션 70% 병합 |
| `inference.new_action_weight` | `0.7` | 가중 병합에서 새 액션 비중. 기존 비중은 `1 - 값` |
| `completion.task_timeout_seconds` | `100.0` | 일반 주문의 모델 작업별 제한 시간 |
| `snap.joints` | `right_wrist_roll.pos` | 손목 스냅 관절 |
| `snap.angle_degrees`, `snap.repetitions` | `10.0`, `5` | 기준각 대비 ±각도와 왕복 횟수 |
| `return_to_initial_position` | `false` | 정상 완료 후 시작 자세 복귀 여부 |

시간 상한에 도달하면 다음 작업으로 넘어가지 않고 중단합니다. 팀 화면의 수동 작업 시간 입력은 해당 수동 작업에 적용되며, 비워두면 가루 100초·물 75초·머들러 각 90초입니다. `--duration-s`로 실행 시간을 명시적으로 재정의할 수도 있습니다. 세부 스냅 이동 시간·도달 오차·장치 제한은 [추론 안내](docs/inference.md)에 있습니다.

액션 청크 생성과 진행률 예측은 같은 시점에 수행합니다. 처음 95%를 초과한 청크를 실행한 뒤 다음 청크 예측도 95%를 초과하면 해당 새 청크는 보내지 않고 전환합니다. 미달이면 청크를 실행하며 재확인하고, 최초 초과 후 5초가 지나면 전환합니다. 기존 2초 자세 유지는 없습니다. 머들러 넣기 종료 후에는 손목 스냅을 수행하고 꺼내기로 넘어갑니다. 실행 설정은 `pipeline.json` 하나로 통합했습니다.

추론은 단일 백그라운드 작업자에서 실행합니다. 기본 50스텝 중 25스텝이 남으면 최신 관측으로 다음 청크와 진행률을 함께 계산합니다. 결과에 관측 시점의 실행 스텝을 연결하여 이미 지난 액션은 버리고, 같은 미래 스텝끼리 가중 병합합니다. 95% 최초 초과 전에는 결과 도착 시 병합하며, 초과 후에는 해당 청크의 남은 실행 구간을 끝낸 뒤 재확인합니다. 첫 추론이나 다음 청크가 늦어지는 동안에는 목표 자세를 유지하며 중지·시간 제한을 계속 확인합니다. 작업 전환 시 이전 청크와 미리 계산한 결과는 폐기합니다.

## 데이터 관리와 학습

```powershell
python main.py datasets --links-file configs/data/dataset_links.json
python main.py datasets --list
python main.py datasets --verify
python main.py smolvla-train --prepare-data
python main.py smolvla-train
python main.py head-train
python main.py head-test --checkpoint best
python main.py head-visualize --checkpoint best
```

데이터 수집은 별도 수집 환경에서 수행합니다. 여기서는 공식 LeRobot v3 데이터의 다운로드·병합·검증과 학습을 관리합니다. 데이터셋 링크는 `configs/data/`, 학습 설정은 `configs/smolvla/`와 `configs/head/`에 있습니다. 평가에는 실행 당시 저장한 revision과 분할의 데이터가 필요합니다. 같은 원본 시연이 원본·병합본·변형본에 중복 포함되지 않도록 분할 출처를 확인해야 합니다.

```powershell
python main.py combine-models --smolvla artifacts/checkpoints/smolvla/YOUR_RUN --head-run artifacts/checkpoints/head/YOUR_RUN --output artifacts/checkpoints/combined/NEW_MODEL
```

결합 출력은 비어 있는 새 경로여야 합니다. 결합 모델은 SmolVLA와 진행률 헤드를 하나의 `model.safetensors`에 저장하고 공식 LeRobot 정책·전후처리 형식으로 사용합니다.

## Hugging Face 모델과 캐시

추론 모델은 [2chan/beverage-smolvla-progress-20261129-best](https://huggingface.co/2chan/beverage-smolvla-progress-20261129-best)입니다. 주소·revision·캐시 위치는 `configs/inference/pipeline.json`의 `model` 항목에서 관리합니다. 기존에 Git으로 배포하던 체크포인트는 제거했으며, 현재 브랜치를 클론한 뒤 모델을 받기 위해 Git LFS를 사용할 필요가 없습니다.

```powershell
# 로봇 설정이나 연결 없이 모델 파일만 미리 다운로드
python main.py prepare-model

# 실제 서버도 주문을 받기 전에 같은 준비 단계를 자동 실행
python main.py voice phone
```

`--validate-only`는 모델의 `config.json`만 다운로드하거나 읽고, 가중치는 다운로드하거나 메모리에 로드하지 않습니다. `--dry-run`은 Hugging Face 모델 없이 시뮬레이션합니다. 네트워크를 끊고 운영하려면 모델과 VLM/토크나이저 캐시를 먼저 준비한 뒤 `model.local_files_only`를 `true`로 설정합니다. 캐시가 불완전하면 중단합니다.

파일 캐시와 GPU 메모리는 별개입니다. 현재 구조는 **주문마다 추론 프로세스를 시작하므로 모델의 GPU 로딩 시간은 남아 있습니다.** 같은 revision을 매번 다시 다운로드하지는 않습니다. 프로세스 종료 시 모델 메모리는 해제되고 디스크 캐시는 유지됩니다.

진행률 헤드 재학습의 기본 액션 모델도 `configs/head/train.json`에서 Hugging Face 주소로 관리합니다. 직접 학습·결합한 새 모델은 `artifacts/checkpoints/`에 생성하며 Git에서는 제외합니다. 데이터·다운로드 캐시·보정·토큰·실행 로그도 Git에서 제외합니다.

## 점검 상태와 남은 확인

- 모듈 연동 점검에서 초기 자세 버튼의 정지 후 복귀 누락, 완료 콜백과 새 주문의 상태 경합, 서버 예외 종료 시 소켓 정리 누락을 수정했습니다. `phone --validate-only`는 서버를 띄우지 않고 검사 후 종료합니다.
- 새 설치에 필요한 SO-101 Feetech SDK를 의존성에 포함했습니다. 관절 순서·RGB 영상·해상도·목표 관절 제한을 검사하고, 일부 장치 해제에서 오류가 나도 나머지 장치 정리를 시도합니다.
- 실제 Hugging Face 모델의 기본 추론 어댑터와 결합 모델 로더 출력이 일치하고, 로컬 데이터셋 8개의 입력·작업 문장 계약과 호환되는 것을 확인했습니다. HTTP 주문·권한·중복 주문 거절·중지·초기 자세·완료 상태 전달은 가상 로봇으로 확인했습니다.
- 경로·로그·의존성 정리 후 학습·정책·데이터·주문 서버 검사 **127개가 통과**했습니다. 이후 요청에 따라 테스트 코드와 결과 파일은 삭제했습니다. 현재 제공하는 장치 없는 점검은 `--validate-only`, `--check`, `--dry-run`입니다.
- 기존 검증에서 실제 결합 모델의 액션 12개와 진행률 출력을 저장 관측으로 확인했습니다. 현재 전환 규칙은 장치 없이 청크 재확인·5초 제한·스냅 5회·작업 전환을 검사했으며 실물 재검증이 필요합니다.
- **95% 완료 기준은 실물 성공을 보장하지 않습니다.** 완료된 시연도 예측이 95%에 못 미치거나, 기록상 약 91% 시점에 이미 95%를 넘는 사례가 있었습니다. 진행률은 프레임 위치 기반 학습값이므로 작업 완료를 직접 측정한 값이 아닙니다.
- 실제 마이크·소음 환경·브라우저 표시와 실물 모터 동작은 현장에서 확인해야 합니다. 현재 기본 설정은 학습 데이터와 같은 30 Hz이며, 실제 제어 속도와 청크 연결 동작은 실물에서 확인해야 합니다.
- 현재 PC의 음성 패키지 설치 상태와 실제 장치 정보는 자동으로 완성하지 않았습니다. 설정 검사 실패를 해결한 뒤 사람이 실제 구동을 진행합니다. 소프트웨어 중지는 비상정지가 아닙니다.
