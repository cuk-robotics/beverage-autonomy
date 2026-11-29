# 음성 주문과 UI

기본 실행은 프로젝트 루트의 `python main.py voice phone`입니다. 서버 시작 시 config의 Hugging Face 모델 파일을 다운로드/캐시한 뒤 주문을 받습니다. 동일한 고정 revision은 캐시를 재사용하며, GPU 모델 로딩은 주문별 추론 프로세스에서 수행합니다. 로봇 없는 UI 확인은 `--dry-run`, 학습 모델·실제 장치 설정은 [추론 안내](inference.md)를 따릅니다.

## 음성 입력

`python -m pip install -e ".[voice]"`로 음성 의존성을 설치합니다. `faster-whisper`가 PC에서 녹음을 한국어로 전사합니다. 기본은 GPU `large-v3`를 시도하고 CPU `small`로 대체하며, `--stt-model small --stt-device cpu` 등으로 지정할 수 있습니다. 모델은 처음 사용할 때 캐시 준비가 필요합니다. 실패 시 서버는 실행되지만 음성 요청은 503으로 거절하고 팀 화면 버튼은 사용할 수 있습니다.

문장 전체를 이해하는 LLM 방식이 아니라 음료 키워드를 찾습니다. “말차”, “녹차”, “그린티”는 말차, “커피”, “아메리카노”는 커피로 연결합니다. 음료가 없거나 두 종류가 함께 잡히면 거절합니다. 부정문을 이해하지 못하므로 “말차 만들지 마” 같은 문장은 주문으로 인식할 수 있습니다. 작업 문장과 음료 키워드는 `apps/voice_control/beverage_voice/tasks.py`가 기준입니다.

## 접속과 토큰

기본 주소는 `127.0.0.1:8000`입니다. 시작할 때 서버가 화면별 토큰이 붙은 주소를 안내합니다. 앱 설정은 `apps/voice_control/.env`에서 읽으며 셸 환경 변수를 덮어쓰지 않습니다.

| 환경 변수 | 의미 |
| --- | --- |
| `BEVERAGE_DEMO_TOKEN` | 사용자 주문 화면 토큰 |
| `BEVERAGE_TEAM_TOKEN` | 수동 실행·중지·재개까지 가능한 팀 토큰 |
| `CUK_ROBOTICS_ROOT` | `--backend external`에서만 사용하는 외부 저장소 경로 |
| `CUK_ROBOTICS_PYTHON` | 자식 실행기용 Python을 별도로 지정할 때 사용 |

토큰을 비우면 실행마다 생성하며 두 토큰은 달라야 합니다. 토큰과 토큰이 붙은 주소는 공유·커밋하지 않습니다. 로그도 공개하지 않습니다.

같은 PC의 localhost는 브라우저 마이크를 사용할 수 있습니다. 폰에서는 HTTPS가 필요합니다. 로컬 서버에 Tailscale Serve를 연결하거나 설치된 cloudflared로 `--tunnel`을 사용할 수 있습니다. `--tunnel`은 인터넷에 페이지를 공개하고 토큰을 유일한 접근 제한으로 사용하므로 의도한 운영 상황에서만 켭니다. 토큰은 각각 12자 이상이어야 합니다.

## 화면과 운영 상태

| 화면 | 기능 |
| --- | --- |
| `/` | 마이크 주문, 현재 작업·진행률·대기·스냅 횟수·완료 표시 |
| `/team` | 커피/말차 주문, 작업 하나 수동 실행, 중지, 초기 자세, 주문 재개, 연동 검사 |
| `/log` | 인식된 말과 요청·주문 기록 |

상태는 `idle`(주문 가능), `loading`, `running`, `stopping`, `hold`입니다. 제조가 끝나면 완료를 표시하고 `hold`로 남습니다. 정리 후 팀 화면에서 주문 재개를 눌러야 다음 주문을 받습니다. 수동 작업은 남은 제조 목록을 버리고 해당 작업 하나로 전환합니다. 초기 자세 이동에는 `hardware.home_positions` 설정이 필요합니다.

기본 파이프라인은 정지 요청 시 새 액션을 중단하고 장치를 해제하며 자동 복귀하지 않습니다. 초기 자세 복귀 옵션은 정상 완료 뒤의 동작입니다. 시간 초과·중지·오류를 음료 제조 완료로 표시하지 않습니다.

실행 로그는 `artifacts/logs/voice.jsonl`에 생성합니다. 들은 말과 작업 종료 이유를 포함하며 Git에서 제외합니다. 이 기록은 실제 작업 성공을 사람이 판정한 기록과 구분해야 합니다.

## HTTP API

화면 URL은 `?token=...`, API는 `X-Token` 헤더를 사용합니다.

| 요청 | 권한 | 용도 |
| --- | --- | --- |
| `POST /speak` | 사용자 | 녹음 바이트를 전사하고 주문 |
| `POST /command` | 사용자 | `{"text":"말차 주세요"}` 형태의 텍스트 주문 |
| `GET /status` | 사용자 | 작업·진행률·스냅·마지막 결과 상태 |
| `POST /infer` | 팀 | `{"task":"water","duration_s":75}` 수동 작업 |
| `POST /stop` | 팀 | 현재 실행 중지 |
| `POST /home` | 팀 | 설정된 초기 자세로 이동 |
| `POST /resume` | 팀 | 완료 후 주문 재개 |
| `POST /check` | 팀 | 가중치·모터 없는 설정 검사 |
| `GET /debug` | 팀 | 설정·실행 명령·최근 이벤트·마지막 점검 |

녹음 요청 본문은 10MB 이내이며, 서버가 받은 뒤 25초 이상 지연된 주문은 실행하지 않습니다.

## 자식 실행기 이벤트

통합 backend는 `main.py rollout`에 `--tasks`로 문장 목록을 전달합니다. 액션과 현재 문장을 처리하는 곳은 `src/inference/`입니다. 자식 프로세스는 표준 출력에 `BEVERAGE {JSON}`을 한 줄씩 보냅니다.

- `ready`, `task_start`, `task_end`: 준비·작업 시작·종료.
- `progress`: `progress` 값은 0~1이며 UI에서 퍼센트로 표시.
- `transition_wait`: 기준 초과 후 유지할 `seconds`.
- `snap_start`, `snap_progress`, `snap_end`: 설정 진폭·총 횟수·현재 반복·종료.
- `done`: `reason`은 `complete`, `timeout`, `stop`, `error`. UI는 자식 종료와 장치 해제 이후 결과를 반영.

표준 입력의 `stop`은 중지, `task <초> <학습 작업 문장>`은 수동 작업 전환입니다. 부모 연결이 끊기면 자식은 중지 요청으로 처리합니다.

## 선택적인 외부 로봇 실행기

`--backend external --project-root <외부 저장소> --policy-path <정책> --dataset-root <데이터셋>`은 기존 `scripts/run_robot.py` 방식입니다. 관련 패치와 초기 자세 예시는 `apps/voice_control/robot_side/`에 있습니다. 패치는 2026-11-03 기준이므로 외부 저장소에서 `git apply --check`로 호환성을 확인합니다. 통합 backend에는 이 패치가 필요하지 않습니다.

외부 backend는 `task_list`(목록 하나를 한 프로세스로 전달)와 `single`(작업별 프로세스) 방식을 지원합니다. `--end-detector`는 외부 구현의 설정 경로이며 이 저장소는 종료 디텍터를 제공하지 않습니다. 외부 실행기의 복귀·시간 제한 동작은 해당 저장소 문서를 따릅니다.
