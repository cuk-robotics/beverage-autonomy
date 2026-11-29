# 외부 로봇 실행기 연동 자료

기본 통합 파이프라인에는 이 패치가 필요하지 않습니다. `--backend external`로 별도의 로봇 저장소를 사용할 때 참고합니다.

- `smolvla-bimanual-manipulation.patch`: 외부 저장소의 작업 목록·home·통신 연결 패치. 2026-11-03 기준이며 `git apply --check`로 먼저 확인합니다.
- `home.example.json`: 외부 저장소 `configs/local/home.json`의 예시입니다. 기존 보정·관절 단위와 확인한 뒤 사용하며 기존 로컬 파일을 덮어쓰지 않습니다.

접속 방법과 이벤트 규격은 [음성/UI 안내](../../../docs/voice.md)를 따릅니다. 엔드 디텍터 구현과 그 전용 패치는 포함하지 않습니다.
