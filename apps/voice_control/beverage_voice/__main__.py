"""python -m beverage_voice phone|run [옵션]. 모드 뒤에 --help를 붙이면 옵션이 나온다."""
import sys

from .cli import main

# 출력을 파일이나 파이프로 받으면 코드 페이지에 없는 글자(영문 윈도우의 한글, 이모지)에서 print가 죽는다.
# 들은 말을 찍다가 주문 요청이 끊기지 않게, 못 찍는 글자는 \uXXXX로 바꿔 찍는다.
sys.stdout.reconfigure(errors="backslashreplace")
main()
