"""전사. 폰이 보낸 녹음을 이 PC의 Whisper(faster-whisper)로 받아 적는다.

키도 인터넷도 필요 없다. `pip install faster-whisper`가 필요하고 모델은 처음 한 번 내려받는다. 패키지는
load_local에서 늦게 import해서, 없어도 서버는 뜨고 음성만 꺼진다.
"""
import glob
import io
import os
import sys
import threading

# 차례로 해 보는 (장치, 연산 형식, 모델을 안 골랐을 때 쓸 모델). GPU가 없거나 안 돌면 CPU로 내려간다.
# CPU에서 large-v3는 문장 하나에 6초(Ryzen 5 7500F), small은 1.3초였다. 느린 PC에서도 화면이 기다리는 동안 끝나게 small을 쓴다.
LOCAL_TRIES = (("cuda", "default", "large-v3"), ("cpu", "int8", "small"))
_local = None  # load_local이 올려 둔 WhisperModel
_local_lock = threading.Lock()  # 모델 하나를 요청 여럿이 같이 쓰지 않게 한다


class TranscribeError(Exception):
    """전사 실패. code는 화면 안내용 짧은 분류, 메시지는 원인 원문."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def load_local(model=None, device=None):
    """서버 시작 때 한 번. 모델을 올리고 실제로 한 번 돌려 본다. (모델 이름, 장치)를 돌려준다. 안 되면 TranscribeError.

    GPU는 CUDA 라이브러리가 없어도 올리기까지는 되고 첫 전사에서 죽는다. 그래서 여기서 돌려 보고, 안 되면
    CPU로 내려간다. model과 device를 주면 그것만 쓴다(--stt-model, --stt-device).
    """
    global _local
    try:  # 없어도 서버는 뜨게 여기서 부른다
        import ctranslate2
        import numpy
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise TranscribeError("voice_off", f"faster-whisper is missing ({error}): pip install faster-whisper") from None
    # pip로 깐 nvidia-cublas-cu12, nvidia-cudnn-cu12의 DLL은 PATH에 없어서 Windows에서 GPU 전사가 못 찾는다
    for site in sys.path:
        for folder in glob.glob(os.path.join(site, "nvidia", "*", "bin")):
            os.environ["PATH"] = folder + os.pathsep + os.environ["PATH"]
    errors = []
    for name, compute_type, default in LOCAL_TRIES:
        if device not in (None, name) or (name == "cuda" and not ctranslate2.get_cuda_device_count()):
            continue
        try:
            try:  # 받아 둔 모델은 허브에 묻지 않고 쓴다. 인터넷이 없는 곳에서는 묻는 데만 20초가 걸린다
                loaded = WhisperModel(model or default, device=name, compute_type=compute_type, local_files_only=True)
            except Exception:  # 아직 받은 적이 없다. 내려받는다
                loaded = WhisperModel(model or default, device=name, compute_type=compute_type)
            list(loaded.transcribe(numpy.zeros(16000, "float32"), language="ko")[0])  # 1초짜리 빈 소리. 게으른 생성기라 list로 돌린다
        except Exception as error:
            errors.append(f"{name}: {error}")
            continue
        _local = loaded
        return model or default, name
    raise TranscribeError("voice_off", "speech model did not load: " + ("; ".join(errors) or f"no {device} device"))


def transcribe(audio, prompt=""):
    """녹음 하나를 load_local이 올려 둔 모델로 받아 적는다. 실패하면 TranscribeError.

    prompt는 모델에게 미리 알려 주는 낱말이다. 음료 이름을 주면 비슷한 소리를 그 표기로 적는 쪽으로 기운다.
    vad_filter가 말소리 없는 구간을 버린다. 빈 녹음에서 prompt를 따라 적는 일이 없고 빈 문자열이 나온다.
    녹음 형식(안드로이드 크롬 webm, iOS 사파리 mp4)은 decode_audio가 내용을 보고 알아낸다.
    """
    if _local is None:
        raise TranscribeError("voice_off", "speech model is not loaded")
    from faster_whisper import decode_audio
    try:  # 못 읽는 녹음(빈 본문, 너무 짧게 누름)은 전사 장애가 아니라 녹음 문제다
        samples = decode_audio(io.BytesIO(audio))
    except Exception as error:
        raise TranscribeError("bad_audio", f"cannot read the recording: {error}") from None
    try:
        with _local_lock:
            segments, _ = _local.transcribe(samples, language="ko", initial_prompt=prompt or None, vad_filter=True)
            return "".join(segment.text for segment in segments).strip()
    except Exception as error:
        raise TranscribeError("stt_failed", f"transcription failed: {error}") from None
