# LRC Generator

**한국어** | [日本語](./README.ja.md)

가사 편집기나 백엔드에서 보컬 WAV와 가사를 보내면 각 줄의 시작·종료 시각을 초 단위로 돌려줍니다. 한 곡 전체를 정렬하거나, 수정한 구간만 잘라 다시 정렬할 수 있습니다. 출력은 JSON 배열이며 `.lrc` 파일을 직접 생성하지 않습니다.

## 빠른 시작

기본 [Docker Compose 설정](./docker-compose.yml)은 NVIDIA GPU를 사용합니다. GPU를 사용할 수 있는 Docker 환경과 Docker Compose를 준비하고 저장소 루트에서 실행하세요. CPU로 실행하려면 아래 CLI 예시를 참고하세요.

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:8000/health
```

`{"status":"ok"}`가 반환되면 [Swagger UI](http://127.0.0.1:8000/docs)에서 요청을 보낼 수 있습니다. `GET /health`는 서버의 응답 여부만 확인합니다. 모델은 첫 정렬 요청 때 로드하며, 캐시가 없으면 약 1.3 GiB의 가중치를 내려받습니다. 이후에는 Docker 볼륨에 저장된 모델을 재사용합니다.

## 가사 싱크 요청

`POST /api/v1/alignments`에 `multipart/form-data`로 두 필드를 보냅니다. 예시의 `vocals.wav`와 `lyrics.txt`는 직접 준비하세요. 가사는 UTF-8로 저장하고 화면에 함께 표시할 단위를 한 줄씩 적습니다.

```sh
curl -fsS -F "audio=@vocals.wav" -F "lyrics=<lyrics.txt" http://127.0.0.1:8000/api/v1/alignments
```

`audio=@vocals.wav`는 파일을 첨부하고, `lyrics=<lyrics.txt`는 파일 **내용을 문자열로** 보냅니다. Windows PowerShell에서 `curl`이 별칭으로 동작하면 `curl.exe`를 사용하세요.

| 필드 | 입력 조건 |
|---|---|
| `audio` | 보컬 WAV 1개, 0.1초부터 30분, 최대 512 MiB. 업로드 후 추론 전에 크기를 검사합니다. |
| `lyrics` | 일반 텍스트. 빈 줄을 제외하고 최대 50,000자. 정렬할 수 없는 문자가 있으면 해당 줄 번호와 함께 오류를 반환합니다. |

### 응답 예시

```json
[
  {"text": "가", "start": 0.12, "end": 0.65}
]
```

**시간의 기준은 전송한 WAV의 시작점입니다.** 원곡의 35초부터 잘라 보낸 구간이라면 위 결과는 원곡의 35.12초부터 35.65초에 해당합니다. 서비스는 음원과 결과를 영구 저장하지 않습니다. 구간 추출, 원곡 시간으로의 변환, 기존 결과와의 병합은 호출하는 쪽에서 처리합니다.

> `end`는 CTC가 마지막 문자에 할당한 구간의 끝입니다. 한 음절이 20ms로 반환되거나 길게 부르는 음이 실제보다 일찍 끝날 수 있습니다. 발음의 정확한 종료 시점이 필요하면 음원을 들으며 확인하세요.

### 오류 처리

실패하면 `error.code`와 `error.message`를 반환합니다. 기본 서버는 워커 하나에서 한 번에 한 요청만 정렬합니다. 처리 중에 들어온 다른 정렬 요청은 대기열에 쌓이지 않습니다.

| HTTP | 코드 예시 | 대응 |
|---|---|---|
| 413 | `FILE_TOO_LARGE` | 음원을 더 짧게 잘라 보냅니다. |
| 422 | `INVALID_AUDIO_FORMAT`, `INVALID_AUDIO` | WAV 형식, 길이, 무음 여부를 확인합니다. |
| 422 | `INVALID_LYRICS`, `UNSUPPORTED_CHARACTER` | 가사를 확인하고 미지원 문자는 발음대로 적습니다. |
| 503 | `SERVER_BUSY` | 진행 중인 요청이 끝난 뒤 다시 시도합니다. |
| 503 / 500 | `MODEL_UNAVAILABLE` / `INTERNAL_ERROR` | `docker compose logs lrc-generator`로 서버 로그를 확인합니다. |

## CLI와 Python에서 사용하기

서버 없이 실행하려면 Python 3.11 가상환경에서 [의존성](./requirements.txt)을 설치하세요. CLI는 UTF-8 TXT와 JSON 파일을 받습니다. JSON은 `["가", "나"]`처럼 한 줄씩 문자열 배열로 전달할 수 있습니다.

```sh
python -m pip install -r requirements.txt
python -m lrc_generator vocals.wav lyrics.txt --device cpu -o result.json
```

`-o`를 생략하면 JSON을 표준 출력으로 내보냅니다. `--device`는 `auto`(기본값), `cpu`, `cuda` 중 하나를 선택합니다. `--offline`은 현재 환경에 캐시된 모델만 사용합니다.

```python
from lrc_generator import LRCGenerator

generator = LRCGenerator()
lines = generator.generate("vocals.wav", "lyrics.txt")
for line in lines:
    print(line["start"], line["end"], line["text"])
```

여러 곡을 처리할 때는 같은 `LRCGenerator` 인스턴스를 재사용하세요. 파일 대신 `lyrics=`에 여러 줄 문자열이나 문자열 목록을 넘겨도 됩니다. [Python 예제](./examples/generate.py)

## 테스트 및 종료

실행 중인 컨테이너에서 모델 다운로드 없이 자동화 테스트를 실행한 뒤 서버를 종료합니다.

```sh
docker compose exec -T lrc-generator python -m unittest discover
docker compose down
```

실제 CUDA 결과를 비교하는 `python -m tests.verify_baseline`은 별도로 실행합니다. 모델 캐시와 저장소 루트의 `vocals.wav`, `lyrics.txt`, `baseline.cuda.json`이 필요합니다. 이 세 파일은 저장소에 포함되지 않습니다.

## 모델 및 출처

[Meta OmniASR-CTC-300M](https://huggingface.co/facebook/omniASR-CTC-300M)으로 음성을 분석하고 torchaudio의 `forced_align`으로 가사를 정렬합니다. 이 함수에 의존하므로 PyTorch와 torchaudio를 모두 2.8.0으로 고정했습니다.

모델 가중치 변환과 구성에는 onpe의 [Everyric2](https://github.com/onpe5679/Everyric2/blob/master/everyric2/alignment/omniasr_engine.py) 코드를 활용했습니다. [Apache-2.0 라이선스](./third_party/LICENSE-Everyric2.txt) · [저작권 고지](./third_party/NOTICE)