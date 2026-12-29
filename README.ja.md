# LRC Generator

[한국어](./README.md) | **日本語**

歌詞エディターやバックエンドからボーカルの WAV と歌詞を送ると、各行の開始・終了時刻を秒単位で取得できます。曲全体の同期にも、編集した区間だけを切り出して再調整する場合にも使えます。出力は JSON 配列で、`.lrc` ファイルの書き出しには対応していません。

## クイックスタート

標準の [Docker Compose 設定](./docker-compose.yml) は NVIDIA GPU を使用します。GPU を利用できる Docker 環境と Docker Compose を用意し、リポジトリのルートで実行してください。CPU で実行する場合は、後述の CLI の例を参照してください。

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:8000/health
```

`{"status":"ok"}` が返れば、[Swagger UI](http://127.0.0.1:8000/docs) からリクエストを送れます。`GET /health` はサーバーが応答することだけを確認します。モデルは初回の同期リクエストで読み込み、キャッシュがなければ約 1.3 GiB の重みをダウンロードします。次回以降は Docker ボリュームに保存したモデルを再利用します。

## 歌詞の同期リクエスト

`POST /api/v1/alignments` に `multipart/form-data` で 2 つのフィールドを送信します。例の `vocals.wav` と `lyrics.txt` は各自で用意してください。歌詞は UTF-8 で保存し、一緒に表示したい単位ごとに改行します。

```sh
curl -fsS -F "audio=@vocals.wav" -F "lyrics=<lyrics.txt" http://127.0.0.1:8000/api/v1/alignments
```

`audio=@vocals.wav` はファイルを添付し、`lyrics=<lyrics.txt` はファイルの**中身を文字列として**送信します。Windows PowerShell で `curl` がエイリアスになっている場合は `curl.exe` を使ってください。

| フィールド | 入力条件 |
|---|---|
| `audio` | ボーカル WAV 1 ファイル、0.1 秒から 30 分、最大 512 MiB。アップロード後、推論前にサイズを確認します。 |
| `lyrics` | プレーンテキスト。空行を除いて最大 50,000 文字。同期できない文字がある場合は、該当する行番号を含むエラーを返します。 |

### レスポンス例

```json
[
  {"text": "가", "start": 0.12, "end": 0.65}
]
```

**時刻の基準は送信した WAV の先頭です。** 曲の 35 秒地点から切り出した場合、上の例は元の曲の 35.12 秒から 35.65 秒に相当します。サービスは音源や結果を永続保存しません。区間の切り出し、元の曲の時刻への変換、既存の結果との統合は呼び出し側で行います。

> `end` は CTC が最後の文字に割り当てた区間の終点です。1 音節の長さが 20ms になったり、伸ばした音の終了時刻が実際より早くなったりすることがあります。正確な発声の終わりが必要な場合は音源を聴いて確認してください。

### エラー処理

失敗時は `error.code` と `error.message` を返します。標準構成では 1 ワーカーで 1 件ずつ同期処理を行います。処理中に届いた別の同期リクエストはキューに入りません。

| HTTP | コード例 | 対応 |
|---|---|---|
| 413 | `FILE_TOO_LARGE` | 音源を短く切り出して送信します。 |
| 422 | `INVALID_AUDIO_FORMAT`, `INVALID_AUDIO` | WAV の形式、長さ、無音でないかを確認します。 |
| 422 | `INVALID_LYRICS`, `UNSUPPORTED_CHARACTER` | 歌詞を確認し、未対応の文字は読みを入力します。 |
| 503 | `SERVER_BUSY` | 処理中のリクエストが完了してから再試行します。 |
| 503 / 500 | `MODEL_UNAVAILABLE` / `INTERNAL_ERROR` | `docker compose logs lrc-generator` でサーバーログを確認します。 |

## CLI と Python からの利用

サーバーを起動せずに使う場合は、Python 3.11 の仮想環境に[依存パッケージ](./requirements.txt)をインストールしてください。CLI は UTF-8 の TXT と JSON に対応しています。JSON では `["가", "나"]` のように各行を文字列の配列で指定できます。

```sh
python -m pip install -r requirements.txt
python -m lrc_generator vocals.wav lyrics.txt --device cpu -o result.json
```

`-o` を省略すると JSON を標準出力に書き出します。`--device` は `auto`（既定値）、`cpu`、`cuda` から選べます。`--offline` は現在の環境でキャッシュ済みのモデルのみを使います。

```python
from lrc_generator import LRCGenerator

generator = LRCGenerator()
lines = generator.generate("vocals.wav", "lyrics.txt")
for line in lines:
    print(line["start"], line["end"], line["text"])
```

複数の曲を処理する場合は同じ `LRCGenerator` インスタンスを再利用してください。ファイルの代わりに `lyrics=` に複数行の文字列や文字列のリストを渡すこともできます。[Python の使用例](./examples/generate.py)

## テストと停止

起動中のコンテナでモデルをダウンロードせずに自動テストを実行し、その後サーバーを停止します。

```sh
docker compose exec -T lrc-generator python -m unittest discover
docker compose down
```

実際の CUDA 推論結果を比較する `python -m tests.verify_baseline` は別途実行します。モデルキャッシュと、リポジトリのルートにある `vocals.wav`、`lyrics.txt`、`baseline.cuda.json` が必要です。この 3 ファイルはリポジトリに含まれません。

## モデルと出典

[Meta OmniASR-CTC-300M](https://huggingface.co/facebook/omniASR-CTC-300M) で音声を解析し、torchaudio の `forced_align` で歌詞を同期します。この関数を使用するため、PyTorch と torchaudio はどちらも 2.8.0 に固定しています。

モデルの重み変換と構成には onpe 氏の [Everyric2](https://github.com/onpe5679/Everyric2/blob/master/everyric2/alignment/omniasr_engine.py) のコードを利用しています。[Apache-2.0 ライセンス](./third_party/LICENSE-Everyric2.txt) · [著作権表示](./third_party/NOTICE)