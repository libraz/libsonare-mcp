# 上限と応答サイズ

## 入力の上限

| 上限 | 既定値 | 変える方法 |
| --- | --- | --- |
| 入力ファイルのサイズ | 500 MiB | 固定 |
| デコード後の長さ | 3600 秒 | `SONARE_MCP_MAX_SECONDS` |
| 重い処理が受け付ける長さ | 900 秒 | `SONARE_MCP_MAX_HEAVY_SECONDS` |
| サンプルレート | 8000〜384000 Hz | 固定 |

重い処理の上限がかかるのは次の場合です。

- `audio_pitch` の `method: "pyin"`
- `audio_acoustics` の `mode: "estimate"`
- `audio_analyze`、`audio_separate`、`audio_vocal`
- `audio_transcribe`（ファイルの先頭から `range` の終わりまでを数えます）
- `audio_split` の `by` が `sections`、`bars`、`beats` のとき
- `audio_visualize` の `kind` が `cqt`、`pitch`、`selfSimilarity` のとき
- `audio_compare` の `mode` が `align` または `similarity` のとき
- `audio_generate` の `kind` が `roomIr` で `like` を指定したとき

上限を超えたファイルは、実際の長さと上限を書いて拒否します。長さの上限に当たったときは、収まる `range` を渡すか、環境変数で上限を上げてください。

## 出力の大きさ

ツールが作る音声バッファは、確保する前に `SONARE_MCP_MAX_OUTPUT_SAMPLES`（サンプル数 = フレーム数 × チャンネル数）と照らし合わせます。既定値の 691,200,000 は 96 kHz ステレオで `SONARE_MCP_MAX_SECONDS` 秒分にあたり、ハイレゾ音声 1 時間は収まりますが、384 kHz で 1 時間は収まりません。対象は最終的なサンプルレートで書き出すファイルと、呼び出し側が大きさを決める処理です。具体的には `audio_edit` の pad、repeat、resample、タイムストレッチ、rearrange、モノラルからステレオへの変換、`audio_generate` の信号、`audio_device` の録音、`audio_process` のプレイバックレンダリング、`project_render` です。拒否するときは、処理の名前、作ろうとした大きさ、上限を書きます。量を減らすか、環境変数で上限を上げてください。

## 応答の上限

ツールの応答は JSON のテキストブロック 1 つで、`SONARE_MCP_MAX_RESPONSE_CHARS` 文字（既定 20000）以内に収めます。数値の多い JSON は 1 トークンあたり 2.5〜3 文字ほどなので、既定値はおよそ 7000〜8000 トークンにあたり、Claude Code がツール結果の大きさを警告し始める量より小さくなっています。

これより大きくなる結果は 2 段階で小さくします。

**まず長い一覧を切ります。** ツールごとに、切ってよい一覧とその順番を宣言しています。各一覧は収まる範囲で最も長い先頭部分まで切り、切った一覧ごとに `truncated` へ 1 要素を足します。

```json
"truncated": [{"field": "chords", "returned": 200, "total": 412, "next_offset": 200}]
```

続きを読むには、`offset` に `next_offset` を入れてもう一度呼びます。要素が時刻を持つときは、省いた最初の要素の時刻が `next_start` にも入ります。

**それでも収まらないとき**は、結果の全体を出力先の `<stem>.<tool>.json` に書き、応答には要約とそのファイル、その旨の警告だけを入れます。

ページ送りできるツールは `offset`（0 以上）と `limit`（1〜1000）を取ります。既定の `detail: "concise"` は要約と主要なフィールドを、`detail: "full"` はすべてを返します。変わるのは返す量だけで、計算の中身は変わりません。

## 時系列

時間とともに変わる値（ラウドネス、f0、スペクトル特徴量）は、既定では要約統計だけを返します。`resolution` を指定すると点列を `[{time_sec, value}]` で返します。ツールによっては `value` が単位付きの名前になります（`loudness_lufs`、`f0_hz`、`frequency_hz`）。

| `resolution` | 1 秒あたりの点数 |
| --- | --- |
| `none` | 統計だけ |
| `coarse` | 0.5 |
| `medium` | 1 |
| `fine` | 4 |

行列（スペクトログラム、MFCC のフレーム、クロマ）は JSON では返しません。`audio_visualize` で見るか、`audio_features` の `aggregate: "export"` で `.npy` や `.csv` に書き出してください。

## 画像

ツールが返す PNG は 1 枚までで、長辺 1400 ピクセル以下、400 KB 以下です。既定の大きさは 1200 × 480 です。画像に添える JSON には軸の範囲、dB の範囲、1 ピクセルあたりの秒数が入っているので、正確な値は画像から読まずに数値を返すツールで取れます。

## 並行実行、進捗、キャンセル

ライブラリの呼び出しはワーカースレッドで動き、同時に動くのは `SONARE_MCP_MAX_CONCURRENCY` 本（既定 2）までです。それを超えた呼び出しは空きを待ちます。クライアントが progress token を送ると、長い処理は進捗を報告します。

キャンセルされた呼び出しはすぐに戻ります。キャンセルに対応した処理は途中で止まり、対応していない処理はスレッド上で最後まで走って結果を捨てます。それまでの間、そのスレッドは枠を 1 つ使い続けます。まだ動いているキャンセル済みのスレッドの数は `music_capabilities` が返します。

`audio_device` の呼び出しは `duration_sec` で区切られ、最長 600 秒です。

## キャッシュ

デコード済みの音声は `SONARE_MCP_CACHE_MB`（既定 1024 MiB）までメモリに保持し、解析結果も 512 件まで保持します。どちらもファイルのパス、更新時刻、サイズをキーにするので、変更されたファイルはデコードし直します。サーバが終了すると何も残りません。
