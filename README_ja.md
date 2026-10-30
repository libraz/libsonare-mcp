# libsonare-mcp

[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/libraz/libsonare-mcp/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey)](https://github.com/libraz/libsonare-mcp)

**libsonare-mcp は、テンポとキー、ラウドネスとマスタリング、形式変換と編集、MIDI、音楽理論と生成といった日常的な音楽・音声の作業を AI エージェントに任せるためのサーバです。** [libsonare](https://github.com/libraz/libsonare)（音声）と [libcantus](https://github.com/libraz/libcantus)（音楽理論）の上に作った [MCP](https://modelcontextprotocol.io/) サーバで、作業単位に分けた 32 本のツールを持ちます。エージェントは音を聴けないので、結果はすべて数値、テキスト、画像で返し、書き出したファイルは人が聴きます。処理はすべてローカルのファイル上で行い、モデルの重みは無く、何もアップロードしません。

📖 **[ドキュメント](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/introduction.md)** &nbsp;·&nbsp; **[はじめに](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/getting-started.md)** &nbsp;·&nbsp; **[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)**

> 1.0 前で、PyPI には未公開です。ソースからインストールしてください。ツール名、引数、score JSON の形式は今後変わることがあります。

## できること

- **解析** — 候補付きの BPM、拍、拍子、キーの候補、小節と拍付きのコード、セクション、メロディ、ピッチと音程精度。[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **ラウドネスと診断** — LUFS、true peak、LRA、ストリーミングでの扱いの予測と、クリップ、クリック、ハム、ノイズ、帯域上限の検出。[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **変換と編集** — WAV、FLAC、Ogg、Opus、MP3、AIFF、M4A。トリム、カット、フェード、ノーマライズ、ピッチシフト、タイムストレッチ、分割。[音声形式](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/audio-formats.md)
- **エフェクト、マスタリング、修復** — カタログの 95 個の processor、LUFS 目標・配信先・リファレンスへのマスタリング、ノイズ・クリック・ハムの除去。[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **見る・聴く** — エージェント向けのスペクトログラム、クロマ、ピアノロールなどの PNG と、人向けのローカルスピーカーでの再生。[ツールリファレンス（英語）](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools/index.md)
- **MIDI と score JSON** — 読み書き、移調、クオンタイズ、ヒューマナイズ、General MIDI・シンセプリセット・SoundFont での音声化、音声からの採譜。[score JSON](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/score-json.md)
- **理論と生成** — キーとローマ数字の解析、カデンツ、声部書法と演奏可能性の検査、seed で再現できる進行・ベース・ドラム・メロディの生成。[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **安全なファイルの扱い** — 出力は不可分に書く新しいファイルで、`overwrite: true` が無ければ上書きせず、`dry_run` で先に計画を確かめられます。[ファイルと出力先](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/files-and-output.md)

## インストール

macOS か Linux、Python 3.11 以降、[rye](https://rye.astral.sh/)、libcantus 用の CMake と C++ コンパイラが必要です。2 つのリポジトリを並べて置きます。

```sh
git clone https://github.com/libraz/libcantus.git
git clone https://github.com/libraz/libsonare-mcp.git
(cd libcantus && make build-shared)
cd libsonare-mcp && rye sync
.venv/bin/python -m libsonare_mcp init     # Claude Code、Claude Desktop、Codex に登録
```

`init` は `.venv/bin/python` の絶対パスと `-m libsonare_mcp` を、見つかったすべてのクライアント設定に書きます。`--client claude-code|claude-desktop|codex` で対象を選べ、`uninstall` でエントリを外せます。任意で `PATH` に `ffmpeg` を入れると、M4A、AAC などの読み込みと M4A の書き出しができます。

libsonare-mcp と libcantus が PyPI に公開されたら、ソースからのインストールは `uvx libsonare-mcp` に置き換える予定です。

## はじめに

クライアントを再起動し、普段の言葉で頼みます。

| 頼み方 | ツール |
| --- | --- |
| 「`~/Music/song.wav` のテンポとキーは？」 | `audio_analyze` |
| 「Spotify に出せる音量？」 | `audio_loudness` |
| 「−14 LUFS、ceiling −1 dBTP でマスタリングして」 | `audio_master` |
| 「MP3 にして、最後の 3 秒をフェードアウトして」 | `audio_edit` |
| 「サビのスペクトログラムを見せて」 | `audio_visualize` |
| 「A マイナーで 8 小節の伴奏を作って再生して」 | `midi_compose`、`midi_render`、`audio_play` |

書き出したファイルは、クライアントの作業ディレクトリの `./sonare-out/` か `$SONARE_MCP_OUTPUT_DIR` に置かれます。→ [はじめに](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/getting-started.md)

## ソースからビルド

```sh
make format         # ruff format と安全な lint 修正
make lint           # ruff check と pyright
make test           # pytest
make docs           # ツール定義からツールリファレンスを生成し直す
make format-check lint test docs-check   # すべての検査
```

上限と出力先を変える環境変数は [設定](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/configuration.md) にまとめています。

## ドキュメント

ドキュメントは [`docs/`](https://github.com/libraz/libsonare-mcp/tree/main/docs) の Markdown で、英語と日本語があります。ツールリファレンスはツール定義から生成する英語版だけです。

- **学ぶ** — [概要](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/introduction.md) · [はじめに](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/getting-started.md) · [ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **ガイド** — [時間の単位](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/time-units.md) · [ファイルと出力先](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/files-and-output.md) · [音声形式](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/audio-formats.md) · [score JSON](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/score-json.md) · [上限と応答サイズ](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/limits-and-budget.md)
- **リファレンス** — [ツールリファレンス（英語）](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools/index.md) · [設定](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/configuration.md) · [よくある質問と制限](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/faq.md)

## 含まないもの（Non-goals）

このサーバは測定、編集、生成をします。ムードやジャンルの判定、学習モデルによるボーカルや楽器の分離、音声合成・歌声合成、リアルタイム処理、DAW プロジェクトの対話的な編集、楽譜（MusicXML、ABC、LilyPond）の読み書き、MP3 の ID3 タグやカバーアートの扱い、URL からの音声の取得はしません。理由は [概要](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/introduction.md#このサーバがしないこと) にあります。

## ライセンス

[MIT](LICENSE)
