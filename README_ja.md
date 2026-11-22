# libsonare-mcp

[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/libraz/libsonare-mcp/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey)](https://github.com/libraz/libsonare-mcp)

**libsonare-mcp は、AI アシスタントが [libsonare](https://github.com/libraz/libsonare) を通じて音声と MIDI を解析、編集、マスタリング、ミックス、作曲できるようにする [MCP](https://modelcontextprotocol.io/) サーバです。** テンポとキー、ラウドネスとマスタリング、形式変換と編集、MIDI、プロジェクト、音楽理論と生成を、作業単位に分けた 34 本のツールで扱い、音楽理論には [libcantus](https://github.com/libraz/libcantus) を使います。エージェントは音を聴けないので、結果はすべて数値、テキスト、画像で返し、書き出したファイルは人が聴きます。処理はすべてローカルのファイル上で行い、モデルの重みは無く、何もアップロードしません。

📖 **[ドキュメント](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/introduction.md)** &nbsp;·&nbsp; **[はじめに](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/getting-started.md)** &nbsp;·&nbsp; **[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)**

> まだ PyPI にはありません。ソースのチェックアウトからインストールし、libsonare 2.x と libcantus は PyPI から入ります。0.x 系のアルファ版で、ツール名、引数、プロジェクトファイルの形式は 0.x のリリースの間で変わることがあります。

## できること

- **解析** — 候補付きの BPM、拍、拍子、キーの候補、小節と拍付きのコード、セクション、メロディ、ピッチと音程精度。[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **ラウドネスと診断** — LUFS、true peak、LRA、ストリーミングでの扱いの予測と、クリップ、クリック、ハム、ノイズ、帯域上限の検出。[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **変換と編集** — WAV、FLAC、Ogg、Opus、MP3、AIFF、M4A。トリム、カット、フェード、ノーマライズ、ピッチシフト、タイムストレッチ、分割。[音声形式](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/audio-formats.md)
- **エフェクト、マスタリング、修復** — カタログの 95 個の processor、LUFS 目標・配信先・リファレンスへのマスタリング、ノイズ・クリック・ハムの除去。[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **見る・聴く** — エージェント向けのスペクトログラム、クロマ、ピアノロールなどの PNG と、人向けのローカルスピーカーでの再生。[ツールリファレンス（英語）](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools/index.md)
- **MIDI とプロジェクト** — 読み書き、移調、クオンタイズ、ヒューマナイズ、音声からの採譜、プロジェクトファイルでのトラックとクリップの編成、ミキサーシーンでのミックス、General MIDI・シンセプリセット・SoundFont での音声化。[プロジェクトファイル](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/project-files.md)
- **理論と生成** — キーとローマ数字の解析、カデンツ、声部書法と演奏可能性の検査、seed で再現できる進行・ベース・ドラム・メロディの生成。[ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **安全なファイルの扱い** — 出力は不可分に書く新しいファイルで、`overwrite: true` が無ければ上書きせず、`dry_run` で先に計画を確かめられます。[ファイルと出力先](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/files-and-output.md)

## インストール

macOS か Linux と、Python 3.11 以降が必要です。パッケージはまだ PyPI に無いので、チェックアウトからインストールします。libsonare 2.x と [libcantus](https://github.com/libraz/libcantus) は pip が PyPI から入れます。

```sh
git clone https://github.com/libraz/libsonare-mcp && cd libsonare-mcp
python -m venv .venv && .venv/bin/pip install .
.venv/bin/python -m libsonare_mcp init     # Claude Code、Claude Desktop、Codex に登録
```

`init` は `.venv/bin/python` の絶対パスと `-m libsonare_mcp` を、見つかったすべてのクライアント設定に書きます。`--client claude-code|claude-desktop|codex` で対象を選べ、`uninstall` でエントリを外せます。チェックアウトせずに stdio サーバを動かすには `uvx --from git+https://github.com/libraz/libsonare-mcp libsonare-mcp` を使います。任意で `PATH` に `ffmpeg` を入れると、M4A、AAC などの読み込みと M4A の書き出しができます。

## はじめに

クライアントを再起動し、普段の言葉で頼みます。

| 頼み方 | ツール |
| --- | --- |
| 「`~/Music/song.wav` のテンポとキーは？」 | `audio_analyze` |
| 「Spotify に出せる音量？」 | `audio_loudness` |
| 「−14 LUFS、ceiling −1 dBTP でマスタリングして」 | `audio_master` |
| 「MP3 にして、最後の 3 秒をフェードアウトして」 | `audio_edit` |
| 「サビのスペクトログラムを見せて」 | `audio_visualize` |
| 「A マイナーで 8 小節の伴奏を作って再生して」 | `midi_compose`、`project_render`、`audio_play` |

書き出したファイルは、クライアントの作業ディレクトリの `./sonare-out/` か `$SONARE_MCP_OUTPUT_DIR` に置かれ、入力の上限は `SONARE_MCP_MAX_SECONDS` などの環境変数で変えられます（[設定](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/configuration.md)）。→ [はじめに](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/getting-started.md)

## ソースからビルド

開発には [uv](https://docs.astral.sh/uv/) を使います。`uv sync` で、サーバと PyPI の libsonare、libcantus が入ります。

```sh
make format         # ruff format と安全な lint 修正
make lint           # ruff check と pyright
make test           # pytest
make docs           # ツール定義からツールリファレンスを生成し直す
make ci             # format-check、lint、test、docs-check をまとめて実行
```

上限と出力先を変える環境変数は [設定](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/configuration.md) にまとめています。

## 関連プロジェクト

- [libsonare](https://github.com/libraz/libsonare) — このサーバが呼び出す音声エンジンです。ドキュメントは [libsonare.libraz.net](https://libsonare.libraz.net/ja/) にあります。
- [sonare-studio](https://github.com/libraz/sonare-studio) — libsonare の上に作ったブラウザ DAW です。
- [libcantus](https://github.com/libraz/libcantus) — `theory_*` ツールと `midi_compose` が使う音楽理論エンジンです。

## ドキュメント

ドキュメントは [`docs/`](https://github.com/libraz/libsonare-mcp/tree/main/docs) の Markdown で、英語と日本語があります。ツールリファレンスはツール定義から生成する英語版だけです。

- **学ぶ** — [概要](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/introduction.md) · [はじめに](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/getting-started.md) · [ツールの選び方](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/tools.md)
- **ガイド** — [時間の単位](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/time-units.md) · [ファイルと出力先](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/files-and-output.md) · [音声形式](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/audio-formats.md) · [プロジェクトファイル](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/project-files.md) · [上限と応答サイズ](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/limits-and-budget.md)
- **リファレンス** — [ツールリファレンス（英語）](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools/index.md) · [設定](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/configuration.md) · [よくある質問と制限](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/faq.md)

## 含まないもの（Non-goals）

このサーバは測定、編集、生成をします。ムードやジャンルの判定、学習モデルによるボーカルや楽器の分離、歌詞の位置合わせ、音声合成・歌声合成、終わりのないリアルタイムのセッション、呼び出しをまたぐ DAW セッションの保持、楽譜（MusicXML、ABC、LilyPond）の読み書き、MP3 の ID3 タグやカバーアートの扱い、URL からの音声の取得はしません。`audio_device` は、libsonare にデバイスのバックエンドが入るまで、どの操作も理由を添えて断ります。理由は [概要](https://github.com/libraz/libsonare-mcp/blob/main/docs/ja/introduction.md#このサーバがしないこと) にあります。

## ライセンス

[MIT](LICENSE)
