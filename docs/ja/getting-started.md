# はじめに

サーバはソースからインストールします。理論エンジンの libcantus は Python パッケージが公開されるまで隣に置いたチェックアウトから取り込むので、2 つのリポジトリを並べて置き、先に libcantus の共有ライブラリをビルドします。

## 必要なもの

- macOS または Linux
- Python 3.11 以降（`pyproject.toml` の `requires-python`）
- 仮想環境を作る [rye](https://rye.astral.sh/)
- libcantus の共有ライブラリをビルドする CMake と C++ コンパイラ
- 任意: `PATH` 上の `ffmpeg`。WAV、MP3、FLAC、Ogg、Opus、AIFF 以外の形式の読み込みと M4A の書き出しに使います（[音声形式](audio-formats.md)）。

libsonare は PyPI の wheel から入り、ビルドは要りません。

## インストール

```sh
git clone https://github.com/libraz/libcantus.git
git clone https://github.com/libraz/libsonare-mcp.git

cd libcantus
make build-shared        # build-shared/libcantus.{dylib,so} を作る
cd ../libsonare-mcp
rye sync                 # libsonare、libcantus、サーバ入りの .venv を作る
```

インストールを確かめます。

```sh
.venv/bin/python -m libsonare_mcp --version
```

エンジンは最初に使うときに読み込まれます。サーバを登録したあとで `music_capabilities` を呼ぶと、libsonare と libcantus の版、または libcantus を読み込めなかった理由が返ります。

サーバはこの仮想環境から動きます。クライアントに必要な起動コマンドは `.venv/bin/python` の絶対パスと `-m libsonare_mcp` で、次の `init` がそのとおりに書き込みます。

## クライアントへの登録

```sh
.venv/bin/python -m libsonare_mcp init
```

`init` はマシン上で見つかったすべてのクライアントに `libsonare-mcp` という名前でサーバを登録し、クライアントごとに 1 行を表示します。対象を選ぶときは `--client` を指定します。繰り返し指定でき、指定したクライアントの設定ファイルがまだ無ければ作ります。

| クライアント | `--client` | 書き込むファイル |
| --- | --- | --- |
| Claude Code | `claude-code` | `~/.claude.json` |
| Claude Desktop | `claude-desktop` | `~/Library/Application Support/Claude/claude_desktop_config.json`（macOS）、`~/.config/Claude/claude_desktop_config.json`（Linux） |
| Codex | `codex` | `~/.codex/config.toml` |

ファイル内のほかのキーはそのまま残ります。ファイルを変更する前に、変更前の内容を `<file>.libsonare-mcp.bak` として 1 世代だけ保存します。登録後はクライアントを再起動してサーバを起動させてください。

登録を外すときは次のとおりです。

```sh
.venv/bin/python -m libsonare_mcp uninstall            # 見つかったすべてのクライアント
.venv/bin/python -m libsonare_mcp uninstall --client codex
```

`uninstall` が消すのは `libsonare-mcp` のエントリだけです。

### 手で書く場合

Claude Code（`~/.claude.json`）では、チェックアウトのパスを入れて次のように書きます。

```json
{
  "mcpServers": {
    "libsonare-mcp": {
      "type": "stdio",
      "command": "/path/to/libsonare-mcp/.venv/bin/python",
      "args": ["-m", "libsonare_mcp"]
    }
  }
}
```

Claude Desktop は `"type"` を除いた同じエントリです。Codex（`~/.codex/config.toml`）では次のように書きます。

```toml
[mcp_servers.libsonare-mcp]
command = "/path/to/libsonare-mcp/.venv/bin/python"
args = ["-m", "libsonare_mcp"]
```

## 最初のセッション

クライアントには普段の言葉で頼みます。どのツールが合うかはツールの説明がモデルに伝えます。

| 頼み方 | モデルが呼ぶツール |
| --- | --- |
| 「`~/Music/song.wav` のテンポとキーは？」 | `audio_analyze` |
| 「音量はどのくらい？Spotify ではどう扱われる？」 | `audio_loudness` |
| 「最初の 30 秒のスペクトログラムを見せて」 | `audio_visualize` |
| 「−14 LUFS、ceiling −1 dBTP でマスタリングして」 | `audio_master` |
| 「結果の 0:30〜1:00 を再生して」 | `audio_play` |
| 「A マイナーで 8 小節の伴奏を作って鳴らして」 | `midi_compose`、続いて `midi_render` |

書き出したファイルは、`SONARE_MCP_OUTPUT_DIR` を指定しない限り、クライアントがサーバを起動したディレクトリの `./sonare-out/` に置かれます（[ファイルと出力先](files-and-output.md)）。ファイルが開けない、形式を拒否された、というときは `music_capabilities` が版、読み書きできる形式、ffmpeg の有無、出力先、有効な上限を返します。

モデルから見た呼び出しと結果の例です。

```json
{"path": "click.wav", "ops": [{"op": "trim", "start": 0, "end": "0:04"}, {"op": "fade_out", "seconds": 1}], "format": "mp3"}
```

```json
{
  "summary": "Applied trim, fade_out; wrote /home/me/sonare-out/click.edit.trim-fade.mp3 (4.000 s, 1 ch, 48000 Hz).",
  "input": {"format": "wav", "duration": 16.0, "sample_rate": 48000, "channels": 1},
  "applied": [
    {"op": "trim", "start": 0.0, "end": 4.0},
    {"op": "fade_out", "seconds": 1.0, "curve": "equal_power"}
  ],
  "files": [{"path": "/home/me/sonare-out/click.edit.trim-fade.mp3", "kind": "audio", "format": "mp3", "duration": 4.0, "sample_rate": 48000, "channels": 1}],
  "warnings": []
}
```

## 次に読むもの

- [ツールの選び方](tools.md): どのツールが何をするか、よく使う連鎖。
- [ツールリファレンス](../en/tools/index.md)（英語）: 全ツールの全パラメータ。
- [設定](configuration.md): 環境変数。

libsonare-mcp と libcantus が PyPI に公開されたら、ソースからのインストールは `uvx libsonare-mcp` に置き換える予定です。
