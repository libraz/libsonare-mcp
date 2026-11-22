# 設定

サーバに設定ファイルはありません。動作は環境変数で決まり、値が必要になった時点で読みます。クライアントのサーバエントリ（JSON の設定では `env`、Codex の TOML テーブルでも `env`）か、クライアントを起動する環境で設定してください。

| 変数 | 既定値 | 効果 |
| --- | --- | --- |
| `SONARE_MCP_OUTPUT_DIR` | `./sonare-out/`、無理なら `~/Music/libsonare-mcp/` | 自動命名の出力を書く場所（[ファイルと出力先](files-and-output.md)）。 |
| `SONARE_MCP_MAX_SECONDS` | `3600` | 受け付ける音声入力の最大の長さ（秒）。 |
| `SONARE_MCP_MAX_HEAVY_SECONDS` | `900` | 重い処理が受け付ける最大の長さ（秒）（[上限](limits-and-budget.md#入力の上限)）。 |
| `SONARE_MCP_MAX_OUTPUT_SAMPLES` | `691200000` | ツールが作る音声バッファの最大サイズ（サンプル数 = フレーム数 × チャンネル数）（[出力の大きさ](limits-and-budget.md#出力の大きさ)）。 |
| `SONARE_MCP_MAX_RESPONSE_CHARS` | `20000` | 一覧を切り詰める前の応答 JSON の大きさ（[応答の上限](limits-and-budget.md#応答の上限)）。 |
| `SONARE_MCP_CACHE_MB` | `1024` | デコード済み音声に使うメモリ（MiB）。 |
| `SONARE_MCP_MAX_CONCURRENCY` | `2` | 同時に動くライブラリ呼び出しの数。 |
| `SONARE_MCP_FFMPEG_TIMEOUT` | `120` | ffmpeg の変換にかけてよい秒数。 |

それぞれの有効な値は `music_capabilities` が返します。

サーバではなくライブラリ側の変数が 2 つあります。`CANTUS_LIB` は、wheel に入っているものの代わりに、libcantus が読む共有ライブラリのファイルを指定します。`PATH` は `ffmpeg` が見つかるかどうかと、Linux で `audio_play` が使うプレーヤーを決めます。

Claude Code で変数を指定する例です。

```json
{
  "mcpServers": {
    "libsonare-mcp": {
      "type": "stdio",
      "command": "/path/to/libsonare-mcp/.venv/bin/python",
      "args": ["-m", "libsonare_mcp"],
      "env": {"SONARE_MCP_OUTPUT_DIR": "/Users/me/Music/agent-out"}
    }
  }
}
```

## 再生

`audio_play` は macOS では `afplay` を使います。それ以外では `PATH` に `ffplay` があればそれを、無ければ `aplay` を使います。どれも無いときは、手で開くためのパスを書いたエラーを返します。`range` を指定していた場合、そのパスは出力先に書いた区間の WAV です。
