# score JSON

score JSON は記号音楽を扱うすべてのツールに共通のやり取りの形式です。`midi_read` と `midi_edit` は Standard MIDI File と並んでこれを受け付け、`midi_write` は `.mid` に変換し、`audio_transcribe` と `midi_compose` は `.mid` の隣にこれを書き、`midi_render`、`midi_visualize`、`theory_analyze`、`theory_check` はこれを読みます。時刻は四分音符単位の拍で（[時間の単位](time-units.md)）、ノートは libcantus のノートイベントそのものです。キーが `camelCase` なのはそのためです。

```json
{
  "format": "libsonare-mcp/score@1",
  "tempo": [{"startBeat": 0, "bpm": 120}],
  "timeSignatures": [{"startBeat": 0, "numerator": 4, "denominator": 4}],
  "key": "C major",
  "tracks": [
    {"name": "bass", "channel": 2, "program": 33, "isDrum": false,
     "notes": [{"pitch": 36, "startBeat": 0, "durationBeat": 1, "velocity": 96}]}
  ],
  "chords": [{"symbol": "C", "startBeat": 0, "endBeat": 4}]
}
```

## フィールド

| フィールド | 型 | 既定値 | 意味 |
| --- | --- | --- | --- |
| `format` | `"libsonare-mcp/score@1"` | この値 | 版の識別子。形式を変えるときは新しい識別子にします。 |
| `tempo` | `{startBeat, bpm}` の配列 | `[{"startBeat": 0, "bpm": 120}]` | テンポマップ。各テンポは次の点まで続きます。 |
| `timeSignatures` | `{startBeat, numerator, denominator}` の配列 | 拍 0 から 4/4 | 拍子の変化。`numerator` は 1〜64、`denominator` は 1〜64 の 2 の累乗。 |
| `key` | 文字列 | なし | `"C major"`、`"F# minor"` などの任意のキーのラベル。 |
| `tracks` | トラックの配列 | `[]` | パート。 |
| `chords` | `{symbol, startBeat, endBeat}` の配列 | なし | 拍の区間に付ける任意のコード記号。`"Am7"`、`"G7/B"` など。 |

`tempo` と `timeSignatures` は拍 0 から始まり、厳密に昇順でなければなりません。`bpm` は 0 より大きく 1000 以下です。

### トラック

| フィールド | 型 | 既定値 | 意味 |
| --- | --- | --- | --- |
| `name` | 文字列 | 必須 | トラック名。SMF のトラック名として残ります。 |
| `channel` | 整数 1〜16 | 下記 | MIDI チャンネル。10 はドラム。 |
| `program` | 整数 0〜127 | `0` | 0 始まりの General MIDI プログラム（0 はアコースティックグランドピアノ、33 はフィンガーベース）。 |
| `isDrum` | 真偽値 | 下記 | ドラムパートかどうか。 |
| `notes` | ノートの配列 | `[]` | ノート。 |

`isDrum: true` と `channel: 10` は同じ意味です。片方を書けばもう片方を導き、両方を書くなら一致していなければなりません。チャンネルを書かないドラム以外のトラックには、ほかのトラックが使っていない最小のチャンネルを 10 を飛ばして割り当てます。

### ノート

| フィールド | 型 | 既定値 | 意味 |
| --- | --- | --- | --- |
| `pitch` | 整数 0〜127 | 必須 | MIDI ノート番号。60 が中央の C。 |
| `startBeat` | 0 以上の数値 | 必須 | 先頭からの拍で表した発音位置。 |
| `durationBeat` | 0 より大きい数値 | 必須 | 拍で表した長さ。 |
| `velocity` | 整数 1〜127 | `96` | 強さ。 |

どのオブジェクトも厳密に検証します。未知のキー、整数の欄の小数（`60.5`、`33.0`）、数値の欄の真偽値は、問題の値の位置を示して拒否します。

## スコアの渡し方

`source`（または `score`）を取るツールは、次のどれでも受け付けます。

- `.mid` か `.midi` のパス
- score JSON を入れた `.json` のパス
- 呼び出しに直接書いた score JSON のオブジェクト
- 直接書いたノートの配列。`notes` という名前の 1 トラックになります。

```json
{"source": [{"pitch": 60, "startBeat": 0, "durationBeat": 1}, {"pitch": 64, "startBeat": 1, "durationBeat": 1}]}
```

## Standard MIDI File との変換

`.mid` を書くと、score のトラックごとに 1 トラックを作り、名前、プログラムチェンジ、ノート、テンポマップ、拍子を入れます。時刻は四分音符あたり 480 tick に丸めるので、このグリッド上の拍位置は往復しても変わらず、それ以外の位置も 1/960 拍未満しか動きません。

`.mid` を読むと、ノート、プログラムチェンジ、トラック名、テンポ変化、拍子を残します。それ以外のイベント（コントロールチェンジ、ピッチベンド、アフタータッチ、システムエクスクルーシブ、歌詞）は score に入りません。細かい扱いは次のとおりです。

- 複数のチャンネルを使うファイル上のトラックは、チャンネルごとに 1 トラックに分け、`<name> ch<N>` と名付けます。
- ノートオフの無いノートは、そのトラックの MIDI データの終わりで終わります。
- テンポは 0.001 BPM に丸めます。ファイルが四分音符あたりのマイクロ秒を整数で持つことによる誤差（90 BPM が 89.99995 になる）を隠すためです。
- 拍 0 にテンポや拍子が無いファイルには、そこに 120 BPM と 4/4 を置きます。

`.mid` を score JSON に変換するには、`midi_edit` を `ops: []` と `.json` で終わる `output` で呼びます。
