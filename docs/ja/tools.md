# ツールの選び方

ツール名の接頭辞が、何を扱うツールかを示します。

| 接頭辞 | 扱うもの | ツール |
| --- | --- | --- |
| `music_` | サーバ自体 | `music_capabilities`、`music_catalog` |
| `audio_` | 音声ファイルとオーディオ機器 | 20 本: 測る、見る、変える、作る、採譜する、再生する、録音する |
| `midi_` | MIDI ファイルとプロジェクトのノート | `midi_read`、`midi_write`、`midi_edit`、`midi_compose`、`midi_visualize` |
| `project_` | プロジェクトファイル（`.sonare.json`） | `project_create`、`project_read`、`project_edit`、`project_render` |
| `theory_` | 音楽理論 | `theory_lookup`、`theory_analyze`、`theory_check` |

全パラメータは [ツールリファレンス](../en/tools/index.md) にあります。リファレンスはツール定義から生成する英語版だけです。このページでは、どの場面でどのツールを使うかを説明します。

## 読み取り専用のツールと書き込むツール

読み取り専用のツールは測定と説明だけをし、既存のファイルを変えることはありません。ただし一部は出力先に新しい派生ファイルを足すことがあります。応答に収まらない結果を入れた JSON、`audio_features` が書き出す行列、`save: true` を指定したときに `audio_visualize` と `midi_visualize` が残す PNG です。

書き込むツールは [ファイルと出力先](files-and-output.md) で説明する書き込み引数を取ります。出力パスか自動命名、`overwrite`、そして何も書かずに計画とパスを返す `dry_run` です。ファイルシステムの外に作用するのは `audio_play` と `audio_device` で、マシンのスピーカー、マイク、MIDI ポートを使います。`audio_device` の呼び出しはどれも必須の `duration_sec` で区切られ、その時間が過ぎると戻ります。開始と停止の対になるセッションはありません。インストールされた libsonare にデバイスのセッションが無い間は、`audio_device` はすべての操作を、その旨を述べて拒否します。`dry_run` は予定のファイルを示します。

## 最初に呼ぶもの

| 状況 | 最初の呼び出し |
| --- | --- |
| 音声ファイルについて何か知りたい | `audio_info`、続いて `audio_analyze` |
| MIDI ファイルについて何か知りたい | `midi_read` |
| プロジェクトファイルについて何か知りたい | `project_read` |
| ファイルが開けない、形式を拒否された、出力先を知りたい | `music_capabilities` |
| processor、プリセット、スタイル、スケールの名前が必要 | `music_catalog` |

## 音声: 測る

| 作業 | ツール |
| --- | --- |
| 形式、長さ、チャンネル、タグ、ピーク、RMS、LUFS、クリップ | [`audio_info`](../en/tools/audio_info.md) |
| テンポ、拍、拍子、キー、コード、セクション、メロディ、チューニング | [`audio_analyze`](../en/tools/audio_analyze.md) |
| 配信基準のラウドネス、時間変化、ストリーミングでの扱いの予測 | [`audio_loudness`](../en/tools/audio_loudness.md) |
| 単声のピッチ、セント単位の音程精度、チューニング | [`audio_pitch`](../en/tools/audio_pitch.md) |
| MIR 特徴量（MFCC、クロマ、スペクトル系）の統計、時系列、ファイル書き出し | [`audio_features`](../en/tools/audio_features.md) |
| 2〜8 ファイルの比較、ミックスとリファレンスの比較 | [`audio_compare`](../en/tools/audio_compare.md) |
| クリップ、クリック、ハム、ノイズ、帯域上限、位相、無音 | [`audio_diagnose`](../en/tools/audio_diagnose.md) |
| インパルス応答や録音からの RT60、明瞭度、部屋の大きさ | [`audio_acoustics`](../en/tools/audio_acoustics.md) |
| 波形、スペクトログラム、クロマ、ピッチ、曲の構造の画像 | [`audio_visualize`](../en/tools/audio_visualize.md) |

## 音声: 変える・作る

| 作業 | ツール |
| --- | --- |
| 形式変換、トリム、カット、フェード、ゲイン、ノーマライズ、リサンプル、ピッチシフト、タイムストレッチ | [`audio_edit`](../en/tools/audio_edit.md) |
| 時刻、無音、セクション、小節、拍で 1 ファイルを複数に分ける | [`audio_split`](../en/tools/audio_split.md) |
| トーン、スイープ、ノイズ、クリックトラック、無音、ルームインパルス応答 | [`audio_generate`](../en/tools/audio_generate.md) |
| EQ、コンプレッサー、リバーブ、ディレイなどカタログの processor | [`audio_process`](../en/tools/audio_process.md) |
| LUFS 目標、配信先、プリセット、リファレンス曲に合わせたマスタリング | [`audio_master`](../en/tools/audio_master.md) |
| ノイズ、クリック、クラックル、ハム、クリップ、残響の除去 | [`audio_repair`](../en/tools/audio_repair.md) |
| 調波・打撃の分離、NMF 成分 | [`audio_separate`](../en/tools/audio_separate.md) |
| オートチューン、MIDI のメロディへの補正、声質の変更 | [`audio_vocal`](../en/tools/audio_vocal.md) |
| 音程のある音声を MIDI ファイルにする | [`audio_transcribe`](../en/tools/audio_transcribe.md) |
| 人に聴いてもらう | [`audio_play`](../en/tools/audio_play.md) |
| 機器の一覧、入力からの録音、MIDI の取り込み、指定秒数のライブ処理 | [`audio_device`](../en/tools/audio_device.md) |

`audio_edit` に `ops: []` を渡すと形式変換だけを行います。エフェクトは `audio_process`、true peak の上限付きのラウドネス目標は `audio_master`、不具合の除去は `audio_repair` の仕事で、`audio_edit` はこの 3 つを行いません。

## ノートと理論

| 作業 | ツール |
| --- | --- |
| `.mid` ファイルやプロジェクトのトラック、楽器、テンポマップ、拍子、ページ送りできるノート表 | [`midi_read`](../en/tools/midi_read.md) |
| インラインのノートやプロジェクトのトラックを `.mid` ファイルに書く | [`midi_write`](../en/tools/midi_write.md) |
| 移調、クオンタイズ、ヒューマナイズ、リタイム、フィルタ、結合、分割、アルペジオ、グルーヴ | [`midi_edit`](../en/tools/midi_edit.md) |
| 進行、ベース、ドラム、メロディ、モチーフ、ボイシング、伴奏一式の生成。曲のキーとテンポに合わせることもできる | [`midi_compose`](../en/tools/midi_compose.md) |
| ピアノロールの画像 | [`midi_visualize`](../en/tools/midi_visualize.md) |
| キー、転調、コード、ローマ数字、カデンツ、フレーズ、モチーフ | [`theory_analyze`](../en/tools/theory_analyze.md) |
| 単発の事実と、ほかのツールに無い libcantus の操作: コードの構成音、音程名、スケール、近親調、音の周波数 | [`theory_lookup`](../en/tools/theory_lookup.md) |
| 声部書法、対位法の類、演奏可能性、声部進行のコスト | [`theory_check`](../en/tools/theory_check.md) |

`theory_lookup` は libcantus の操作を名前で呼びます。名前、引数、1 行の説明は `music_catalog` の kind `theoryOps` で一覧できます。コードのタイムライン、カデンツ、生成には `theory_analyze` と `midi_compose` の方が向いています。

## プロジェクト: アレンジ、ミックス、レンダリング

プロジェクトファイルは 1 曲をツールの間で運びます（[プロジェクトファイル](project-files.md)）。ノートを書くのは `midi_` のツールだけで、`project_` のツールはそれを並べてレンダリングします。

| 作業 | ツール |
| --- | --- |
| 音声と MIDI のファイルから、重ねるか順に並べてプロジェクトを作る。音声入力のテンポ、キー、コードを取り込むこともできる | [`project_create`](../en/tools/project_create.md) |
| トラック、クリップ、ソース、テンポマップ、注釈を、四分音符と秒の位置付きで一覧する | [`project_read`](../en/tools/project_read.md) |
| トラックとクリップの追加と削除、クリップの移動・トリム・分割、ゲイン、パン、楽器、ミキサーシーン、テンポ、オートメーションの設定 | [`project_edit`](../en/tools/project_edit.md) |
| プロジェクトや `.mid` ファイルを音声にする | [`project_render`](../en/tools/project_render.md) |

## よく使う連鎖

- **点検してマスターを仕上げる**: `audio_diagnose` → `audio_repair`（`suggested_stages` をそのまま渡す）→ `audio_master` → `audio_loudness`
- **リファレンスに合わせる**: `audio_compare` を `mode: "reference"` で呼んで差を見て、`audio_master` に `reference` を渡す
- **音声から和声へ**: `audio_transcribe` → 書き出された `.mid` に `theory_analyze`
- **曲にパートを付ける**: `audio_analyze` → `midi_compose` を `context` に曲を指定して → 曲と `.mid` で `project_create` → `project_render` → `audio_master`
- **手早く伴奏を付ける**: `midi_compose` を `part: "backing"` で → `project_render` → `audio_play`
- **変える前に見る**: `audio_visualize` か `midi_visualize`、次に書き込みツールを `dry_run: true` で、最後に本番
