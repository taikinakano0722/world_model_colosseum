# elements 入門

`elements` は DreamerV3 作者（Danijar Hafner）が作った **研究コード用ユーティリティライブラリ** です。

- PyPI: https://pypi.org/project/elements/
- GitHub: https://github.com/danijar/elements
- このリポジトリでは `requirements.txt` に `elements>=3.19.1`

**RL のアルゴリズム本体ではありません。**  
設定・コマンドライン・ログ・パス・チェックポイントなど、「実験を回すための共通部品」です。

---

## 1. 一言でいうと

| よく使うもの | たとえ | 役割 |
|--------------|--------|------|
| `Config` | 設定ファイルを Python オブジェクトにしたもの | `config.logdir` のように読む。書き換えは `update()` で新しいものを返す |
| `Flags` | `argparse` の軽量版 | `--run.train_ratio 32` のような CLI を設定に反映 |
| `Path` | `pathlib` の拡張 | ローカルや `gs://...` のパス操作 |
| `Logger` | 実験記録係 | スコアなどをターミナル / JSONL / TensorBoard 等へ出す |
| `Counter` | ステップ数カウンター | 「今何ステップ目か」 |
| `Checkpoint` | セーブデータ管理 | agent / replay などをまとめて保存・再開 |
| `timer` / `when` | ストップウォッチ / タイマー | 処理時間計測、N ステップごとに実行 |

`main.py` では特に **Config + Flags + Path + Logger** が中心です。

---

## 2. 設定の流れ（main.py での使い方）

DreamerV3 の起動時は、だいたい次の順です。

```
コマンドライン引数 argv
        │
        ▼
① Flags(...).parse_known(argv)
   → --configs だけ先に読む（parsed）
   → 残りは other に残す
        │
        ▼
② Config(defaults) を作り、parsed.configs のブロックを重ねる
   （例: defaults → crafter → debug）
        │
        ▼
③ Flags(config).parse(other)
   → --run.train_ratio 32 などを個別上書き
        │
        ▼
④ 完成した config で Agent / Env / Logger を作る
```

なぜ二段階か？

- `--configs crafter` を知る **前** には、最終的な設定キー一覧がまだ決まっていない
- なので、まず `--configs` だけ読み、YAML をマージしてから、残りの `--foo.bar` を読む

---

## 3. 重点解説: `parse_known` の意味

### 問題の行

```python
parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
```

これを部品ごとに分解します。

### 3.1 コンストラクタ: `elements.Flags(configs=['defaults'])`

```python
elements.Flags(configs=['defaults'])
```

意味:

- 「今知っているフラグは **`configs` だけ**」
- そのデフォルト値は `['defaults']`（文字列のリスト/タプル）

内部的にはだいたい次と同じです。

```python
flags = elements.Flags(
    configs=['defaults'],   # ← これしか知らない小さな Config
)
```

この時点では `--run.train_ratio` や `--logdir` は **まだ知らない** です。  
知らないフラグはエラーにせず、後で `other`（remaining）に回します。

### 3.1.1 「知っているキー」はコンストラクタ引数で決まる

**はい。その理解で正しいです。**

`elements.Flags(...)` に渡したキー（とそのデフォルト値）だけが「知っているフラグ」になります。

```python
# 知っているキー = configs だけ
elements.Flags(configs=['defaults'])

# 知っているキー = configs と run.train_ratio の2つ
elements.Flags(configs=['defaults'], run={'train_ratio': 16.0})
```

内部ではコンストラクタ引数がそのまま小さな `Config` になります。

```python
# だいたいこう動く
self._config = elements.Config(*args, **kwargs)
```

`parse_known` は、その `_config` にあるキーだけを argv から拾い、それ以外は `other` に残します。

#### 注意: `run.train_ratio=16` は Python として書けない

質問の例:

```python
# ❌ これは Python の文法エラー
elements.Flags(configs=['defaults'], run.train_ratio=16)
```

キーワード引数名にドット `.` は使えません。ネストしたキーは次のどちらかで渡します。

```python
# ✅ 方法1: ネストした dict
flags = elements.Flags(
    configs=['defaults'],
    run={'train_ratio': 16.0},
)

# ✅ 方法2: フラットなキーを持つ Config / dict
flags = elements.Flags({
    'configs': ['defaults'],
    'run.train_ratio': 16.0,
})
```

CLI 側ではどちらも `--run.train_ratio 32` のように書けます（ネストはドットでつなぐ）。

#### 具体例: キーを増やしたらどうなるか

起動:

```sh
python dreamerv3/main.py \
  --configs crafter \
  --run.train_ratio 32 \
  --logdir ~/x
```

```python
argv = [
  '--configs', 'crafter',
  '--run.train_ratio', '32',
  '--logdir', '~/x',
]
```

**A. 今の main.py（configs だけ知っている）**

```python
parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
```

```python
parsed.configs == ('crafter',)
# parsed に run.train_ratio はない（知らないから読まない）
other == ['--run.train_ratio', '32', '--logdir', '~/x']
```

**B. configs と run.train_ratio を知っている場合**

```python
parsed, other = elements.Flags(
    configs=['defaults'],
    run={'train_ratio': 16.0},   # デフォルト 16。CLI で上書き可能
).parse_known(argv)
```

```python
parsed.configs == ('crafter',)
parsed.run.train_ratio == 32.0   # argv の 32 で上書きされた（型はデフォルトに合わせて float）
other == ['--logdir', '~/x']     # まだ知らない --logdir だけ残る
```

ポイント:

| 項目 | 意味 |
|------|------|
| コンストラクタの値 | **デフォルト**（CLI に無ければこれが残る） |
| argv の `--run.train_ratio 32` | デフォルトを **上書き** |
| コンストラクタに無い `--logdir` | 読めないので `other` 行き |

**C. CLI で `--run.train_ratio` を付けなかった場合**

```python
argv = ['--configs', 'crafter', '--logdir', '~/x']

parsed, other = elements.Flags(
    configs=['defaults'],
    run={'train_ratio': 16.0},
).parse_known(argv)
```

```python
parsed.configs == ('crafter',)
parsed.run.train_ratio == 16.0   # デフォルトのまま
other == ['--logdir', '~/x']
```

#### なぜ main.py は最初 configs だけなのか

最初の `Flags` で `run.train_ratio` まで知ってしまうと、次の問題が起きます。

1. YAML の `defaults` / `crafter` をまだ読んでいない
2. なのに CLI の `--run.train_ratio` を先に確定してしまう
3. その後 YAML をマージする順序と食い違う可能性がある

なので **① まず `--configs` だけ読む → ② YAML を重ねる → ③ 大きな config で残りの CLI を読む** という二段階にしています。

2回目はこうなっています（知っているキー = YAML マージ後の全キー）:

```python
config = elements.Flags(config).parse(other)
# ここで初めて --run.train_ratio / --logdir などが「知っているキー」になる
```

### 3.2 メソッド: `.parse_known(argv)`

| 項目 | 内容 |
|------|------|
| 引数 `argv` | コマンドライン引数のリスト。`None` なら `sys.argv[1:]`（スクリプト名を除いた部分） |
| 返り値 1 `parsed` | **認識できた** フラグを反映した `Config` |
| 返り値 2 `other` | **まだ処理しなかった** 残りの引数リスト（公式では `remaining`） |

`parse()` との違い:

- `parse()` … 残りがあると **エラー**
- `parse_known()` … 残りは `other` に返して **続行できる**（2段階パース向け）

### 3.3 具体例 A（典型的な起動）

起動コマンド:

```sh
python dreamerv3/main.py \
  --configs crafter debug \
  --logdir ~/logdir/exp1 \
  --run.train_ratio 32
```

このとき `argv`（`sys.argv[1:]`）はだいたい:

```python
argv = [
  '--configs', 'crafter', 'debug',
  '--logdir', '~/logdir/exp1',
  '--run.train_ratio', '32',
]
```

ここで実行:

```python
parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
```

#### 何が起きるか

1. `--configs` は「知っているキー」なので読む
2. 後ろに続く `crafter` `debug` はリスト値として取る
3. `--logdir` と `--run.train_ratio` はこの Flags が **知らない** ので残す

#### 返り値

```python
# parsed: Config オブジェクト
parsed.configs == ('crafter', 'debug')   # 型はタプルになることが多い
# デフォルト ['defaults'] は上書きされて消える（置き換え）

# other: まだ読んでいない引数（文字列のリスト）
other == [
  '--logdir', '~/logdir/exp1',
  '--run.train_ratio', '32',
]
```

そのあと `main.py` では:

```python
config = elements.Config(configs['defaults'])   # YAML の defaults
for name in parsed.configs:                     # 'crafter', 'debug'
  config = config.update(configs[name])         # ブロックを重ねる

config = elements.Flags(config).parse(other)    # 残りの --logdir 等を適用
```

つまり:

| 段階 | 入力 | 出力 |
|------|------|------|
| ① `parse_known` | 全 argv | `parsed.configs` + 残り `other` |
| ② YAML マージ | `parsed.configs` | 大きな `config` |
| ③ `parse(other)` | `other` | 最終 `config` |

### 3.4 具体例 B（`--configs` を省略）

```sh
python dreamerv3/main.py --run.train_ratio 16
```

```python
argv = ['--run.train_ratio', '16']

parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
```

結果:

```python
parsed.configs == ('defaults',)   # 何も上書きされず、コンストラクタのデフォルトのまま
other == ['--run.train_ratio', '16']
```

`for name in parsed.configs:` は `'defaults'` をもう一度マージするだけになります。

### 3.5 具体例 C（`--configs` だけ）

```sh
python dreamerv3/main.py --configs atari
```

```python
argv = ['--configs', 'atari']

parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
```

結果:

```python
parsed.configs == ('atari',)
other == []   # 残りなし
```

### 3.6 具体例 D（`=` 記法）

```sh
python dreamerv3/main.py --configs=crafter,debug --batch_size=8
```

`Flags` は `--key=value` も受け付けます（リストはカンマ区切りも可）。

```python
argv = ['--configs=crafter,debug', '--batch_size=8']

parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
# parsed.configs == ('crafter', 'debug')
# other == ['--batch_size=8']
```

### 3.7 図で見る引数と返り値

```
argv（入力）
┌──────────────────────────────────────────────────────────┐
│ --configs crafter debug --logdir ~/x --run.train_ratio 32 │
└──────────────────────────────────────────────────────────┘
              │
              │  Flags(configs=['defaults']).parse_known(argv)
              │  ※ この Flags が知っているのは configs だけ
              ▼
        ┌─────────────┐              ┌────────────────────────────┐
parsed  │ configs=    │        other │ --logdir ~/x               │
        │ (crafter,   │              │ --run.train_ratio 32       │
        │  debug)     │              └────────────────────────────┘
        └─────────────┘                         │
              │                                 │
              ▼                                 ▼
     YAML ブロックを重ねる              Flags(大きなconfig).parse(other)
              │                                 │
              └────────────┬────────────────────┘
                           ▼
                    最終 config
```

### 3.8 よくある誤解

| 誤解 | 実際 |
|------|------|
| `parsed` が argv 全体の解析結果 | いいえ。**この Flags が知っているキーだけ** |
| `other` が「エラーになった引数」 | いいえ。**後で別の Flags に渡す残り** |
| `configs=['defaults']` が YAML を読む | いいえ。単に **デフォルト値のリスト**。YAML 読み込みは前後の別処理 |
| `parse_known` が学習を始める | いいえ。**引数を振り分けるだけ** |

---

## 4. 他の主要 API（このリポジトリでの使い方）

### 4.1 `elements.Config`

```python
config = elements.Config(logdir='~/logdir', run={'train_ratio': 32.0})
print(config.logdir)          # 属性アクセス
print(config['run']['train_ratio'])

# 直接代入は不可（イミュータブル）
# config.logdir = 'x'  → エラー

# 更新は新しい Config を返す
config2 = config.update(logdir='~/new')
```

`main.py` では:

- YAML の `defaults` から作る
- `update()` でブロックや個別値を重ねる
- `config.save(logdir / 'config.yaml')` で実験条件を保存

### 4.2 `elements.Flags`（2回目の `parse`）

```python
config = elements.Flags(config).parse(other)
```

こちらは「大きな config 全体」を知っているので、`--run.train_ratio 32` のようなネストキーも解けます。  
未知の `--foo` が残ると **エラー** になります（`parse_known` ではないため）。

### 4.3 `elements.Path`

```python
path = elements.Path('~/logdir/exp')
path.mkdir()
text = elements.Path('configs.yaml').read()
```

`pathlib.Path` に似ていますが、`gs://bucket/...` のようなクラウドパスにも拡張できます。

### 4.4 `elements.Logger`（概要）

実験メトリクスの「集めて → まとめて書く」係。詳細は **§7**。

```python
step = elements.Counter()
logger = elements.Logger(step, [
    elements.logger.TerminalOutput('score|length'),
    elements.logger.JSONLOutput(logdir, 'metrics.jsonl'),
])
logger.add({'score': 10.0}, prefix='episode')
logger.write()   # ここで初めて各出力先に書き出す
```

`main.py` の `make_logger()` で組み立て、`embodied/run/train.py` で `add` / `write` される。

### 4.5 その他

| API | 役割 |
|-----|------|
| `elements.timestamp()` | logdir の `{timestamp}` を時刻文字列に置換 |
| `elements.print(...)` | 色付きターミナル出力 |
| `elements.timer` | 区間ごとの処理時間計測 |
| `elements.Checkpoint` | 学習の保存・再開（`train.py` 側） |
| `elements.when.Every` 等 | N ステップごと・一定秒ごとに実行 |

---

## 5. `main.py` の該当箇所まとめ

```python
# ① --configs だけ先読み
parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)

# ② YAML を重ねる
config = elements.Config(configs['defaults'])
for name in parsed.configs:
  config = config.update(configs[name])

# ③ 残りの CLI を適用
config = elements.Flags(config).parse(other)

# ④ logdir の時刻埋め込み
config = config.update(logdir=(
    config.logdir.format(timestamp=elements.timestamp())))
```

覚える順番:

1. `Flags(...).parse_known` = **一部だけ読んで残りを取っておく**
2. `Config.update` = **設定を重ねる**
3. `Flags(config).parse` = **残り全部を適用（未知ならエラー）**

---

## 6. 理解チェック（Flags）

- [ ] `elements` はアルゴリズムではなく実験インフラ用ライブラリだと説明できる
- [ ] `parse_known` の返り値 `(parsed, other)` の意味を言える
- [ ] なぜ `--configs` を先に読む二段階になっているか説明できる
- [ ] 例: `--configs crafter --run.train_ratio 32` のとき `other` に何が残るか答えられる

答え（最後の項目）:

```python
parsed.configs == ('crafter',)
other == ['--run.train_ratio', '32']
```

---

## 7. `elements.Logger` 詳解

ソース: `elements/elements/logger.py`（このリポジトリに同梱しているコピー）  
組み立て: `dreamerv3/main.py` の `make_logger()`  
利用: `embodied/run/train.py` など

### 7.1 一言でいうと

`Logger` は **メトリクスのバッファ + 配信ハブ** です。

1. `add(...)` で「名前と値」を内部リストに溜める
2. `write()` で溜めた分を、登録済みの **出力バックエンド**（Terminal / JSONL / …）へ一斉送信
3. 送信後、内部バッファを空にする

学習ループは「どこに書くか」を知らなくてよく、`logger.add` / `logger.write` だけ呼べばよい、という設計です。

```
train.py
  logger.add({'score': 12.3}, prefix='episode')
  logger.add({'fps/policy': 100.0})
  ...
  logger.write()
        │
        ▼
  Logger 内部バッファ _metrics
  = [(step, name, value), (step, name, value), ...]
        │
        ▼ write() 時に各 output へ同じタプルを渡す
   ┌────┴────┬──────────┬─────────┐
   ▼         ▼          ▼         ▼
Terminal  JSONL     Scope    TensorBoard ...
```

### 7.2 コンストラクタ

```python
Logger(step, outputs, multiplier=1)
```

| 引数 | 型 | 意味 |
|------|-----|------|
| `step` | `elements.Counter` など | 「今何ステップ目か」。`add` するたびに `int(step) * multiplier` が記録される |
| `outputs` | リスト（1つ以上必須） | 実際に書き出すバックエンド。空リストはエラー |
| `multiplier` | int（デフォルト 1） | ログ上のステップ換算倍率 |

`main.py` での具体例:

```python
step = elements.Counter()
# Atari など action repeat がある環境では、ログ上のステップを
# 「環境内部の実フレーム数」に近づけるため repeat を倍率にする。
# 例: atari の repeat=4 → logger に出る step は Counter の 4 倍
multiplier = config.env.get(suite, {}).get('repeat', 1)

logger = elements.Logger(step, outputs, multiplier)
```

`Counter` 自体は `train.py` で環境ステップごとに増えます。

```python
# train.py
step = logger.step
driver.on_step(lambda tran, _: step.increment())
```

### 7.3 `add` と `write` の関係（いちばん大事）

#### `add(mapping, prefix=None)`

```python
logger.add({'score': 10.0, 'length': 200}, prefix='episode')
# 内部では次のように溜まる（step が 1000、multiplier が 1 のとき）:
# (1000, 'episode/score', 10.0)
# (1000, 'episode/length', 200)
```

ポイント:

- **まだファイルには書かない**（バッファに追加するだけ）
- `prefix` があるとキー名の前に付く（`'episode' + '/' + 'score'`）
- 値はスカラー / ベクトル / 画像 / 動画 / 文字列を想定
  - スカラー: shape `()`
  - ベクトル: shape `(N,)`
  - 画像: shape `(H,W)` または `(H,W,C)`
  - 動画: shape `(T,H,W,C)`
- `step` は **その瞬間の** `int(self.step) * multiplier` で固定される

便利メソッド（中身は全部 `add`）:

```python
logger.scalar('loss', 0.1)
logger.vector('hist', np.zeros(100))
logger.image('img', np.zeros((64, 64, 3), np.uint8))
logger.video('vid', np.zeros((10, 64, 64, 3), np.uint8))
logger.text('note', 'hello')
```

#### `write()`

```python
def write(self):
  if not self._metrics:
    return
  for output in self.outputs:
    output(tuple(self._metrics))   # 全バックエンドに同じ内容を渡す
  self._metrics.clear()            # バッファを空にする
```

- バッファが空なら何もしない
- **登録した全 output に同じメトリクスを渡す**（1回の `write` でターミナルにも JSONL にも出る）
- 書き終わったらバッファをクリア

#### `close()`

終了時に残りを `write()` し、非同期出力の完了を待つ。

### 7.4 DreamerV3 での実際の流れ

`make_logger()` が output を組み立て、`train.py` が使う。

#### 組み立て（`main.py`）

```python
outputs = []
# 常にターミナルへ（filter で表示を絞る）
outputs.append(elements.logger.TerminalOutput(config.logger.filter, 'Agent'))

for output in config.logger.outputs:   # 例: [jsonl, scope]
  if output == 'jsonl':
    outputs.append(elements.logger.JSONLOutput(logdir, 'metrics.jsonl'))
    outputs.append(elements.logger.JSONLOutput(
        logdir, 'scores.jsonl', 'episode/score'))  # score だけ
  elif output == 'scope':
    outputs.append(elements.logger.ScopeOutput(elements.Path(logdir)))
  # ... tensorboard / wandb / expa
```

`configs.yaml` の defaults:

```yaml
logger:
  outputs: [jsonl, scope]
  filter: 'score|length|fps|ratio|train/loss/|train/rand/'
```

- `outputs` … ファイル系バックエンド（ターミナルは常時追加）
- `filter` … **TerminalOutput だけ** に渡る正規表現。画面がうるさくならないように指標名を絞る

#### 利用（`train.py` のイメージ）

```python
# エピソード終了時: バッファに入れるだけ
logger.add({'score': result['score'], 'length': result['length']},
           prefix='episode')

# 定期ログ（log_every 秒ごと）:
logger.add(train_agg.result())                 # train/loss/... など
logger.add(epstats.result(), prefix='epstats')
logger.add({'fps/policy': policy_fps.result()})
logger.write()                                 # ← ここで初めて一斉出力
```

具体的なタイムライン例:

```
step=100  episode 終了 → add(episode/score=5)
step=250  episode 終了 → add(episode/score=8)
step=300  should_log → add(fps/...), write()
           → Terminal に episode/score, fps などがまとめて表示
           → metrics.jsonl に1行（または複数 step 分）追記
           → scores.jsonl には episode/score だけ
```

### 7.5 出力バックエンド一覧

どれも「`(step, name, value)` のタプル列を受け取る callable」です。

| クラス | 何をするか | Dreamer での典型 |
|--------|------------|------------------|
| `TerminalOutput(pattern, name)` | スカラーをターミナル表示。`pattern` で名前をフィルタ | 常時。`filter` が pattern |
| `JSONLOutput(logdir, filename, pattern)` | スカラーを JSON Lines 追記（非同期） | `metrics.jsonl`（全部）、`scores.jsonl`（`episode/score` のみ） |
| `ScopeOutput(logdir)` | Scope ビューア用（非同期） | README の `python -m scope.viewer` |
| `TensorBoardOutput(logdir, fps)` | TB イベントファイル（非同期） | `logger.outputs` に `tensorboard` を足す |
| `WandBOutput(name)` | Weights & Biases へ送信 | `logger.outputs` に `wandb` |
| `MLFlowOutput` | MLFlow へ送信 | この repo の `make_logger` では未配線 |
| `ExpaOutput` | 内部実験用 | 通常は使わない |

#### TerminalOutput の具体例

```python
TerminalOutput(pattern='score|length|fps', name='Agent')
```

`write()` 時のターミナルイメージ:

```
--------------------[Agent Step 12_800]--------------------
Metrics filtered by: 'score|length|fps'
episode/score 12.5 / episode/length 400 / fps/policy 180
```

- `pattern` にマッチしない `train/loss/dyn` などは **画面に出ない**
- ただし JSONL 側（pattern が `.*` のまま）には書かれる

#### JSONLOutput の具体例

`metrics.jsonl` の1行イメージ:

```json
{"step": 12800, "episode/score": 12.5, "episode/length": 400.0, "fps/policy": 180.0}
```

`scores.jsonl` は第3引数 `pattern='episode/score'` なので、だいたい:

```json
{"step": 12800, "episode/score": 12.5}
```

pandas などで後から読みやすい形式です。

#### AsyncOutput（裏側）

`JSONLOutput` / `TensorBoardOutput` / `ScopeOutput` は `AsyncOutput` を継承しています。

- `write()` から呼ばれた実処理を **別スレッド** で実行
- 学習ループをディスク I/O やクラウド書き込みで止めにくくする
- `logger.close()` → `output.wait()` で未完了の書き込みを待つ

### 7.6 `multiplier` の意味（具体例）

```python
# Atari: action repeat = 4
step = Counter()          # Driver が env.step するたびに +1
multiplier = 4
logger = Logger(step, outputs, multiplier)

step.increment()          # Counter は 1
logger.add({'score': 1})  # 記録される step は 1 * 4 = 4
```

ログ上の横軸を「エージェントが選んだ行動回数」ではなく、**環境が内部で進めたフレーム数に近い値**に揃えるためのものです。repeat が無い環境（Crafter など）では `multiplier=1` のままです。

### 7.7 よくある誤解

| 誤解 | 実際 |
|------|------|
| `add` でファイルに書かれる | いいえ。**バッファに溜まるだけ**。`write` が書き出し |
| `Logger` がファイル形式を決める | いいえ。**outputs リストの各クラス**が決める |
| `filter` が全出力に効く | いいえ。`main.py` では **TerminalOutput だけ** |
| `scores.jsonl` と `metrics.jsonl` は別 Logger | いいえ。**同じ Logger** に JSONLOutput を2つ登録しているだけ |
| step は `add` のたびに自動で増える | いいえ。`Counter.increment()` は **Driver 側**が行う |

### 7.8 理解チェック（Logger）

- [ ] `add` と `write` の役割の違いを説明できる
- [ ] `prefix='episode'` でキー名がどう変わるか言える
- [ ] `make_logger` でターミナルが「常に」追加される理由がわかる
- [ ] `metrics.jsonl` と `scores.jsonl` の違い（pattern）を説明できる
- [ ] `multiplier` が何のための倍率か言える

---

## 参考

- 公式 README: https://github.com/danijar/elements
- ソース（同梱）: `elements/elements/logger.py`
- 組み立て: `dreamerv3/main.py` の `make_logger`
- 利用例: `embodied/run/train.py`
- 実験基盤の読み方: `CODE_GUIDE.md` §4
