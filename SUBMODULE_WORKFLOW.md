# 自前リポジトリ + dreamerv3 submodule 運用ガイド

他の世界モデル実験にこのプロジェクトのインフラ（環境・Replay・学習ループ・ログ）を使い回すための手順書。

方針: **dreamerv3 を submodule として固定し、自前モデルは submodule の外に置く。**

---

## 0. ゴール像

```
my-wm-lab/                          # 自前リポジトリ（研究の本体）
├── third_party/
│   └── dreamerv3/                  # git submodule（upstream 追従用）
│       ├── dreamerv3/              # Agent / configs / main（DreamerV3 本体）
│       ├── embodied/               # 学習ループ・Env・Replay（触らない）
│       ├── elements/               # 設定・Logger・Checkpoint
│       ├── SUBMODULE_WORKFLOW.md   # 本ガイド（人間向け）
│       └── .cursor/skills/         # AI 用 skills（submodule 内に同梱）
│           ├── connect-agent/SKILL.md
│           ├── change-algo-or-env/SKILL.md
│           └── add-env/SKILL.md
├── models/
│   ├── infant_wm/                  # 自前世界モデル A
│   │   ├── __init__.py
│   │   ├── agent.py                # embodied.jax.Agent（または embodied.Agent）を実装
│   │   ├── dynamics.py             # Encoder / Dynamics / Decoder など
│   │   └── configs.yaml            # agent ブロック中心のモデル固有設定
│   └── another_wm/                 # 自前世界モデル B（必要なら）
│       └── ...
├── configs/
│   ├── protocol.yaml               # 全モデル共通の実験条件（steps, envs, logger など）
│   └── tasks.yaml                  # タスク別設定（crafter 等）を必要なら集約
├── run.py                          # 薄いエントリポイント（make_agent 分岐）
├── requirements.txt
└── README.md
```

**境界**

| 層 | 置き場所 | 方針 |
|----|----------|------|
| 学習ループ・Env・Replay・Logger | `third_party/dreamerv3/embodied/` | 原則触らない |
| DreamerV3 ベースライン | `third_party/dreamerv3/dreamerv3/` | 比較用に残す。直接書き換えない |
| 自前世界モデル | `models/<name>/` | ここに実装を集約 |
| モデル差し替え | `run.py` の `make_agent` | ここだけが配線 |
| AI 作業手順 | `third_party/dreamerv3/.cursor/skills/*/SKILL.md` | インフラ手順は submodule に同梱（§13） |

---

## 1. やることチェックリスト（概要）

- [ ] 自前リポジトリを作る
- [ ] dreamerv3 を submodule として追加する
- [ ] 依存関係をインストールする
- [ ] インフラだけの動作確認（`random_agent`）
- [ ] `run.py` を書き、`make_agent` を分岐できるようにする
- [ ] `models/<name>/` に Agent と設定を置く
- [ ] 共通プロトコル設定（`configs/protocol.yaml`）を作る
- [ ] 自前モデルで短い学習を回してログを確認する
- [ ] （任意）DreamerV3 と並べて比較する手順を固定する
- [ ] **dreamerv3 submodule 内**の `.cursor/skills/` に下記3つの skill を作成する（詳細は §13）
  - [ ] `connect-agent` … 他エージェントをこの基盤につなぐ
  - [ ] `change-algo-or-env` … アルゴのみ / アルゴ+環境 などのケース別作業
  - [ ] `add-env` … 新環境追加

---

## 2. リポジトリセットアップ

### 2.1 自前リポジトリを作る

```sh
mkdir -p ~/path/to/my-wm-lab
cd ~/path/to/my-wm-lab
git init
mkdir -p third_party models configs
```

### 2.2 dreamerv3 を submodule として追加する

upstream を追従するなら公式リポジトリ、今の作業コピーを使うならその URL / パスを指定する。

```sh
# 例: 公式を追従する場合
git submodule add https://github.com/danijar/dreamerv3.git third_party/dreamerv3

# または、既にクローン済みのこのリポジトリを登録する場合
# git submodule add <your-fork-or-local-remote-url> third_party/dreamerv3

git submodule update --init --recursive
```

クローン後に他マシンで取る場合:

```sh
git clone --recurse-submodules <my-wm-lab-url>
# または
git clone <my-wm-lab-url>
cd my-wm-lab
git submodule update --init --recursive
```

### 2.3 依存関係を入れる

```sh
# JAX は環境に合わせて先に入れる（CUDA / CPU）
pip install -U -r third_party/dreamerv3/requirements.txt
pip install -e third_party/dreamerv3
# elements が submodule 内にある場合は、必要に応じて
# pip install -e third_party/dreamerv3/elements
```

`PYTHONPATH` で済ませる方法もあるが、`pip install -e` の方が import が安定する。

---

## 3. インフラ動作確認（モデル実装の前に必ずやる）

submodule 側の既存エントリで、環境収集・ログ・チェックポイントだけ通す。

```sh
python third_party/dreamerv3/dreamerv3/main.py \
  --logdir ~/logdir/infra_test/{timestamp} \
  --configs debug \
  --random_agent True \
  --run.steps 1000
```

確認すること:

- [ ] `logdir` に `config.yaml` が保存される
- [ ] `metrics.jsonl` / `scores.jsonl` が書かれる
- [ ] エラーなく終了する

ここが通れば、以降の作業は「Agent 契約を満たす実装」に集中できる。

---

## 4. 薄いエントリポイント `run.py` を作る

方針: dreamerv3 の `main.py` を**コピーして最小改変**するか、`make_*` を再利用して `make_agent` だけ差し替える。

### 4.1 推奨: `make_agent` だけ分岐

`run.py` でやること:

1. `sys.path` に `third_party/dreamerv3` と自前ルートを入れる（`pip install -e` 済みなら不要な場合あり）
2. dreamerv3 の設定読み込み・`make_env` / `make_replay` / `make_stream` / `make_logger` を再利用
3. `config.method`（または同等キー）で Agent クラスを選ぶ
4. `embodied.run.train` 等を呼ぶ

分岐のイメージ:

```python
AGENTS = {
    'dreamerv3': ('dreamerv3.agent', 'Agent'),
    'infant_wm': ('models.infant_wm.agent', 'Agent'),
}

def make_agent(config):
    module_path, cls_name = AGENTS[config.method]
    Agent = getattr(importlib.import_module(module_path), cls_name)
    # 以降は dreamerv3.main.make_agent と同様:
    # ダミー env から obs/act space を取り、Agent(...) を返す
    ...
```

### 4.2 設定の重ね方

コマンドライン例:

```sh
python run.py \
  --logdir ~/logdir/infant_wm/{timestamp} \
  --configs protocol crafter infant_wm \
  --method infant_wm
```

優先順位のイメージ（後ろが勝つ）:

1. dreamerv3 の `defaults`
2. 共通プロトコル（`protocol`）
3. タスク（`crafter` など）
4. モデル固有（`infant_wm`）
5. CLI の個別フラグ（`--run.train_ratio 32` など）

実装メモ:

- 最初は dreamerv3 の `configs.yaml` を読み、自前の YAML を `config.update(...)` で重ねる
- または自前 `configs/*.yaml` に必要なブロックだけ切り出す

---

## 5. 自前モデル `models/<name>/` の実装

### 5.1 満たすべき Agent 契約

最低限、次を実装する（`embodied/core/base.py`）:

| メソッド | 役割 |
|----------|------|
| `init_policy` / `init_train` / `init_report` | carry の初期化 |
| `policy(carry, obs, mode)` | 行動選択 |
| `train(carry, data)` | 勾配更新 |
| `report(carry, data)` | 追加メトリクス |
| `save` / `load` | チェックポイント |

JAX を使う場合は `embodied.jax.Agent` を継承すると、JIT・デバイス配置・ckpt を流用できる。

DreamerV3 流に載せる場合、追加で意識するもの:

| 項目 | 意味 |
|------|------|
| `ext_space` | Replay バッチに載せる追加キー（carry 状態など） |
| `policy_keys` | 推論に必要なパラメータ名の正規表現 |
| `replay_context` | 系列の先頭コンテキスト長（モデル依存） |

### 5.2 ファイル分割の目安

```
models/infant_wm/
├── agent.py        # 損失・policy・train（配線）
├── dynamics.py     # 世界モデル本体
└── configs.yaml    # method / replay_context / agent: {...}
```

DreamerV3 の対応関係:

- `dreamerv3/agent.py` → `models/<name>/agent.py`
- `dreamerv3/rssm.py` → `models/<name>/dynamics.py`（名前は任意）

### 5.3 モデル固有 `configs.yaml` の例

```yaml
infant_wm:
  method: infant_wm
  replay_context: 1          # モデルの carry 要件に合わせて変更
  agent:
    # ネットワーク・損失・opt などモデル固有のみ
    ...
```

`run` / `logger` / `env` / `task` は共通側（`protocol` / タスク設定）に寄せる。

---

## 6. 共通プロトコル設定

`configs/protocol.yaml` に、モデル比較で揃えたいものを置く。

揃えると効果が大きいもの:

1. 指標名（`episode/score`, `episode/length`）
2. logdir レイアウト（`config.yaml`, `metrics.jsonl`, `ckpt/`）
3. Env ラッパ（画像サイズ・action repeat・dtype）
4. `run` ブロック（`steps`, `train_ratio`, `envs`, `log_every`, `eval_*`）
5. obs / act のキー規約（`is_first` / `is_last` / `is_terminal`, `reset`）

モデルごとに変えてよいもの:

- ネットワーク・損失・想像ホライズン・optimizer
- `replay_context` / `ext_space`
- `agent:` 以下のハイパーパラメータ

---

## 7. 短い学習で通し確認

```sh
python run.py \
  --logdir ~/logdir/infant_wm_smoke/{timestamp} \
  --configs protocol debug infant_wm \
  --method infant_wm \
  --run.steps 2000
```

確認すること:

- [ ] Agent が import できる
- [ ] `policy` → Replay → `train` が回る
- [ ] ログに `episode/score` などが出る
- [ ] チェックポイントが保存・再開できる（任意）

その後、本番条件（例: `--configs protocol crafter infant_wm`）へ上げる。

---

## 8. DreamerV3 との比較実験

同じプロトコルでベースラインを回す:

```sh
# 自前モデル
python run.py --configs protocol crafter infant_wm --method infant_wm \
  --logdir ~/logdir/crafter/infant_wm/{timestamp}

# DreamerV3（同じ protocol / task）
python run.py --configs protocol crafter dreamerv3 --method dreamerv3 \
  --logdir ~/logdir/crafter/dreamerv3/{timestamp}
```

比較時のルール:

- **task / envs / steps / train_ratio / eval 条件は同一**
- logdir に `method` 名が分かるようにする（`plot.py` が method を読む）
- 結果比較は dreamerv3 付属の `plot.py` や Scope / TensorBoard を流用

---

## 9. submodule の日常運用

### upstream を取り込む

```sh
cd third_party/dreamerv3
git fetch origin
git checkout <tag-or-commit>   # 実験再現のため、追従はコミット固定が安全
cd ../..
git add third_party/dreamerv3
git commit -m "Bump dreamerv3 submodule"
```

### やってはいけないこと

- submodule 内の `embodied/run/*` や `driver.py` をモデル都合で直接改変する
- 自前モデルの本体を `third_party/dreamerv3/dreamerv3/` に書き込む
- submodule を追跡せず、コピーだけ置いて更新経路を失う

モデル都合の変更がインフラに必要な場合は:

1. まず `run.py` / 自前ラッパで吸収できないか検討する
2. どうしても必要なら、fork した dreamerv3 を submodule 先にし、差分を最小にする

---

## 10. 作業順序（最短パス）

1. **リポジトリ作成 + submodule 追加 + install**
2. **`random_agent` でインフラ確認**
3. **`run.py` + `AGENTS` 分岐（最初は `dreamerv3` だけ）**
4. **`method=dreamerv3` で既存 Agent が自前 `run.py` から動くことを確認**
5. **`models/infant_wm/` のスケルトン（ダミー loss でも可）を入れる**
6. **debug 設定で smoke test**
7. **世界モデル本体を実装し、protocol 固定で本実験**

---

## 11. 触る / 触らないファイル早見表

| 触る | 触らない（原則） |
|------|------------------|
| `run.py` | `embodied/run/train.py` |
| `models/**` | `embodied/core/driver.py` |
| `configs/protocol.yaml` 等 | `embodied/core/replay.py`（設定だけで足りる範囲） |
| （必要時）`make_env` の suite 追加用ラッパ | DreamerV3 の損失ロジック（ベースライン比較用に残す） |

新環境を足す場合のみ:

- `embodied/envs/<suite>.py`（または自前 env アダプタ）
- `make_env` の suite 辞書
- `configs` の `env.<suite>` / `task`

---

## 12. 完了の定義

次を満たしたら「使い回し基盤ができている」と判断してよい。

1. dreamerv3 が submodule として固定されている
2. 自前コードが submodule 外にあり、upstream 更新と衝突しにくい
3. `run.py` から `method` で Agent を切り替えられる
4. 同一 `protocol` で複数モデルを同じタスクに流せる
5. ログ・ckpt の形式が揃い、比較・再開ができる
6. （推奨）§13 の3 skills が **dreamerv3 submodule 内**の `.cursor/skills/` にあり、AI が同じ手順を再現できる

---

## 参考（このリポジトリ内）

- コード全体の地図: `CODE_GUIDE.md`（特に §4 統一実験）
- Agent / Env 契約: `embodied/core/base.py`
- 既存エントリ: `dreamerv3/main.py`
- 既存ハイパーパラメータ: `dreamerv3/configs.yaml`

---

## 13. AI 用 skills（dreamerv3 submodule 内）を作る手順

このドキュメント（人間向け運用ガイド）に加え、**Cursor などの AI エージェントが同じ作業を再現できる skill** を置く。

**置き場所の方針: skills は自前親リポジトリではなく、dreamerv3（submodule）側に同梱する。**

理由:

- インフラの使い方は dreamerv3 側の知識であり、モデル実装（親リポジトリ）とは分離できる
- submodule を別実験リポジトリに再利用しても、同じ skills が付いてくる
- 本ファイル（`SUBMODULE_WORKFLOW.md`）と同じリポジトリで版管理できる

skill は「何をするか」だけでなく、**どのファイルを触り、どの順で確認し、何をしてはいけないか** まで書く。本書の §2〜§12 が一次情報、skills はそれをケース別に実行可能な形にしたもの、という関係にする。

### 13.1 置き場所と共通フォーマット

**置き場所（dreamerv3 リポジトリ＝submodule のルート）**

```
third_party/dreamerv3/              # または、このリポジトリ単体で開いているときのルート
├── SUBMODULE_WORKFLOW.md
└── .cursor/skills/
    ├── connect-agent/
    │   └── SKILL.md
    ├── change-algo-or-env/
    │   └── SKILL.md
    └── add-env/
        └── SKILL.md
```

今この作業リポジトリ（dreamerv3）で作る場合のパスは単に:

```
.cursor/skills/<name>/SKILL.md
```

- **推奨:** dreamerv3 内の `.cursor/skills/`（本方針）
- 個人横断だけなら `~/.cursor/skills/` でも可（ただし submodule 再利用では共有されない）
- `~/.cursor/skills-cursor/` には置かない（Cursor 内蔵用）
- 親リポジトリ（`my-wm-lab`）の `.cursor/skills/` には、インフラ手順の正本を置かない（重複・分岐の原因になる）

**Cursor が skill を拾う条件（重要）**

| ワークスペースの開き方 | dreamerv3 内 skills |
|------------------------|---------------------|
| dreamerv3 リポジトリをルートで開く | そのまま有効（`.cursor/skills/`） |
| 親リポジトリ（`my-wm-lab`）をルートで開く | ルートの `.cursor/skills/` が主。submodule 内 skills が自動で見えない場合がある |

親をルートで開く運用なら、次のいずれかで吸収する（skill 作成時に README にも書く）:

1. **マルチルート / dreamerv3 フォルダをワークスペースに含める**
2. **親から symlink**（正本は submodule 側のまま）:

```sh
# my-wm-lab にて（例）
mkdir -p .cursor/skills
ln -s ../../third_party/dreamerv3/.cursor/skills/connect-agent .cursor/skills/connect-agent
ln -s ../../third_party/dreamerv3/.cursor/skills/change-algo-or-env .cursor/skills/change-algo-or-env
ln -s ../../third_party/dreamerv3/.cursor/skills/add-env .cursor/skills/add-env
```

3. エージェントに「`third_party/dreamerv3/.cursor/skills/.../SKILL.md` を Read してから作業せよ」と親側の短いルールで指示する

単体の `skills.md` 1ファイルでも「手順の正本」としては可だが、Cursor の Agent Skills として自動適用させるなら **ディレクトリ + `SKILL.md`（YAML frontmatter 付き）** が必要。本ガイドでは後者を正とする。

**各 `SKILL.md` の骨格**

```markdown
---
name: skill-name
description: >-
  WHAT（何をするか）。Use when WHEN（いつ使うか、トリガー語句）。
---

# タイトル

## When to use
## Prerequisites
## Instructions（手順・チェックリスト）
## Do not
## Verification（完了条件）
## References（読むファイルへのパス）
```

**description の書き方**

- 三人称で書く（エージェントの system prompt に載る）
- WHAT + WHEN を両方入れる
- トリガー語句を具体的に（例: 「新しい世界モデル」「Agent 接続」「環境追加」「algorithm only」）

**パスの書き方（skill 本文）**

skills は submodule 内にあるが、作業対象は親リポジトリも含む。次を skill 冒頭の Prerequisites に固定する:

- **dreamerv3 ルート** = skill があるリポジトリ（例: `third_party/dreamerv3/` またはワークスペースが dreamerv3 のとき `.`）
- **実験ルート** = 自前モデルがある親（例: `my-wm-lab/`）。親が無い場合は dreamerv3 単体作業と明記
- 参照例:
  - 契約: `embodied/core/base.py`（dreamerv3 ルート相対）
  - モデル: `models/<name>/agent.py`（実験ルート相対）
  - 配線: `run.py`（実験ルート相対）

**作成時の共通ルール**

1. インフラ手順の正本は submodule 内 skills。親にコピーして分岐させない
2. submodule 内の学習ループ実装は原則「読む・設定で使う」まで。**改変は例外として明示**する
3. 既存コメント・既存 API を勝手に消さない旨を skill にも書いておく
4. テスト実行時はコンテナ ID 等、チーム規約があれば skill の Prerequisites に書く
5. skill 本文は手順中心。長い理論は `SUBMODULE_WORKFLOW.md` / `CODE_GUIDE.md` へのリンクに逃す
6. 最初は `disable-model-invocation: true` でもよい（明示呼び出しのみ）。慣れたら外して自動適用してもよい

**作成の作業順**

1. 本ファイル（`SUBMODULE_WORKFLOW.md`）と `CODE_GUIDE.md` §4 を一次ソースにする
2. 下表の3 skill について、それぞれ「触るファイル一覧」「手順」「禁止事項」「検証コマンド」を埋める
3. **dreamerv3 ルート**に `.cursor/skills/<name>/SKILL.md` を作成する
4. （親リポジトリ運用なら）symlink またはワークスペース設定で skill を見えるようにする
5. エージェントに skill 名を指定して、ダミー変更（例: debug + random_agent）で手順が通るか試す
6. 抜けていた境界（`replay_context`, `ext_space`, `wrap_env` など）を skill に追記して固定する

| skill 名（例） | 目的 |
|----------------|------|
| `connect-agent` | 既存の別アルゴリズム / 世界モデルをこの実験基盤に接続する |
| `change-algo-or-env` | 「アルゴのみ」「環境のみ」「両方」などケース別に作業を分岐する |
| `add-env` | 新しい環境スイートを追加する |

---

### 13.2 Skill A: `connect-agent`（他エージェントをここにつなぐ）

**作るファイル:** `third_party/dreamerv3/.cursor/skills/connect-agent/SKILL.md`  
（dreamerv3 をルートで開いているときは `.cursor/skills/connect-agent/SKILL.md`）

**description に入れるトリガー例**

- 「新しい Agent を接続」「世界モデルを差し替え」「`models/` にエージェントを追加」「DreamerV3 以外を train したい」

**skill に必ず書く作業内容（詳細）**

#### A-1. 事前確認

- [ ] `third_party/dreamerv3` が submodule として存在し、`pip install -e` 済み
- [ ] `python .../main.py --configs debug --random_agent True --run.steps 1000` が通る
- [ ] `run.py` がある（無ければ本ファイル §4 に従って作る）
- [ ] 接続したいアルゴリズムの入力要件（観測キー、行動の離散/連続、系列長、必要な状態）を洗い出す

#### A-2. 契約の確認（読むだけ）

エージェントに次を読ませる:

| 読むもの | 目的 |
|----------|------|
| `third_party/dreamerv3/embodied/core/base.py` | `Agent` / `Env` の最小契約 |
| `third_party/dreamerv3/dreamerv3/agent.py` | 実装例（`policy` / `train` / `ext_space`） |
| `third_party/dreamerv3/embodied/jax/agent.py` | JAX 利用時のラッパ前提 |
| `run.py`（自前） | `make_agent` の差し替え点 |
| `configs/protocol.yaml` | 揃える実験条件 |

満たすべきメソッド:

- `init_policy` / `init_train` / `init_report`
- `policy(carry, obs, mode) -> carry, act, out`
- `train(carry, data) -> carry, out, metrics`
- `report(carry, data) -> carry, metrics`
- `save` / `load`

観測・行動の規約:

- obs に `is_first`, `is_last`, `is_terminal`（よくあるのは `reward`, `image`）
- `log/` 始まりのキーは Agent が消費しない
- act に `reset` は含めない（Driver / Env 側）。Agent の `act_space` からは除外済み想定

#### A-3. 実装の置き場所

```
models/<method_name>/
├── __init__.py
├── agent.py          # Agent 実装
├── dynamics.py       # 任意（世界モデル本体）
└── configs.yaml      # method / replay_context / agent: ...
```

- submodule の `dreamerv3/agent.py` は**書き換えない**（ベースライン比較用）
- JAX なら `embodied.jax.Agent`、そうでなければ `embodied.Agent` を継承する旨を明記

#### A-4. 配線

1. `models/<method_name>/configs.yaml` に `method: <method_name>` と `agent:` ブロックを書く
2. `run.py` の `AGENTS`（または同等）に `(module, class)` を登録する
3. 設定の読み込みで自前 YAML を `config.update` できるようにする
4. `replay_context` / `ext_space` / `policy_keys` が必要なら Agent 側と configs の両方に書く

#### A-5. 指標・ログの揃え

- `episode/score`, `episode/length` を壊さない
- 学習メトリクスは `train/loss/...` など既存フィルタ（`logger.filter`）に載る名前を推奨
- logdir に method 名が分かるようにする

#### A-6. 検証手順（skill にコマンド例を書く）

```sh
# 1) 接続した Agent の smoke test
python run.py \
  --logdir ~/logdir/<method>_smoke/{timestamp} \
  --configs protocol debug <method_name> \
  --method <method_name> \
  --run.steps 2000

# 2) logdir に config.yaml / metrics.jsonl が出ること
# 3) 必要なら同一 protocol で dreamerv3 と比較起動例も書く
```

#### A-7. Do not（禁止事項として skill に明記）

- `embodied/run/train.py` や `driver.py` を Agent 都合で改変しない
- 新 Agent を submodule 内に置かない
- 既存コメントを整理目的で削除しない
- プロトコル（steps / envs / train_ratio）をモデル固有 YAML に散らさない（`protocol.yaml` へ）

#### A-8. 完了条件

- [ ] `--method <name>` で新 Agent が起動する
- [ ] debug 設定で train ループが回る
- [ ] ログと ckpt の形式が既存と揃っている
- [ ] submodule にモデル本体の差分が出ていない

---

### 13.3 Skill B: `change-algo-or-env`（ケース別の作業分岐）

**作るファイル:** `third_party/dreamerv3/.cursor/skills/change-algo-or-env/SKILL.md`  
（dreamerv3 ルートでは `.cursor/skills/change-algo-or-env/SKILL.md`）

**description に入れるトリガー例**

- 「アルゴリズムだけ変えたい」「環境だけ変えたい」「モデルとタスクを両方変えたい」「何を触ればいいか場合分け」

**skill の冒頭で必ずやること**

ユーザーの依頼を次のケースに分類してから着手する。曖昧なら質問する。

| ケース | 典型リクエスト | 主に触る場所 | 触らない場所 |
|--------|----------------|--------------|--------------|
| **A. アルゴリズムのみ** | 同じ Crafter で別世界モデル | `models/`, `run.py` の Agent 分岐, モデル用 configs | `make_env`, 既存 env ラッパ, `protocol` の task 以外 |
| **B. 環境のみ** | 同じ Agent で別タスク / 新スイート | env アダプタ, `make_env` 登録, `env.*` / `task` 設定 | `models/*/agent.py` の損失ロジック |
| **C. アルゴリズム + 環境** | 新モデルを新タスクで回す | A と B の両方。**順序は B→A または インフラ確認→Env→Agent** | submodule の学習ループ本体 |
| **D. プロトコルのみ** | ステップ数・env 数・ログ間隔だけ変更 | `configs/protocol.yaml` または CLI `--run.*` | Agent / Env 実装 |
| **E. ハイパーパラメータのみ** | lr, batch, imag_length など | 該当モデルの `configs.yaml` / CLI | ネットワーク構造ファイル（不要なら） |

以下、各ケースで skill に書く詳細手順のテンプレ。

#### ケース A: アルゴリズムのみ変える

1. Skill `connect-agent` の手順に従う（またはそこへ誘導）
2. **task / env / run は既存のまま**（例: `--configs protocol crafter <new_method>`）
3. 変更チェックリスト:
   - [ ] `models/<new>/agent.py`（と dynamics 等）
   - [ ] `models/<new>/configs.yaml`（`method`, `agent`, 必要なら `replay_context`）
   - [ ] `run.py` の Agent 登録
4. 比較実験するなら同一 `protocol` + 同一 `task` で旧 method と新 method を並べる
5. 検証: debug smoke → 本番 steps

#### ケース B: 環境のみ変える

1. 既存スイート（`crafter`, `atari`, …）で足りるなら **configs の `task` / `env.<suite>` だけ**変える
2. 足りなければ Skill `add-env` に誘導してスイート追加
3. 変更チェックリスト:
   - [ ] `task: <suite>_<name>`
   - [ ] `env.<suite>` の size / repeat 等
   - [ ] （新スイートなら）アダプタ + `make_env` 登録
4. Agent は触らない。ただし観測空間が変わって Agent が前提とするキー（例: `image`）が無い場合は、**環境側で揃えるか、Agent 側の対応が必要か**を skill に分岐として書く
5. 検証: 既存 `--method` のまま `--configs debug` 相当で短時間学習

#### ケース C: アルゴリズム + 環境

推奨順序（skill に固定して書く）:

1. `random_agent` + **新環境**（または既存タスク）でインフラと Env だけ確認
2. **既存 Agent（dreamerv3）** + 新環境で短時間（任意だが切り分けに有効）
3. **新 Agent** + dummy/debug 環境で Agent 単体確認
4. **新 Agent** + **新環境** で結合
5. `protocol` を固定して本実験

変更チェックリスト:

- [ ] Env: `add-env` 相当が完了している
- [ ] Agent: `connect-agent` 相当が完了している
- [ ] `replay_context` / batch 長が新モデルと新観測に耐える
- [ ] ログ指標名が比較可能なまま

#### ケース D: プロトコルのみ

- 触る: `configs/protocol.yaml`, または CLI の `--run.steps`, `--run.envs`, `--run.train_ratio`, `--run.log_every` など
- 禁止: モデルコードを「ついでに」リファクタしない
- 検証: 同じ method/task で steps だけ短い smoke

#### ケース E: ハイパーパラメータのみ

- 触る: `models/<method>/configs.yaml` の `agent:` や batch 系
- 記録: logdir の `config.yaml` に反映されることを確認
- 禁止: 再現性のため、コードにマジックナンバーを埋め込まない（設定へ）

#### ケース判定フロー（skill 本文用）

```
依頼内容
  ├─ 損失・ネットワーク・世界モデルの話が中心 → A（必要なら connect-agent）
  ├─ タスク名・観測・行動・新シミュレータ → B（必要なら add-env）
  ├─ 両方明示 → C（Env 確認 → Agent → 結合）
  ├─ steps / envs / ログ間隔だけ → D
  └─ lr / batch / imag_length だけ → E
```

#### Do not / Verification（ケース共通）

- ケース A で env 実装をいじらない / ケース B で損失をいじらない、を明記
- 各ケースの完了条件を「起動コマンド + 見るファイル」で書く
- 迷ったら `SUBMODULE_WORKFLOW.md` の §11（触る/触らない）に戻る旨を書く

---

### 13.4 Skill C: `add-env`（環境を新しく追加する）

**作るファイル:** `third_party/dreamerv3/.cursor/skills/add-env/SKILL.md`  
（dreamerv3 ルートでは `.cursor/skills/add-env/SKILL.md`）

**description に入れるトリガー例**

- 「新しい環境を追加」「env スイートを足す」「`make_env` に登録」「独自シミュレータを繋ぐ」

**skill に必ず書く作業内容（詳細）**

#### C-1. 方針（どこに置くか）

推奨（submodule を汚さない）:

```
envs/                     # 自前リポジトリ直下
└── my_suite.py           # embodied.Env アダプタ
```

`run.py` の `make_env`（dreamerv3 の `make_env` をコピー／拡張した版）の suite 辞書に登録する。

やむを得ず submodule 内に置く場合は、fork + submodule 先の差分として最小限にし、skill に「非推奨」と書く。

#### C-2. Env 契約（実装チェックリスト）

参考実装: `third_party/dreamerv3/embodied/envs/crafter.py`  
契約: `third_party/dreamerv3/embodied/core/base.py` の `Env`

- [ ] `obs_space`: 少なくとも `is_first`, `is_last`, `is_terminal`
- [ ] よく使う: `reward`, `image`（uint8 HxWxC など）
- [ ] ログ専用は `log/` プレフィックス（Agent は見ない）
- [ ] `act_space`: 行動キー + `reset`（bool）
- [ ] `step(action) -> obs dict`（キーは `obs_space` と一致）
- [ ] `close()`（必要なら）

`task` 名の規約: `{suite}_{task}`（例: `crafter_reward` → suite=`crafter`, task=`reward`）

#### C-3. ラッパ

既存の `wrap_env` を通す（NormalizeAction / UnifyDtypes / CheckSpaces / ClipAction）。  
特殊前処理が必要なら、自前ラッパを `wrap_env` の前後に足す手順を skill に書く（共通化を優先）。

#### C-4. 登録手順

1. アダプタクラスを実装（`envs/<suite>.py` または同等）
2. `run.py` の `make_env` の `ctor` 辞書に suite を追加  
   例: `'mysuite': 'envs.mysuite:MySuite'`
3. 設定に追加:
   - `env.mysuite: {size: [...], ...}`
   - タスクブロック例: `mysuite_demo: {task: mysuite_demo, run: {...}}`
4. 依存パッケージを `requirements.txt` に追加
5. （任意）`configs/tasks.yaml` に集約

#### C-5. 検証

```sh
# インフラ + 新環境（学習なし／ランダム）
python run.py \
  --logdir ~/logdir/env_smoke/{timestamp} \
  --configs debug \
  --task mysuite_demo \
  --random_agent True \
  --run.steps 1000
```

確認:

- [ ] reset / step が例外なく回る
- [ ] `obs_space` / `act_space` が起動ログに期待どおり出る
- [ ] エピソード終了で `is_last` が立ち、`episode/score` がログに出る
- [ ] 連続行動なら Normalize/Clip 後も空間内

その後、本番 Agent で短い学習:

```sh
python run.py \
  --configs protocol mysuite_demo <method> \
  --method <method> \
  --run.steps 2000
```

#### C-6. Do not

- 既存スイートの挙動を壊す共通ラッパ変更を、説明なしに入れない
- Agent の損失を「環境追加」チケットで同時変更しない（ケース C なら `change-algo-or-env` へ）
- `log/` 以外のキーをログ専用用途で増やして Agent 入力を汚染しない

#### C-7. 完了条件

- [ ] `--task <suite>_...` で環境が作れる
- [ ] `random_agent` で収集・ログが通る
- [ ] 少なくとも1つの Agent で短時間 `train` が通る
- [ ] 設定例と依存パッケージがリポジトリに残っている

---

### 13.5 skills 作成後のメンテナンス

- dreamerv3 submodule を bump したら、契約（`base.py`）や `make_env` の suite 一覧に差分がないか skills の References を見直す
- 実際の接続で詰まった点（例: `ext_space` 不足、画像 dtype）を Verification / Do not に追記する
- 本ファイル（人間向け）を更新したら、対応する skill の Instructions も同じ変更を反映する

### 13.6 skills 作成チェックリスト（この §13 自体の完了条件）

- [ ] dreamerv3 内に `.cursor/skills/connect-agent/SKILL.md` がある（§13.2 の項目をカバー）
- [ ] dreamerv3 内に `.cursor/skills/change-algo-or-env/SKILL.md` がある（ケース A〜E の分岐がある）
- [ ] dreamerv3 内に `.cursor/skills/add-env/SKILL.md` がある（§13.4 の項目をカバー）
- [ ] 各 skill の `description` に WHAT + WHEN がある
- [ ] 各 skill から `SUBMODULE_WORKFLOW.md` / `base.py` / 参考 env への参照がある
- [ ] 親リポジトリをルートで開く場合の見え方（symlink / マルチルート / Read 指示）が文書化されている
- [ ] エージェントに skill を指定して、少なくとも「読むファイル一覧の提示」か「dry-run 計画」が再現できる
