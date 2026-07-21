# DreamerV3 コード理解ガイド

このリポジトリは [DreamerV3](https://arxiv.org/pdf/2301.04104) の再実装です。経験からワールドモデルを学習し、想像上の軌道で Actor-Critic を訓練するモデルベース強化学習アルゴリズムです。

---

## 1. 全体の構造

リポジトリは大きく **アルゴリズム本体 (`dreamerv3/`)** と **汎用 RL インフラ (`embodied/`)** に分かれています。

```
dreamerv3/                    # リポジトリルート
├── dreamerv3/                # DreamerV3 アルゴリズム本体
│   ├── main.py               # エントリポイント（設定・組み立て）
│   ├── agent.py              # World Model + Actor-Critic
│   ├── rssm.py               # RSSM / Encoder / Decoder
│   └── configs.yaml          # 全ハイパーパラメータ
├── embodied/                 # 環境・リプレイ・学習ループなどの枠組み
│   ├── core/                 # Agent/Env 抽象、Driver、Replay など
│   ├── jax/                  # JAX ラッパー（最適化、ネットワーク）
│   ├── run/                  # train / eval / parallel ループ
│   ├── envs/                 # Atari, Crafter, DMC などの環境ラッパ
│   ├── tests/                # 単体テスト
│   └── perf/                 # 性能ベンチマーク
├── scores/                   # ベンチマークスコア関連
├── plot.py                   # 学習曲線プロット
├── baselines.yaml            # ベースライン比較用
├── Dockerfile / requirements.txt
└── README.md
```

### ディレクトリの役割

| 場所 | 役割 |
|------|------|
| `dreamerv3/` | 「何を学習するか」（RSSM・損失・方策） |
| `embodied/run/` | 「どう回すか」（学習ループ・並列化） |
| `embodied/core/` | 「何と接続するか」（Env / Replay / Driver） |
| `embodied/jax/` | 「どう計算するか」（JAX JIT・Optimizer・MLP） |
| `embodied/envs/` | 各環境スイートへのアダプタ |

### 起動の流れ（概略）

```
python dreamerv3/main.py --configs crafter ...
        │
        ▼
  configs.yaml を読み込み・フラグで上書き
        │
        ▼
  script に応じて embodied.run.* を起動
  (train / train_eval / eval_only / parallel ...)
        │
        ├── make_agent()  → dreamerv3.agent.Agent
        ├── make_env()    → embodied.envs.*
        ├── make_replay() → embodied.core.replay.Replay
        ├── make_stream() → バッチ列の生成
        └── make_logger() → メトリクス出力
```

---

## 2. アーキテクチャの構造

### 2.1 レイヤ構成

```
┌─────────────────────────────────────────────────────────┐
│  embodied.run.train (学習ループ)                         │
│    Driver: 環境ステップ ↔ policy                          │
│    Replay ← 遷移追加 / Stream → バッチ                   │
│    agent.train() で勾配更新                              │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│  embodied.jax.Agent  (JAX ラッパー)                      │
│    JIT / デバイス配置 / checkpoint / policy・train 分離   │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│  dreamerv3.agent.Agent  (アルゴリズム)                   │
│    Encoder → RSSM → Decoder / Reward / Continue          │
│    Policy / Value (+ Slow Value)                         │
│    loss(): World Model + Imagination + Replay Value      │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│  dreamerv3.rssm  +  embodied.jax.nets / heads            │
│    離散確率的潜在表現・再構成・MLP ヘッド                 │
└─────────────────────────────────────────────────────────┘
```

### 2.2 DreamerV3 の学習コア

`dreamerv3/agent.py` の `loss()` が中心です。大きく3段階があります。

```
[1] World Model（実データ上）
    obs ──Encoder──► tokens
    tokens + action ──RSSM.observe──► feat (deter, stoch)
    feat ──Decoder──► 再構成損失
    feat ──rew / con──► 報酬・継続予測損失
    RSSM ──dyn.loss──► KL / ダイナミクス損失

[2] Imagination（想像軌道）
    実軌道の末尾状態から policy で H ステップ想像
    imag_loss: Actor (policy) + Critic (value) を更新

[3] Replay Value（任意）
    実データの価値学習を imagination return でブートストラップ
    (repval_loss)
```

### 2.3 推論時（policy）

環境との相互作用は次の流れです。

```
obs → Encoder → tokens → RSSM.observe → feat → Policy → action
                                              └→ (必要なら Decoder)
```

`embodied.core.driver.Driver` が複数環境を並列ステップし、各遷移を Replay に追加しつつ、`train_ratio` に応じて `agent.train()` を呼びます。

### 2.4 主要コンポーネント対応表

| 概念 | 実装 |
|------|------|
| ワールドモデル（RSSM） | `dreamerv3/rssm.py` の `RSSM` |
| 観測エンコーダ | `rssm.Encoder` |
| 再構成デコーダ | `rssm.Decoder` |
| 報酬 / 継続ヘッド | `agent.py` の `rew`, `con` |
| Actor | `pol` (`MLPHead`) |
| Critic | `val` + `slowval` |
| 最適化 | `embodied.jax.Optimizer` |
| 経験バッファ | `embodied.core.replay.Replay` |
| 環境ループ | `embodied.core.driver.Driver` |
| 設定 | `dreamerv3/configs.yaml` |

### 2.5 抽象インターフェース

`embodied/core/base.py` が共通契約です。

- **`Agent`**: `policy` / `train` / `report` / `save` / `load`
- **`Env`**: `obs_space` / `act_space` / `step`（`is_first`, `is_last`, `is_terminal` 必須）
- **`Stream`**: Replay からのバッチイテレータ

Dreamer の `Agent` は `embodied.jax.Agent` を経由してこの契約を満たします。

---

## 3. どこから読むとわかりやすいか

論文の図（World Model → Imagination → Actor-Critic）とコードを対応づけながら、次の順がおすすめです。

> アルゴリズムは既知で、ログ・環境・設定など実験基盤や他モデル統一が目的なら **§4** へ。

### 推奨ルート（初回）

| 順 | ファイル | 見るポイント | 目安 |
|----|----------|--------------|------|
| 1 | `README.md` | アルゴリズム概要・起動方法 | 10分 |
| 2 | `dreamerv3/main.py` | 設定読込、`make_*`、どの `run` が呼ばれるか | 20分 |
| 3 | `embodied/run/train.py` | Driver ↔ Replay ↔ `agent.train` のループ | 30分 |
| 4 | `dreamerv3/agent.py` の `__init__` と `policy` | モジュール構成と推論パス | 30分 |
| 5 | `dreamerv3/agent.py` の `loss` | World Model / Imagination / Replay Value | 60分 |
| 6 | `dreamerv3/rssm.py` の `observe` / `imagine` / `loss` | 潜在ダイナミクスの中身 | 45分 |
| 7 | `dreamerv3/configs.yaml` の `defaults` + 使いたいタスク設定 | ハイパーパラメータの対応 | 随時 |

### 次に深掘りするとき

| 目的 | 読む場所 |
|------|----------|
| 環境の接続方法 | `main.py` の `make_env` → `embodied/envs/crafter.py` など |
| Replay / サンプリング | `embodied/core/replay.py`, `embodied/core/streams.py` |
| 環境ステップの詳細 | `embodied/core/driver.py` |
| JAX・JIT・デバイス | `embodied/jax/agent.py` |
| ネットワーク部品 | `embodied/jax/nets.py`, `embodied/jax/heads.py` |
| 並列学習 | `embodied/run/parallel.py` |
| 評価付き学習 | `embodied/run/train_eval.py` |
| Actor-Critic 損失の式 | `agent.py` 末尾の `imag_loss` / `repl_loss` |

### 読み方のコツ

1. **まずデータフローを追う**  
   `main → train → Driver.step → policy → replay.add → agent.train → loss`  
   この一本線が分かると、細かい損失の意味が入りやすくなります。

2. **`policy` と `loss` を対比する**  
   どちらも Encoder → RSSM ですが、`loss` だけが Decoder・報酬・想像軌道・価値学習を含みます。

3. **設定は `configs.yaml` を正とする**  
   CLI の `--configs crafter` などは defaults の上にブロックを重ねるだけです。ネットワークサイズや `train_ratio` はここで決まります。

4. **小さく動かして確認する**  
   `--configs debug` でネットワーク・バッチを縮小できます。理解確認用に向いています。

```sh
python dreamerv3/main.py \
  --logdir ~/logdir/dreamer/{timestamp} \
  --configs debug \
  --run.train_ratio 32
```

### 理解のチェックリスト

- [ ] `Driver` がいつ `policy` を呼び、いつ Replay に書くか説明できる
- [ ] `loss` の World Model 部分と Imagination 部分を分けて説明できる
- [ ] `feat`（deter + stoch）が Policy / Value / Decoder にどう渡るか追える
- [ ] `configs.yaml` のどの項目が RSSM サイズ・想像長・学習比率かを指せる

---

## 4. アルゴリズムは既知で、実験基盤を追いたい場合

**想定読者**: Dreamer 系のアルゴリズムは他実装で一通り追った。JAX 細部や損失式より、**設定・環境・ログ・学習ループ**を理解して、**別の世界モデルも同じ実験パイプラインで回したい**。

この目的なら、読む中心は `dreamerv3/agent.py` / `rssm.py` ではなく **`embodied/` + `main.py` の組み立て** です。`dreamerv3/` は「その枠に差し込む1実装」として薄く見るのがよいです。

### 4.1 頭の切り替え

```
【アルゴリズム初学者ルート】
  論文図 ↔ agent.loss / rssm を対応づける

【実験基盤ルート（こっち）】
  「Agent / Env / Replay / Logger の契約」を固定し、
  その上でモデルだけ差し替え可能にする
```

差し替えの境界はほぼ次の3つです。

| 境界 | 契約の置き場所 | 差し替え時に守ること |
|------|----------------|----------------------|
| Agent | `embodied/core/base.py` | `policy` / `train` / `report` / `save` / `load` |
| Env | 同上 + `wrap_env` | `is_first` / `is_last` / `is_terminal`、行動に `reset` |
| 実験の回し方 | `embodied/run/train.py` など | Driver → Replay → Stream → `agent.train` の形 |

外部ライブラリ **`elements`**（設定・CLI・Path・Logger・Checkpoint）もインフラ側です。アルゴリズム本体ではありません。[danijar/elements](https://github.com/danijar/elements)

### 4.2 推奨ルート（インフラ優先）

| 順 | 何を読むか | なぜ必要か | 目安 |
|----|------------|------------|------|
| 1 | `dreamerv3/main.py`（全体） | 設定合成、`make_*`、script 分岐＝実験の入口 | 30–40分 |
| 2 | `dreamerv3/configs.yaml` の `defaults` → `run` / `logger` / `env` / `replay` | 何が「実験条件」で、何が「モデル超パラメータ」か切り分ける | 20分 |
| 3 | `embodied/core/base.py` | Agent / Env / Stream の最小契約（統一実験のインターフェース） | 15分 |
| 4 | `embodied/run/train.py` | ログ・チェックポイント・学習比率・Driver コールバックの本番フロー | 40分 |
| 5 | `embodied/core/driver.py` | 複数環境ステップ、`on_step`、並列プロセス | 25分 |
| 6 | `main.py` の `make_env` / `wrap_env` → `embodied/envs/crafter.py`（1つで十分） | 新環境や共通前処理を足すときの型 | 30分 |
| 7 | `main.py` の `make_logger` + `elements` の Logger 出力 | JSONL / Scope / TB / WandB の出し分け | 20分 |
| 8 | `make_replay` / `make_stream` → `replay.py` / `streams.py` | バッチ長・コンテキスト・評価用バッファの差 | 40分 |
| 9 | `embodied/run/train_eval.py` と `eval_only.py` | train/eval 分離、評価専用ラン | 30分 |
| 10 | （必要なら）`embodied/run/parallel.py` | 大規模・分散。最初はスキップ可 | 後回し |
| 11 | （薄い確認だけ）`dreamerv3/agent.py` の `policy` / `train` シグネチャ | 「自前モデルを Agent 契約に載せる」ときの入出力だけ見る | 20分 |

**意図的に後回しでよいもの**: `rssm.py`、`agent.loss` の中身、`embodied/jax/nets.py`、論文再現のための損失スケール。統一実験の骨格には必須ではありません。

### 4.3 テーマ別の深掘りマップ

| 知りたいこと | 読む場所 | 統一実験で効くポイント |
|--------------|----------|------------------------|
| 設定の重ね方・CLI | `main.py` 先頭 + `configs.yaml` + `elements.Config` / `Flags` | モデルごとに `configs` ブロックを足し、共通は `defaults` / `run` / `env` に残す |
| ログの取り方 | `make_logger`、`train.py` の `logfn` / `should_log` | `episode/score` など指標名を揃えると `plot.py` や比較が楽 |
| チェックポイント | `train.py` の `elements.Checkpoint` | `agent` / `replay` / `step` を同じ形式で保存すると再開・評価が共通化できる |
| 環境追加 | `make_env` の suite 辞書、`embodied/envs/*`、`wrap_env` | 新スイートは「アダプタ1ファイル + configs の `env.<suite>`」が定石 |
| 行動・観測の正規化 | `wrap_env`、`embodied/core/wrappers.py` | モデル横断で同じラッパを使うと前処理差を消せる |
| データ収集ループ | `Driver` + `train.py` の `on_step` | 収集と学習の分離点。モデル差し替えでもここは触らない方針が安全 |
| 学習データの形 | `Replay` + `Stream` + `batch_size` / `batch_length` / `replay_context` | 系列長・コンテキスト要件がモデルで違う場合の調整箇所 |
| 評価プロトコル | `train_eval` / `eval_only`、`run.eval_*` | 同じ eval env 数・エピソード数でモデル比較する |
| 結果の見方 | `scores/`、`plot.py`、`baselines.yaml`、Scope | 比較実験の「出口」を先に固定すると後が楽 |

### 4.4 統一実験に向けた設計の見取り図

目指す形は、だいたい次のようなプラグイン構造です。

```
configs.yaml
  defaults          … 共通（logdir, run, logger, replay, env 共通項）
  dreamerv3 / foo / bar … モデル固有ブロック

main.py
  make_agent(config)  … config.method などで Agent 実装を分岐
  make_env / make_logger / make_replay / make_stream
       └─ できるだけモデル非依存のまま残す

embodied.run.train / train_eval
  └─ Agent 契約だけ見て回す（中身の損失は知らない）

各モデル実装
  MyAgent(embodied.Agent または embodied.jax.Agent)
    policy / train / report / save / load
```

**最初に揃えると効果が大きいもの**

1. **指標名**（`episode/score`, `episode/length`, `train/loss/...`）
2. **logdir レイアウト**（`config.yaml`, `metrics.jsonl`, `ckpt/`）
3. **Env ラッパ一式**（同じ画像サイズ・action repeat・dtype）
4. **`run` ブロック**（`steps`, `train_ratio`, `envs`, `log_every` などプロトコル）
5. **Agent の入出力**（obs/act の dict キー、`is_*` フラグ）

**モデルごとに違ってよいもの**

- ネットワーク構造・損失・想像ホライズン・オプティマイザ
- `replay_context` や必要な extra 空間（`ext_space`）
- JAX / PyTorch などバックエンド（ただし `embodied.jax.Agent` に載せるなら JAX 前提）

### 4.5 実践チェックリスト（統一実験向け）

インフラを追うときの確認用:

- [ ] `--configs A B` と `--foo.bar` の優先順位を説明できる
- [ ] `make_logger` がどのファイルに何を書くか指せる
- [ ] `Driver.on_step` に登録されている処理（step加算・replay・log・train）を列挙できる
- [ ] 新しい環境スイートを足すときに触るファイルを言える（`make_env` + `envs/x.py` + `configs.yaml`）
- [ ] `train` と `train_eval` で何が二重化されているか説明できる
- [ ] 自前世界モデルを入れるとき、**触る必要がない層**（`Driver` / `Logger` / 大半の `run`）と、**実装が必要な層**（`Agent` 契約 + 設定ブロック）を分けられる

小さな検証手順の例:

```sh
# 1) インフラだけ先に通す（ランダムエージェント）
python dreamerv3/main.py \
  --logdir ~/logdir/infra_test/{timestamp} \
  --configs debug \
  --random_agent True \
  --run.steps 1000

# 2) ログと config が logdir に出ることを確認
#    config.yaml / metrics.jsonl / scores.jsonl など

# 3) その後に本エージェントや自前 Agent を差し替える
```

### 4.6 アルゴリズム初学者ルートとの使い分け

| 目的 | 読む重心 |
|------|----------|
| 損失や RSSM の中身を理解する | §3（`agent.py` / `rssm.py`） |
| 他モデルと並べて実験したい | **§4（`main` / `embodied` / `elements`）** |
| 両方必要 | §4 で骨格を固定 → モデル実装時だけ §3 に戻る |

---

## 参考

- 論文: [Mastering Diverse Domains through World Models](https://arxiv.org/pdf/2301.04104)
- プロジェクト: https://danijar.com/dreamerv3
- 実験ユーティリティ `elements`: https://github.com/danijar/elements
- 起動・依存関係の詳細は `README.md` を参照
