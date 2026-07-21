# embodied/run

`embodied/run` は、このリポジトリの **実行ループ集** です。

ここにあるコードは、DreamerV3 の損失やネットワークそのものを書く場所ではありません。  
役割は、すでに用意された

- `Agent`
- `Env`
- `Replay`
- `Stream`
- `Logger`

を **どういう順番で呼び、どうやって学習や評価を回すか** を決めることです。

---

## 1. まず全体像

一番基本の流れはどのファイルでもほぼ同じです。

```text
環境を進める
   ↓
遷移を集める
   ↓
Replay に保存
   ↓
Replay から学習バッチを取る
   ↓
agent.train() を呼ぶ
   ↓
定期的に logger / checkpoint / report
```

違いは、

- 学習だけか
- 学習と評価を分けるか
- 評価だけか
- 役割を別プロセスに分けるか

です。

---

## 2. ファイルごとの役割

### `train.py`

最も基本的な学習ループです。

- 環境を回す
- Replay に経験を入れる
- `agent.train()` を呼ぶ
- 一定間隔でログと checkpoint を出す

まず最初に読むならここです。

### `train_eval.py`

学習用環境と評価用環境を分けて回します。

- `driver_train` と `driver_eval` を別々に持つ
- `replay_train` と `replay_eval` も別
- 一定間隔で評価専用エピソードを回す

「train と eval を混ぜずに測る」ためのループです。

### `eval_only.py`

学習済みモデルの評価だけを行います。

- checkpoint から `agent` を読む
- `agent.train()` は呼ばない
- スコアや FPS だけを記録する

デバッグや、学習後の性能確認に使います。

### `parallel.py`

大規模実験用の並列実行です。

1つの学習を次の役割に分けて動かします。

- `actor`: 観測から行動を返す
- `learner`: 学習更新する
- `replay`: 経験を蓄えてバッチを配る
- `logger`: 各所の統計を集める
- `env`: 実際の環境を進める

一番複雑ですが、役割分担が分かると読みやすくなります。

### `__init__.py`

`embodied.run.train` などとして呼べるように、各ループ関数をまとめて公開しています。

---

## 3. `main.py` との関係

`dreamerv3/main.py` は、ここにある関数を **呼び分ける側** です。

たとえば:

```python
if config.script == 'train':
  embodied.run.train(...)
elif config.script == 'train_eval':
  embodied.run.train_eval(...)
elif config.script == 'eval_only':
  embodied.run.eval_only(...)
elif config.script == 'parallel':
  embodied.run.parallel.combined(...)
```

つまり:

- `main.py` = 設定を読み、どのループを使うか決める
- `embodied/run/*` = 実際にそのループを回す

---

## 4. 読む順番のおすすめ

初学者向けには次の順番がおすすめです。

1. `train.py`
2. `eval_only.py`
3. `train_eval.py`
4. `parallel.py`

理由:

- `train.py` が一番基本形
- `eval_only.py` は train から学習部分を引いた形で分かりやすい
- `train_eval.py` は train を少し拡張した形
- `parallel.py` は最後に見るのがよい

---

## 5. どこを見ると理解しやすいか

### `train.py` でまず見る場所

- `driver.on_step(...)`
  - 環境遷移ごとに何が起きるか
- `trainfn(...)`
  - いつ `agent.train()` が呼ばれるか
- `while step < args.steps:`
  - ループ全体の流れ

### `train_eval.py` で見る場所

- `driver_train` と `driver_eval` の違い
- `reportfn(...)`
- `if should_report(step):`

### `parallel.py` で見る場所

- `combined(...)`
  - 何のワーカーを起動するか
- `parallel_actor(...)`
  - policy 側
- `parallel_learner(...)`
  - 学習側
- `parallel_replay(...)`
  - replay 側
- `parallel_logger(...)`
  - ログ集約側
- `parallel_env(...)`
  - 環境側

---

## 6. このディレクトリを読むときのコツ

### コツ1: アルゴリズム詳細は一度忘れる

ここでは `agent.train()` の中身より、

- いつ呼ばれるか
- 何入力で呼ばれるか
- 結果をどこに渡すか

を見る方が大事です。

### コツ2: `Driver` と `Replay` を中心に見る

このディレクトリでは、

- `Driver` = 環境からデータを集める側
- `Replay` = 学習データを貯める側

という2本柱を意識すると流れを追いやすいです。

### コツ3: `parallel.py` は「分散版 train.py」と考える

複雑に見えますが、やっている本質は同じです。

```text
train.py の 1 本のループ
    ↓ 分解
actor / learner / replay / logger / env
```

と考えると整理しやすいです。

---

## 7. 他モデルを統一実験で回したいとき

`embodied/run` は、**他の世界モデルを同じ実験基盤で回したいときの土台** です。

理想的には、

- `Agent` の中身だけ差し替える
- `train.py` や `eval_only.py` はそのまま使う

という形になります。

そのため、このディレクトリは **アルゴリズム非依存のインターフェース** を保つように書かれています。

---

## 8. 関連ファイル

- `dreamerv3/main.py`: どの run ループを使うか決める入口
- `embodied/core/driver.py`: 環境を並列で回す
- `embodied/core/replay.py`: 経験バッファ
- `embodied/core/streams.py`: Replay から学習バッチを作る
- `dreamerv3/agent.py`: 実際の学習アルゴリズム

---

## 9. 一言まとめ

`embodied/run` は、

**「Agent をどう学習させ、どう評価し、どう大規模実行するか」**

を書く場所です。
