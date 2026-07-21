# Parallelism in This Project

このプロジェクトには「並列化」が何層もあります。
名前が似ているため混乱しやすいのですが、まず最初に大事な結論を書くと:

- `embodied/run/train.py` だけでも、環境の並列化はできます。
- `embodied/run/parallel.py` は、「環境を並列にするためだけのファイル」ではありません。
- `parallel.py` は、学習全体を actor / learner / replay / logger / env に分解して、より大きな並列実行を作るための仕組みです。


## 1. まず結論: `parallel.py` を使わなくても環境は並列化できる

`train.py` では、すでに複数環境をまとめて作るコードがあります。

```python
fns = [bind(make_env, i) for i in range(args.envs)]
driver = embodied.Driver(fns, parallel=not args.debug)
```

つまり、

- `config.script == 'train'`
- `run.envs > 1`

であれば、`parallel.py` を使わなくても複数環境を動かせます。

さらに `embodied.Driver` の `parallel` 引数で、環境をどう回すかが変わります。

- `parallel=True`
  - 各環境を別プロセスで動かす
- `parallel=False`
  - 複数環境を 1 プロセス内で順番に `step()` する

このプロジェクトでは `train.py` から

- `parallel=not args.debug`

としているので、

- `run.debug: False` なら環境ごとに別プロセス
- `run.debug: True` なら 1 プロセス内で順番に実行

です。


## 2. `train.py` における並列化

`embodied/run/train.py` は、**1つの学習ループの中で複数環境を回す**スタイルです。

イメージとしては次のようになります。

```text
main training loop
  |
  +-- Driver
       |
       +-- env 0
       +-- env 1
       +-- env 2
       +-- ...
```

ここで重要なのは、**agent 自体は中央に1つ**であることです。

- 環境は複数ある
- それらの観測を `Driver` がまとめる
- まとめた観測を agent に渡して policy を計算する
- 得られた action を各環境へ返す

という流れです。

したがって `train.py` の並列化は、正確には

- 「環境を複数持つ」
- 「必要なら各環境を別プロセスで回す」

という意味です。

学習ループ全体が actor / learner / replay に分かれているわけではありません。


## 3. `embodied.Driver` がやっていること

環境並列の中心は `embodied/core/driver.py` の `Driver` です。

### `parallel=True` のとき

`Driver` は各環境ごとに `Pipe` と `portal.Process` を作ります。

- 親側:
  - action を子プロセスへ送る
- 子側:
  - `env.step(act)` を実行する
  - observation を親へ返す

つまり、「環境を別プロセスに閉じ込めて step だけ頼む」構造です。

### `parallel=False` のとき

別プロセスは作らず、

- `self.envs = [fn() for fn in make_env_fns]`

で環境を普通に生成し、

- `obs = [env.step(act) for env, act in zip(self.envs, acts)]`

のように順番に回します。

### ここでのポイント

`Driver` は環境実行の並列化担当です。
一方で、

- 学習 (`agent.train`)
- replay の設計
- logger の構成

までは分散しません。


## 4. `parallel.py` は何を追加するのか

`embodied/run/parallel.py` は、学習全体を役割ごとに分けます。

ファイル冒頭の説明どおり、主な役割は:

- `actor`
  - 環境から観測を受け取り、`agent.policy()` で action を返す
- `learner`
  - replay から batch を受け取って `agent.train()` を回す
- `replay`
  - 経験を保存し、学習用 batch を配る
- `logger`
  - 各所から送られてきた統計を集約して出力する
- `env`
  - 実際の環境を step する

イメージはこうです。

```text
env workers --> actor --> replay --> learner
      \                       |
       \--------------------> logger
```

`train.py` と比べると、`parallel.py` は

- 役割を分ける
- 別プロセス / 別スレッドにする
- 通信を `portal` でつなぐ

という点が大きく違います。


## 5. `train.py` と `parallel.py` の違い

初心者が一番混乱しやすい点はここです。

### `train.py`

- 1つの学習ループ
- 1つの中心的な agent
- 複数環境は `Driver` がまとめて扱う
- replay も logger も同じ大きな流れの中にある

### `parallel.py`

- actor / learner / replay / logger / env を分離
- それぞれが別プロセスまたは別スレッドとして動く
- 通信して協調する分散構成

言い換えると:

- `train.py` は「単一ループの中での並列化」
- `parallel.py` は「システム全体の役割分担による並列化」

です。


## 6. `parallel.py` の中での並列化

`parallel.py` 自体の中にも、いくつか別々の並列化があります。

### 6.1 actor と learner の並列

`parallel_agent()` では、同じ agent オブジェクトに対して

- `parallel_actor`
- `parallel_learner`

の 2 つを `portal.Thread` で立てています。

つまり、

- actor は方策推論を担当
- learner は勾配更新を担当

として、**同時に動かしています**。

ここでの重要点は、actor と learner は「同じ役割ではない」ことです。
どちらも agent を使いますが、やっている仕事が違います。


## 6.2 env ワーカーの並列

`combined()` では、`args.envs` 個の `parallel_env` プロセスを起動します。

これは `train.py` の `Driver` による環境並列とは別の構成です。

- `train.py`
  - 1つの `Driver` が複数環境を直接管理
- `parallel.py`
  - 各 env ワーカーが actor サーバへ観測を送り、action を受け取る

ここでは、agent は env の近くにはおらず、actor 側にいます。


## 6.3 actor 側のバッチ化

`parallel_actor()` では、複数環境から来た観測をまとめて 1 回の `agent.policy()` に流します。

ここで使われるのが `actor_batch` です。

これはよく `batch_size` と混同されますが、別物です。

- `actor_batch`
  - actor が一度にまとめて処理する環境観測数
- `batch_size`
  - learner が replay から取って学習に使うバッチサイズ

つまり、

- `actor_batch` は「推論側のまとめ方」
- `batch_size` は「学習側のまとめ方」

です。


## 6.4 replay サーバの並列

`parallel_replay()` は、環境側から来る経験の追加と、learner 側から来るサンプル要求の間に立ちます。

役割としては:

- env / actor 側
  - 経験を追加する
- learner 側
  - 学習用 batch を要求する
- learner 側
  - 必要なら replay の優先度などを更新する

つまり replay は、単なる配列ではなく、**独立したサービス**になります。


## 6.5 logger サーバの並列

`parallel.py` では logger も中央サービス化されています。

- actor からの統計
- learner からの統計
- 環境由来の統計

を一箇所に集めて出力します。

これも `train.py` の「同じループの中で直接 logger に足す」構造とは違います。


## 7. 補助的な並列化: `parallel.py` 以外にもある

ここも混乱しやすい点です。
このプロジェクトでは、`parallel.py` を使っていなくても、内部で補助的な並列化が使われます。

### 7.1 stream の先読み

`embodied/core/streams.py` の `Prefetch` は、バックグラウンドスレッドで次のデータを先読みします。

これは

- 次の batch 準備
- queue への格納

を学習本体と少し重ねるための仕組みです。

ただし、これは actor / learner / env のような大きな並列化ではなく、**待ち時間を減らすための補助スレッド**です。


### 7.2 replay の保存・読み込み

replay 実装の中では、保存や読み込みのためにバックグラウンドスレッドやスレッドプールが使われます。

これも「環境並列化」ではなく、

- I/O を詰まらせにくくする
- 保存を本体処理と少し重ねる

ための内部的な並列化です。


## 8. JAX の並列化はまた別物

さらに、このプロジェクトには JAX 側の並列化があります。

設定ファイルには例えば次のような項目があります。

- `jax.policy_devices`
- `jax.train_devices`
- `jax.policy_mesh`
- `jax.train_mesh`

これは、

- 環境を何個並列に動かすか

とは別の話で、

- モデル計算をどのデバイスに載せるか
- 学習計算をどう分割するか

に関する並列化です。

したがって、「env が並列」「プロセスが並列」「JAX デバイスが並列」は、全部別の層です。


## 9. よくある混同

### 9.1 `parallel.py` がないと env 並列できない？

できません、ではなく、**できます**。

`train.py` + `run.envs > 1` ですでに環境は複数動かせます。


### 9.2 `parallel=True` と `script: parallel` は同じ？

同じではありません。

- `Driver(..., parallel=True)`
  - 環境プロセスを分ける話
- `script: parallel`
  - 学習システム全体を役割分担して分散する話

です。


### 9.3 `debug=True` だと env 数は 1 になる？

なりません。

`envs` はそのまま複数でも構いません。
ただし、

- `debug=True`
  - 複数環境を 1 プロセス内で順番に回す
- `debug=False`
  - 複数環境を別プロセスで回す

という違いになります。


### 9.4 `actor_batch` と `batch_size` は同じ？

違います。

- `actor_batch`
  - actor の推論要求を何件まとめるか
- `batch_size`
  - learner が学習に使うバッチの大きさ

です。


### 9.5 JAX の device 並列と env 並列は同じ？

違います。

- env 並列
  - データ収集の並列化
- JAX device 並列
  - モデル計算の並列化

です。


## 10. どのモードを使っているかの見分け方

### `script: train`

- 基本の単一学習ループ
- `run.envs` による複数環境あり
- `Driver` が環境を扱う

### `script: train_eval`

- 学習用と評価用のループを持つ
- それぞれで環境並列がありうる

### `script: parallel`

- actor / learner / replay / logger / env の分離構成
- より本格的な並列実行

### `script: parallel_env`

- 並列構成の env ワーカーだけを起動

### `script: parallel_replay`

- 並列構成の replay サーバだけを起動


## 11. 初学者向けの整理

このプロジェクトの「並列化」は、次の 4 層に分けて考えると整理しやすいです。

### 層1: 環境を複数持つか

- `run.envs`

### 層2: 各環境を別プロセスにするか

- `Driver(..., parallel=True/False)`
- 実際には `train.py` では `parallel=not args.debug`

### 層3: 学習システム全体を役割分担するか

- `script: parallel`

### 層4: モデル計算を複数デバイスに分けるか

- `jax.policy_devices`
- `jax.train_devices`

この 4 つは全部別の話です。
「並列」という1語でまとめてしまうと混乱するので、常に

- env の並列か
- process / thread の並列か
- system role の並列か
- JAX device の並列か

を区別して考えると分かりやすくなります。
