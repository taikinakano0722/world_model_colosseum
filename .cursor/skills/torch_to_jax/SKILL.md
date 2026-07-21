---
name: torch_to_jax
description: >-
  Port a PyTorch model (world model / RL agent / plain nn.Module) to JAX using
  ninjax so it can run on the embodied.jax + dreamerv3 stack, and verify exact
  numerical parity via cross-container .npz reference tensors. Use when a task
  says "convert/port PyTorch to JAX", "ninjax version of <model>", "make <torch
  model> run under embodied.jax.Agent", "numerical parity between torch and jax",
  or when adding a new world model whose reference implementation is in PyTorch.
---

# PyTorch → JAX (ninjax) 変換手順

STORM (PyTorch) を ninjax へ移植し、`embodied.jax.Agent` 契約で dreamerv3 基盤に
統合したときの実作業を手順化したもの。世界モデル以外の一般的な nn.Module 移植にも
そのまま使える。

## When to use
- PyTorch 実装のモデルを JAX (ninjax) に移植したいとき。
- 既存 torch 参照実装と JAX 実装の**数値パリティ**を取りたいとき。
- 移植したモデルを `embodied.jax.Agent` として dreamerv3 の学習ループに載せたいとき。

## Prerequisites
- **dreamerv3 ルート** = このリポジトリ（submodule）。例: `third_party/`（dreamerv3 /
  embodied / elements を含む）。契約は `embodied/jax/agent.py`、RSSM 参照は
  `dreamerv3/rssm.py`、配線参照は `dreamerv3/main.py`。
- **実験ルート** = 親リポジトリ。例: STORM ルート。自前 JAX 実装は `storm_jax/`、
  embodied 統合は `models/<name>/`、配線は `run.py`。
- パッケージ管理は **uv**（`pyproject.toml` + `uv.lock`）。JAX 環境は `Dockerfile.jax`
  / docker-compose の `storm_jax` サービス。**torch は JAX 環境に入れない**（parity は
  npz 参照で回避）。
- テスト実行のコンテナ規約がある場合はそれに従う（本プロジェクトはコンテナ ID
  `d994f05625a7` の PyTorch 環境を参照生成に使用）。
- 既存コメント・既存 API を勝手に削除／要約しない（親ルールに従う）。submodule 本体は
  原則「読む・設定で使う」まで。改変する場合は明示する。

## Instructions（手順・チェックリスト）

### Phase A: スタンドアロン JAX 移植 + 数値検証
1. **プリミティブを先に作る**（`storm_jax/nets.py`）。PyTorch 互換・重みロードが自明に
   なるレイアウトで実装する:
   - `Linear`: kernel は torch `weight` の **転置**（torch は `y = x Wᵀ`）。bias はそのまま。
   - `Conv2d`/`ConvTranspose2d`: **NCHW / OIHW を維持**して torch の `weight` を verbatim で
     使う。ConvTranspose は kernel を `(I,O,H,W)→(O,I,H,W)` に転置し空間軸を反転、
     `lhs_dilation=stride`, `padding=K-1-pad` で `jax.lax.conv_general_dilated` を使う。
   - `LayerNorm`: eps を torch と一致させる（STORM は箇所により 1e-5 と 1e-6）。
   - `BatchNorm2d`: **ninjax に BN は無いので自作**（最大の難所）。`self.value` で
     `running_mean/running_var` を持ち、`training` 分岐で更新。学習時は biased var で
     正規化しつつ running には **unbiased**（`*n/(n-1)`）を `momentum` で EMA 更新、
     推論時は running を使用。torch の `BatchNorm2d` と完全一致させる。
2. **パラメータなしの純関数**を移植（`functions_losses.py`: symlog/symexp/SymLogTwoHot の
   encode/decode）。torch と単体比較。
3. **Transformer を忠実に再実装**（`attention_blocks.py` + `transformer_model.py`）。STORM は
   **post-LN**（`MHA→残差→LayerNorm`、`FFN→残差→LayerNorm`）＋ **学習可能絶対位置埋め込み**
   （`nn.Embedding`）。embodied の `nets.Transformer`（pre-LN + RoPE）とは非互換なので流用
   しない。`forward`（並列・causal mask）と `forward_with_kv_cache`（1 ステップ・純関数
   KV cache）の両方を用意。KV cache は破壊的更新を避け、`concatenate` で carry する。
4. **世界モデル**（`world_models.py`）: 自作 BN の Encoder/Decoder、DistHead+unimix、
   Straight-Through サンプリング（`sample + probs - stop_gradient(probs)`）、各 Decoder、
   `loss`。**prior/post のインデックスオフセット**（`KL(post[:,1:].detach, prior[:,:-1])` 等）を
   そのまま維持。
5. **Actor-Critic**（`agents.py`）: MLP、slow critic EMA、`calc_lambda_return`（`jax.lax.scan`
   で逆順）、percentile-EMA 正規化（decay 0.99, `max(1,S)`）、optax Adam+clip。
6. **学習グルー**: `replay_buffer.py`（numpy 保持のまま jnp 供給）、`train.py`（jit した
   wm_step/ac_step、BN running stats と slow critic を state で更新）。
7. **数値パリティ（コンテナ横断）**:
   - (a) torch 環境で `parity/dump_torch_refs.py` を実行し、固定入力・`state_dict`・各
     モジュール出力/損失を `.npz` にダンプ（`sample_mode='probs'` 等で決定論化）。
   - (b) JAX 環境で `parity/check_jax_parity.py` を実行。`convert.py` で state_dict を
     ninjax flat params に変換して同一入力を流し、`atol/rtol≈2e-3` で一致確認。

### state_dict → ninjax params 変換の要点（`convert.py`）
- ninjax の flat key は `<root>/<sub>/<param>`（例 `wm/encoder/conv0/kernel`）。`nj.pure(...,
  create=True)` で一度初期化して**実際に生成される key を確認**し、それに合わせて
  変換関数へ `root` を渡す（key 不一致は parity 失敗の典型原因）。
- `Linear`→`kernel = weightᵀ`、`Conv`→`kernel = weight`(OIHW verbatim)、`LayerNorm/BN`→
  `scale=weight, shift=bias`（BN は `running_mean/var` も）。
- `nj.Module.sub(name, ...)` の `name` は**単一コンポーネント名**。階層を切りたいときは
  `with nj.scope(prefix):` を使う（`sub('a/b')` は不可）。

### Phase B: embodied.jax.Agent 統合
1. 自前 dynamics を `models/<name>/dynamics.py` に `dreamerv3.rssm.RSSM` **API 互換**で実装:
   `entry_space` / `initial` / `truncate` / `starts` / `observe` / `imagine` / `loss`。
   - `observe`: 窓全体を causal mask で並列に Transformer 実行（post=観測、deter=特徴）。
   - `imagine`: 1 ステップ context の autoregressive（`nj.scan` + `single=True`）。
   - Transformer context は `replay_context`（configs で 1 以上）と carry で供給。
2. `models/<name>/agent.py` は `dreamerv3.agent.Agent` を継承し `__init__` で `self.dyn` を
   自前 dynamics に差し替え、enc/dec/各 MLPHead/Optimizer/SlowModel/Normalize は流用。
   `feat2tensor` は `concat(deter, flatten(stoch))` を dynamics の特徴次元に合わせる。
3. 配線: `run.py` の `AGENTS` に登録、`configs/protocol.yaml`（共通実験設定）と
   `models/<name>/configs.yaml`（`method`/`replay_context`/`agent.dyn.<name>`）を用意。
   **新規キー**（例 `agent.dyn.storm`）は elements.Config の strict update に通すため、
   `run.py` で defaults に「不足キーだけ」マージしてから named block を適用する。
4. スモークテスト（CPU 可）: agent を tiny 設定で構築すると embodied の `precompile` が
   `train`/`report` を JIT コンパイルし、observe/imagine/loss を端から端まで検証できる。
   実 `train`/`policy` を回す場合は `internal.device_put(data, agent.train_sharded)` してから
   呼ぶ（`_compile_train` と同じ）。

## Do not
- `nets.Transformer`（pre-LN+RoPE）を post-LN+絶対位置のモデルに流用しない。
- BN を LayerNorm で代用しない（running stats と train/eval 挙動が変わる）。
- torch と JAX を同一環境に同居させない。parity は npz 参照で行う。
- prior/post のインデックスオフセットや eps、unbiased var 補正を勝手に変えない。
- submodule（dreamerv3/embodied）本体を安易に改変しない。既存コメント・API を消さない。
- `nj.Module.sub` にスラッシュ入り名を渡さない（`nj.scope` を使う）。

## Verification（完了条件）
- Phase A: 同一重み・同一入力で主要モジュール出力と各損失が torch と許容誤差
  （`atol/rtol≈2e-3`）内で一致（`check_jax_parity.py` が PARITY OK）。
- Phase A ユニット: `storm_jax/tests/` の pytest が緑（losses/nets/transformer/world_models/
  agents/train_smoke）。
- Phase B: tiny 設定で agent が構築でき `precompile` が train/report を通す。実 train/policy を
  1 ステップ回して有限値・妥当な行動が出る。`--method <name>` で embodied の train ループが
  起動する。submodule 本体に差分が出ない。

## References（読むファイルへのパス）
- 契約: `embodied/jax/agent.py`（dreamerv3 ルート相対）
- dynamics 参照: `dreamerv3/rssm.py`、配線参照: `dreamerv3/main.py`
- 統合ガイド: `SUBMODULE_WORKFLOW.md`（§4–6 配線、§13 skills）
- 実験ルート成果物: `storm_jax/`（Phase A）、`models/storm/{dynamics.py,agent.py,configs.yaml}`
  （Phase B）、`storm_jax/parity/{dump_torch_refs.py,check_jax_parity.py}`、`storm_jax/convert.py`、
  `run.py`、`configs/protocol.yaml`、`Dockerfile.jax`
