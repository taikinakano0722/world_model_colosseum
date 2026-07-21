"""
複数環境をまとめて1ステップずつ進める Driver。

train.py などの学習ループは、環境を直接 step() するのではなく Driver 経由で回す。
Driver の責務は次の3つ:

1. 複数環境を同時に step する（parallel=True なら各環境を別プロセスで実行）
2. 各環境の観測を1つのバッチにまとめて policy に渡す
3. policy が返した action を各環境へ配る

データの流れ（1ステップ）:

  acts (前回の action) --> 各 env.step(act) --> obs (バッチ化)
       --> policy(carry, obs) --> acts, outs
       --> on_step コールバック（replay 追加、ログ集計など）
"""

import time

import cloudpickle
import elements
import numpy as np
import portal


class Driver:
  """複数環境を束ねて、policy と環境の間を仲介するクラス。"""

  def __init__(self, make_env_fns, parallel=True, **kwargs):
    # make_env_fns: 環境を作る関数のリスト。len が並列環境数になる。
    # parallel: True なら各環境を別プロセス、False なら同一プロセス内で順番に実行。
    # kwargs: policy や on_step コールバックへそのまま渡される追加引数。
    assert len(make_env_fns) >= 1
    self.parallel = parallel
    self.kwargs = kwargs
    self.length = len(make_env_fns)

    if parallel:
      # --- 別プロセスで各環境を動かすモード ---
      import multiprocessing as mp
      # context: Python 標準の multiprocessing の「実行環境」。
      # 子プロセスの作り方（fork / spawn など）や、Pipe・Event などの
      # 同期・通信オブジェクトをまとめて提供する。get_context() で取得する。
      context = mp.get_context()
      # Pipe: 親プロセスと子プロセスをつなぐ双方向の通信路（穴が2つあるパイプ）。
      # 片方から send()、もう片方から recv() でデータをやり取りする。
      # 環境1つにつき Pipe を1本作る。Pipe() は (conn_parent, conn_child) の
      # タプルを返すので、zip(*[...]) で親側 self.pipes と子側 pipes に分ける。
      self.pipes, pipes = zip(*[context.Pipe() for _ in range(self.length)])
      # stop: 全 env ワーカーに「終了せよ」と伝えるための共有フラグ（Event）。
      self.stop = context.Event()
      # 子プロセスへ渡すため、環境生成関数を pickle 化する。
      fns = [cloudpickle.dumps(fn) for fn in make_env_fns]
      # 各環境を _env_server で別プロセス起動。start=True で即開始。
      self.procs = [
          portal.Process(self._env_server, self.stop, i, pipe, fn, start=True)
          for i, (fn, pipe) in enumerate(zip(fns, pipes))]
      # 代表として env 0 から action 空間を取得（全 env で同じ前提）。
      self.pipes[0].send(('act_space',))
      self.act_space = self._receive(self.pipes[0])
    else:
      # --- 同一プロセス内で複数環境を順番に動かすモード（debug 向け） ---
      self.envs = [fn() for fn in make_env_fns]
      self.act_space = self.envs[0].act_space

    # on_step で登録したコールバック。各 env 遷移ごとに呼ばれる。
    self.callbacks = []
    # 次の step で各環境へ送る action（バッチ形式）。
    self.acts = None
    # policy（agent）の内部状態（RNN carry など）。
    self.carry = None
    self.reset()

  def reset(self, init_policy=None):
    # 全環境をリセットする。acts['reset']=True を各 env へ送る。
    # init_policy: policy の初期 carry を作る関数。引数は環境数。
    self.acts = {
        k: np.zeros((self.length,) + v.shape, v.dtype)
        for k, v in self.act_space.items()}
    self.acts['reset'] = np.ones(self.length, bool)
    self.carry = init_policy and init_policy(self.length)

  def close(self):
    # 環境プロセスまたは環境オブジェクトを終了する。
    if self.parallel:
      [proc.kill() for proc in self.procs]
    else:
      [env.close() for env in self.envs]

  def on_step(self, callback):
    # 各環境遷移のたびに呼ぶ関数を登録する。
    # callback(tran, worker): tran は1環境分の遷移、worker は環境番号。
    # train.py では replay.add, logfn, step.increment などを登録している。
    self.callbacks.append(callback)

  def __call__(self, policy, steps=0, episodes=0):
    # policy を steps 回（または episodes エピソード分）実行するメインループ。
    # policy(carry, obs) -> (carry, acts, outs) を毎ステップ呼ぶ。
    step, episode = 0, 0
    while step < steps or episode < episodes:
      step, episode = self._step(policy, step, episode)

  def _step(self, policy, step, episode):
    # 1回の「全環境まとめて1ステップ」を実行する。

    acts = self.acts
    assert all(len(x) == self.length for x in acts.values())
    assert all(isinstance(v, np.ndarray) for v in acts.values())
    # バッチ形式 (env数, ...) を環境ごとの dict のリストに分解する。
    acts = [{k: v[i] for k, v in acts.items()} for i in range(self.length)]

    if self.parallel:
      # 各環境プロセスへ action を送り、observation を受け取る。
      [pipe.send(('step', act)) for pipe, act in zip(self.pipes, acts)]
      obs = [self._receive(pipe) for pipe in self.pipes]
    else:
      # 同一プロセス内で順番に env.step() する。
      obs = [env.step(act) for env, act in zip(self.envs, acts)]

    # 環境ごとの obs を1つのバッチ dict にまとめる。
    # 例: obs['image'] の shape が (env数, H, W, C) になる。
    obs = {k: np.stack([x[k] for x in obs]) for k in obs[0].keys()}
    # log/ で始まるキーは agent 用ではなくログ用なので分離する。
    logs = {k: v for k, v in obs.items() if k.startswith('log/')}
    obs = {k: v for k, v in obs.items() if not k.startswith('log/')}
    assert all(len(x) == self.length for x in obs.values()), obs

    # まとめた obs を policy に渡し、次の action と内部状態を得る。
    self.carry, acts, outs = policy(self.carry, obs, **self.kwargs)
    assert all(k not in acts for k in outs), (
        list(outs.keys()), list(acts.keys()))

    # エピソード終了した環境では、次 step 用 action を 0 にマスクする。
    # 終了直後の action が次エピソードに漏れないようにするため。
    if obs['is_last'].any():
      mask = ~obs['is_last']
      acts = {k: self._mask(v, mask) for k, v in acts.items()}

    # 次 step 用の action を保存。is_last な環境は reset=True を付ける。
    self.acts = {**acts, 'reset': obs['is_last'].copy()}
    # 1ステップ分の遷移データ（obs + action + policy 出力 + ログ）。
    trans = {**obs, **acts, **outs, **logs}

    # 各環境ごとにコールバックを呼ぶ（replay 追加、ログ集計など）。
    for i in range(self.length):
      trn = elements.tree.map(lambda x: x[i], trans)
      [fn(trn, i, **self.kwargs) for fn in self.callbacks]

    # is_first の数 = 今回進めた環境ステップ数（通常は env 数と同じ）。
    step += len(obs['is_first'])
    # is_last が True の環境数 = 今回終了したエピソード数。
    episode += obs['is_last'].sum()
    return step, episode

  def _mask(self, value, mask):
    # エピソード終了した環境の action を 0 にする。
    # mask: (env数,) の bool 配列。True の環境だけ action を残す。
    while mask.ndim < value.ndim:
      mask = mask[..., None]
    return value * mask.astype(value.dtype)

  def _receive(self, pipe):
    # 子プロセスからの応答を受け取る。エラー時は全 worker を終了する。
    try:
      msg, arg = pipe.recv()
      if msg == 'error':
        raise RuntimeError(arg)
      assert msg == 'result'
      return arg
    except Exception:
      print('Terminating workers due to an exception.')
      [proc.kill() for proc in self.procs]
      raise

  @staticmethod
  def _env_server(stop, envid, pipe, ctor):
    # 別プロセス側で動く環境サーバ。
    # 親（Driver）から ('step', act) などのメッセージを受け取り、
    # env.step(act) の結果を ('result', obs) で返す。
    try:
      ctor = cloudpickle.loads(ctor)
      env = ctor()
      while not stop.is_set():
        if not pipe.poll(0.1):
          time.sleep(0.1)
          continue
        try:
          msg, *args = pipe.recv()
        except EOFError:
          return
        if msg == 'step':
          assert len(args) == 1
          act = args[0]
          obs = env.step(act)
          pipe.send(('result', obs))
        elif msg == 'obs_space':
          assert len(args) == 0
          pipe.send(('result', env.obs_space))
        elif msg == 'act_space':
          assert len(args) == 0
          pipe.send(('result', env.act_space))
        else:
          raise ValueError(f'Invalid message {msg}')
    except ConnectionResetError:
      print('Connection to driver lost')
    except Exception as e:
      pipe.send(('error', e))
      raise
    finally:
      try:
        env.close()
      except Exception:
        pass
      pipe.close()
