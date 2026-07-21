"""
DreamerV3 のエントリポイント（プログラムの入口）。

典型的な起動例:
  python dreamerv3/main.py \\
    --logdir ~/logdir/dreamer/{timestamp} \\
    --configs crafter \\
    --run.train_ratio 32

このファイルの役割は「学習そのもの」ではなく、次の組み立てです。
  1. configs.yaml とコマンドライン引数から設定を作る
  2. Agent / Env / Replay / Logger を作る関数を用意する
  3. config.script に応じて embodied.run.* の学習ループを呼び出す

実際の強化学習ループ（環境を動かす・リプレイに貯める・勾配更新）は
embodied/run/train.py などにあります。
"""

import importlib
import os
import pathlib
import sys
# functools.partial を bind という短い名前で使う。
# bind(f, a) は「あとで f(a, ...) を呼ぶ関数」を作る。遅延初期化に便利。
from functools import partial as bind

# --- import パスの準備 -------------------------------------------------
# このファイルは dreamerv3/dreamerv3/main.py にある。
# folder = .../dreamerv3/dreamerv3
# folder.parent = .../dreamerv3  （リポジトリルート側）
# ModuleNotFoundErrorを解消するために、パスを追加する。
folder = pathlib.Path(__file__).parent #このファイルの親ディレクトリのパス
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
# 相対 import（from .agent import Agent）が動くようにパッケージ名を設定する。
__package__ = folder.name

import elements
# elements: DreamerV3 作者（Danijar Hafner）作の研究用ユーティリティライブラリ（PyPI: elements）。
# RL アルゴリズム本体ではなく、実験を回すための「共通部品」を提供する。
#   Config   … 設定辞書（config.logdir のようにドットでアクセス）
#   Flags    … コマンドライン引数のパーサ（--run.train_ratio 32 など）
#   Path     … pathlib 風のパス操作（ローカル / GCS 対応）
#   Logger   … メトリクスをターミナル・JSONL・TensorBoard 等へ出力
#   Counter  … ステップ数カウンタ
#   timer    … 処理時間の計測
#   print    … 色付きターミナル出力
# 詳細: https://github.com/danijar/elements
import embodied
import numpy as np
import portal
import ruamel.yaml as yaml


def main(argv=None):
  """設定を読み込み、選ばれた script（学習モード）を起動する。"""
  # Agent の定義は重いので、ここで初めて import する（起動を速くするため）。
  from .agent import Agent
  # elements.print: 通常の print より見やすい色付き出力（ここではバナー表示用）。
  [elements.print(line) for line in Agent.banner]

  # ===== 1. 設定（config）の読み込みと上書き ============================
  # configs.yaml には defaults / crafter / atari / debug などの「設定ブロック」がある。
  # コマンドラインの --configs A B は、defaults の上に A, B を順に重ねるイメージ。
  # elements.Path: pathlib 風のパスオブジェクト。read() でファイル内容を文字列として読む。
  # ローカルだけでなく gs://... のクラウドパスにも対応（elements の拡張機能）。
  configs = elements.Path(folder / 'configs.yaml').read()
  configs = yaml.YAML(typ='safe').load(configs)
  # elements.Flags: argparse 風の CLI パーサ。defaults で型を推論する。
  # parse_known: 認識できた引数(parsed)と、まだ読んでいない引数(other)に分ける。
  # ここでは --configs crafter debug だけ先に取り出し、他は後段で処理する。
  parsed, other = elements.Flags(configs=['defaults']).parse_known(argv)
  # elements.Config: ネストした設定を保持する辞書。config.logdir のように属性アクセス可。
  # update() は新しい Config を返す（元は変更しない＝イミュータブル）。
  config = elements.Config(configs['defaults'])
  # 指定されたブロックを順番にマージ（後ろが優先）。
  for name in parsed.configs:
    config = config.update(configs[name])
  # 残りのフラグ（--run.train_ratio 32 など）で個別上書き。
  # elements.Flags(config) に Config を渡すと、config の全キーが CLI フラグになる。
  config = elements.Flags(config).parse(other) #ここではconfigs=じゃないからconfigが展開して渡される．なので，そこに，othersの内容を反映することになる
  # elements.timestamp(): 現在時刻の文字列（例: 20260720T110530）を返す。
  # logdir の {timestamp} プレースホルダを実際の値に置き換える。
  config = config.update(logdir=(
      config.logdir.format(timestamp=elements.timestamp())))

  # Kubernetes Job などでは JOB_COMPLETION_INDEX で何番目のレプリカかが渡る。
  if 'JOB_COMPLETION_INDEX' in os.environ:
    config = config.update(replica=int(os.environ['JOB_COMPLETION_INDEX']))
  print('Replica:', config.replica, '/', config.replicas)

  # elements.Path: 文字列パスを Path オブジェクトに変換。/ で連結、mkdir() などが使える。
  logdir = elements.Path(config.logdir)
  print('Logdir:', logdir)
  print('Run script:', config.script)
  # parallel_env / parallel_replay はワーカー専用プロセスなので、
  # ログディレクトリの作成や config 保存はメイン側だけが行う。
  if not config.script.endswith(('_env', '_replay')):
    logdir.mkdir()
    # config.save(): 現在の設定を YAML ファイルとして書き出す（再現性のため）。
    config.save(logdir / 'config.yaml') #logの中に設定ファイルをいれておく

  # ===== 2. 並列プロセス用の共通セットアップ ============================
  def init():
    # elements.timer: 各処理ブロックの実行時間を計測する仕組み。
    # global_timer.enabled で計測 ON/OFF を切り替える。
    elements.timer.global_timer.enabled = config.logger.timer

  # portal: マルチプロセス通信用ライブラリ。
  # エラーログの置き場やログ色、初期化関数などをここで設定する。
  portal.setup(
      errfile=config.errfile and logdir / 'error',
      clientkw=dict(logging_color='cyan'),
      serverkw=dict(logging_color='cyan'),
      initfns=[init],
      ipv6=config.ipv6,
  )

  # ===== 3. 学習ループに渡す引数をまとめる ==============================
  # config 全体ではなく、run 系ループが必要とする項目だけを args に切り出す。
  # elements.Config: 学習ループ向けに、必要な項目だけをまとめた別の設定オブジェクト。
  args = elements.Config(
      **config.run,
      replica=config.replica,
      replicas=config.replicas,
      logdir=config.logdir,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      report_length=config.report_length,
      consec_train=config.consec_train,
      consec_report=config.consec_report,
      replay_context=config.replay_context,
  )

  # ===== 4. script に応じて学習モードを分岐 ============================
  # bind(make_xxx, config, ...) は「今は作らず、ループ側が必要になったら作る」関数。
  # こうするとプロセス分割や遅延初期化がしやすい。

  if config.script == 'train':
    # 標準の単一マシン学習: 環境収集 → リプレイ → 学習 を1プロセス系で回す。
    embodied.run.train(
        bind(make_agent, config),
        bind(make_replay, config, 'replay'),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'train_eval':
    # 学習用と評価用で環境・リプレイを分けて回す。
    # 引数の並び: agent, train_replay, eval_replay, train_env, eval_env, stream, logger
    embodied.run.train_eval(
        bind(make_agent, config),
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'eval_replay', 'eval'),
        bind(make_env, config),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'eval_only':
    # 学習せず、保存済みエージェントの評価だけ行う。
    embodied.run.eval_only(
        bind(make_agent, config),
        bind(make_env, config),
        bind(make_logger, config),
        args)

  elif config.script == 'parallel':
    # Agent / Replay / Env を別プロセスに分けて高速化する統合モード。
    embodied.run.parallel.combined(
        bind(make_agent, config),
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'replay_eval', 'eval'),
        bind(make_env, config),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args)

  elif config.script == 'parallel_env':
    # 並列構成のうち「環境ワーカー1つ」だけを起動するエントリ。
    # replica 番号が学習用 env 数以上なら評価用環境として扱う。
    is_eval = config.replica >= args.envs
    embodied.run.parallel.parallel_env(
        bind(make_env, config), config.replica, args, is_eval)

  elif config.script == 'parallel_envs':
    # 複数環境をまとめて起動するワーカー側エントリ。
    is_eval = config.replica >= args.envs
    embodied.run.parallel.parallel_envs(
        bind(make_env, config), bind(make_env, config), args)

  elif config.script == 'parallel_replay':
    # 並列構成のうち「リプレイサーバ」だけを起動するエントリ。
    embodied.run.parallel.parallel_replay(
        bind(make_replay, config, 'replay'),
        bind(make_replay, config, 'replay_eval', 'eval'),
        bind(make_stream, config),
        args)

  else:
    raise NotImplementedError(config.script)


def make_agent(config):
  """DreamerV3 Agent（またはデバッグ用 RandomAgent）を作る。

  観測空間・行動空間は環境から取る必要があるため、
  いったんダミーで環境を1つ作り、空間だけ読んですぐ閉じる。
  """
  from .agent import Agent
  env = make_env(config, 0)
  # 'log/' で始まるキーはログ用でエージェントは使わない。
  notlog = lambda k: not k.startswith('log/')
  obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
  # 'reset' は Driver が環境リセットに使う特別キーで、方策の出力ではない。
  act_space = {k: v for k, v in env.act_space.items() if k != 'reset'}
  env.close()
  # デバッグ用: 学習せずランダム行動だけするエージェント。
  if config.random_agent:
    return embodied.RandomAgent(obs_space, act_space)
  # elements.Path: チェックポイント保存先のパスを扱う（後続の Agent 内部で logdir として使われる）。
  cpdir = elements.Path(config.logdir)
  # 複数レプリカのときは親ディレクトリをチェックポイント共有に使う想定。
  cpdir = cpdir.parent if config.replicas > 1 else cpdir
  # Agent には agent ブロックの設定に加え、JAX・バッチサイズなども渡す。
  # elements.Config: Agent が必要とする設定だけを再パッケージして渡す。
  return Agent(obs_space, act_space, elements.Config(
      **config.agent,
      logdir=config.logdir,
      seed=config.seed,
      jax=config.jax,
      batch_size=config.batch_size,
      batch_length=config.batch_length,
      replay_context=config.replay_context,
      report_length=config.report_length,
      replica=config.replica,
      replicas=config.replicas,
  ))


def make_logger(config):
  """メトリクス出力先（ターミナル / JSONL / TensorBoard 等）を組み立てる。"""
  # elements.Counter: 整数カウンタ。logger.add() するたびに step が増える。
  # 学習ループ全体で「今何ステップ目か」を共有するために使う。
  step = elements.Counter()
  logdir = config.logdir
  # Atari の action repeat など、ログ上のステップ換算用倍率。
  # task が 'atari_pong' なら suite は 'atari'。
  multiplier = config.env.get(config.task.split('_')[0], {}).get('repeat', 1)
  outputs = []
  # elements.logger.TerminalOutput: ターミナルへメトリクスを表示するバックエンド。
  # filter は正規表現で、表示する指標名を絞り込む（例: score|length|fps）。
  outputs.append(elements.logger.TerminalOutput(config.logger.filter, 'Agent'))
  # configs.yaml の logger.outputs に列挙された出力先を追加する。
  for output in config.logger.outputs:
    if output == 'jsonl':
      # elements.logger.JSONLOutput: メトリクスを JSON Lines ファイルへ追記する。
      # metrics.jsonl = 全指標、scores.jsonl = episode/score だけ。
      outputs.append(elements.logger.JSONLOutput(logdir, 'metrics.jsonl'))
      outputs.append(elements.logger.JSONLOutput(
          logdir, 'scores.jsonl', 'episode/score'))
    elif output == 'tensorboard':
      # elements.logger.TensorBoardOutput: TensorBoard 用イベントファイルを書く。
      outputs.append(elements.logger.TensorBoardOutput(
          logdir, config.logger.fps))
    elif output == 'expa':
      # elements.logger.ExpaOutput: 内部実験トラッキング用（通常は使わない）。
      exp = logdir.split('/')[-4]
      run = '/'.join(logdir.split('/')[-3:])
      proj = 'embodied' if logdir.startswith(('/cns/', 'gs://')) else 'debug'
      outputs.append(elements.logger.ExpaOutput(
          exp, run, proj, config.logger.user, config.flat))
    elif output == 'wandb':
      # elements.logger.WandBOutput: Weights & Biases へメトリクスを送信する。
      name = '/'.join(logdir.split('/')[-4:])
      outputs.append(elements.logger.WandBOutput(name))
    elif output == 'scope':
      # elements.logger.ScopeOutput: Scope ビューア（README 参照）向けの出力。
      outputs.append(elements.logger.ScopeOutput(elements.Path(logdir)))
    else:
      raise NotImplementedError(output)
  # elements.Logger: 上で作った outputs バックエンドへメトリクスを配信する中心。
  # step カウンタと multiplier（action repeat 換算）を持つ。
  logger = elements.Logger(step, outputs, multiplier)
  return logger


def make_replay(config, folder, mode='train'):
  """経験リプレイバッファを作る。
  consec = 「Replay から取った1本の長い時系列を、連続した何個の学習バッチに分割するか」 です。通常は 1 のままで問題ありません。
  先頭コンテキストとは時系列のウォームアップに使用する初期のステップ

  folder: 保存先サブディレクトリ名（例: 'replay', 'eval_replay'）
  mode:   'train' なら学習用サイズ・系列長、それ以外は評価用（小さめ）
  """
  # 1シーケンスの時間長・連続チャンク数は train / report で異なる。
  batlen = config.batch_length if mode == 'train' else config.report_length
  consec = config.consec_train if mode == 'train' else config.consec_report
  # 評価用リプレイは容量を 1/10 にする。
  capacity = config.replay.size if mode == 'train' else config.replay.size / 10
  # 実際に保存する系列長 = 連続チャンク + 先頭コンテキスト（RSSM 状態など）。
  length = consec * batlen + config.replay_context
  # バッチ全体がバッファ容量を超えないこと（設定ミス防止）。
  assert config.batch_size * length <= capacity

  # elements.Path: logdir/replay のようなサブディレクトリパスを組み立てる。
  # /= でパスを連結（Pathlib と同様）。replica ごとに別フォルダへ保存する。
  directory = elements.Path(config.logdir) / folder
  if config.replicas > 1:
    # レプリカごとに別ディレクトリへ書き込む。
    directory /= f'{config.replica:05}'
  kwargs = dict(
      length=length, capacity=int(capacity), online=config.replay.online,
      chunksize=config.replay.chunksize, directory=directory)

  # replay.fracs.uniform が 1 未満なら、
  # 「常に完全ランダムに引く」のではなく、複数のサンプリング戦略を混ぜる。
  #
  # ここでの戦略は3種類:
  #   1. uniform  : 全データを一様ランダムに選ぶ
  #   2. priority : 学習上重要そうなデータを優先して選ぶ
  #   3. recency  : 新しく追加されたデータをやや選びやすくする
  #
  # つまり「ランダム性は残しつつ、役に立ちそうな経験や新しい経験も
  # 多めに見る」という設定に切り替えている。
  if config.replay.fracs.uniform < 1 and mode == 'train':
    # prioritized replay は loss の値などを優先度として使う。
    # 低精度すぎる計算型だと priority が不安定になりやすいため、
    # ここでは bfloat16 / float32 のときだけ許可している。
    assert config.jax.compute_dtype in ('bfloat16', 'float32'), (
        'Gradient scaling for low-precision training can produce invalid loss '
        'outputs that are incompatible with prioritized replay.')
    # recency 用の重みを作る。
    # np.arange(1, capacity + 1) は [1, 2, 3, ...] なので、
    # 1 / n^a の形にすると先頭ほど大きく、後ろほど小さい重みになる。
    # selector 側ではこの配列を使って「新しいデータをやや優先する」
    # サンプリング分布を作る。
    recency = 1.0 / np.arange(1, capacity + 1) ** config.replay.recexp
    selectors = embodied.replay.selectors
    # Mixture は複数の selector を混ぜるクラス。
    # たとえば fracs が
    #   {uniform: 0.7, priority: 0.2, recency: 0.1}
    # なら、
    #   70% は一様サンプリング
    #   20% は優先度付きサンプリング
    #   10% は新しいデータ寄りサンプリング
    # のような感覚でデータを選ぶ。
    kwargs['selector'] = selectors.Mixture(dict(
        uniform=selectors.Uniform(),
        # priority は TD 誤差そのものではなく、この実装で定義された
        # replay priority 値（例: model loss など）を使ってサンプルを重み付けする。
        priority=selectors.Prioritized(**config.replay.prio),
        # recency は「最近の経験を少し重視したい」ための selector。
        recency=selectors.Recency(recency),
    ), config.replay.fracs)

  return embodied.replay.Replay(**kwargs)


def make_env(config, index, **overrides):
  """設定の task 名から対応する環境クラスを作り、ラッパをかけて返す。

  task の形式は '{suite}_{task}'。
  例: 'crafter_reward' → suite='crafter', task='reward'
      'atari_pong'     → suite='atari',   task='pong'
  index は並列環境の何番目か（シードをずらすのに使う）。
  """
  suite, task = config.task.split('_', 1)
  if suite == 'memmaze':
    from embodied.envs import from_gym
    import memory_maze  # noqa
  # suite 名 → 環境クラス（またはコンストラクタ）の対応表。
  # 文字列 'module:Class' は下で動的 import する。
  ctor = {
      'dummy': 'embodied.envs.dummy:Dummy',
      'gym': 'embodied.envs.from_gym:FromGym',
      'dm': 'embodied.envs.from_dmenv:FromDM',
      'crafter': 'embodied.envs.crafter:Crafter',
      'dmc': 'embodied.envs.dmc:DMC',
      'atari': 'embodied.envs.atari:Atari',
      'atari100k': 'embodied.envs.atari:Atari',
      'dmlab': 'embodied.envs.dmlab:DMLab',
      'minecraft': 'embodied.envs.minecraft:Minecraft',
      'loconav': 'embodied.envs.loconav:LocoNav',
      'pinpad': 'embodied.envs.pinpad:PinPad',
      'langroom': 'embodied.envs.langroom:LangRoom',
      'procgen': 'embodied.envs.procgen:ProcGen',
      'bsuite': 'embodied.envs.bsuite:BSuite',
      'memmaze': lambda task, **kw: from_gym.FromGym(
          f'MemoryMaze-{task}-v0', **kw),
  }[suite]
  if isinstance(ctor, str):
    # 'embodied.envs.crafter:Crafter' → module とクラスを取り出す。
    module, cls = ctor.split(':')
    module = importlib.import_module(module)
    ctor = getattr(module, cls)
  # configs.yaml の env.<suite> ブロック（画像サイズなど）を初期値にする。
  kwargs = config.env.get(suite, {})
  kwargs.update(overrides)
  if kwargs.pop('use_seed', False):
    # 環境ごとに異なるシードを割り当てる。
    kwargs['seed'] = hash((config.seed, index)) % (2 ** 32 - 1)
  if kwargs.pop('use_logdir', False):
    # elements.Path: 環境ごとのログ保存先（logdir/env0 など）を作る。
    kwargs['logdir'] = elements.Path(config.logdir) / f'env{index}'
  env = ctor(task, **kwargs)
  return wrap_env(env, config)


def wrap_env(env, config):
  """環境に共通ラッパを重ね、Agent が扱いやすい入出力にする。

  - NormalizeAction: 連続行動を [-1, 1] 付近に正規化
  - UnifyDtypes: 型を統一
  - CheckSpaces: 値が空間内か検査
  - ClipAction: 連続行動を範囲内にクリップ
  """
  for name, space in env.act_space.items():
    if not space.discrete:
      env = embodied.wrappers.NormalizeAction(env, name)
  env = embodied.wrappers.UnifyDtypes(env)
  env = embodied.wrappers.CheckSpaces(env)
  for name, space in env.act_space.items():
    if not space.discrete:
      env = embodied.wrappers.ClipAction(env, name)
  return env


def make_stream(config, replay, mode):
  """リプレイから学習用バッチを次々取り出すストリームを作る。

  Stateless: 毎回 replay.sample(...) を呼ぶ単純なイテレータ
  Consec:    連続した時間チャンクを連結し、系列学習用の長いバッチにする
  """
  fn = bind(replay.sample, config.batch_size, mode)
  stream = embodied.streams.Stateless(fn)
  stream = embodied.streams.Consec(
      stream,
      length=config.batch_length if mode == 'train' else config.report_length,
      consec=config.consec_train if mode == 'train' else config.consec_report,
      # 先頭に RSSM などのコンテキストを何ステップ付けるか。
      prefix=config.replay_context,
      # 学習時は連続性が厳密、レポート時は緩め、という違い。
      strict=(mode == 'train'),
      contiguous=True)

  return stream


# python dreamerv3/main.py ... で直接実行されたときだけ main() を呼ぶ。
# （他モジュールから import されただけでは学習を開始しない）
if __name__ == '__main__':
  main()
