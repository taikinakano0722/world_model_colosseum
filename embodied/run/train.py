"""
最も基本的な学習ループ。

このファイルの役割は、Dreamer 固有の損失を実装することではなく、
次の4つをひたすら回し続けること:

1. 環境を進めて経験を集める
2. 経験を Replay に蓄える
3. Replay からバッチを引いて agent.train() を呼ぶ
4. 定期的にログ・レポート・チェックポイント保存を行う

アルゴリズムの詳細は agent 側に閉じ込めてあり、このループは
「Agent という部品をどう運転するか」に集中している。
"""

import collections
from functools import partial as bind

import elements
import embodied
import numpy as np


def train(make_agent, make_replay, make_env, make_stream, make_logger, args):
  """単一の学習ループを開始する。

  引数の make_* は「今すぐオブジェクト本体」ではなく、
  必要になったときに Agent / Replay / Env / Logger を作る関数。
  これにより main.py 側で設定を固定したうえで、ここでは
  実行順だけに集中できる。
  """

  agent = make_agent()
  replay = make_replay()
  logger = make_logger()

  logdir = elements.Path(args.logdir)
  step = logger.step
  # CPU/GPU/メモリなどの使用状況を取得する。
  usage = elements.Usage(**args.usage)
  # train() が返す損失や学習メトリクスを一時的に集約する。
  train_agg = elements.Agg()
  # 完了したエピソード群の統計をログ前にまとめる。
  epstats = elements.Agg()
  # 各 worker ごとに、進行中エピソードの統計を保持する。
  episodes = collections.defaultdict(elements.Agg)
  # 環境を回す側の処理速度を測る。
  policy_fps = elements.FPS()
  # 学習側の処理速度を測る。
  train_fps = elements.FPS()

  # 1回の勾配更新で消費する「時間方向を含めたサンプル数」。
  # 例: batch_size=16, batch_length=64 なら 1 update あたり 1024 ステップ分。
  batch_steps = args.batch_size * args.batch_length
  # train_ratio は「環境から集める何ステップにつき、何ステップ分学習するか」の比率。
  # should_train(step) は、その時点で何回 train() を呼ぶべきかを返す。
  should_train = elements.when.Ratio(args.train_ratio / batch_steps)
  # 一定時間ごとにログを出すかどうかを判定するタイマー。step数ではなく時間で判断．
  should_log = embodied.LocalClock(args.log_every)
  # 一定時間ごとに追加レポートを作るかどうかを判定するタイマー。
  should_report = embodied.LocalClock(args.report_every)
  # 一定時間ごとにチェックポイントを保存するかどうかを判定するタイマー。
  should_save = embodied.LocalClock(args.save_every)

  @elements.timer.section('logfn')
  def logfn(tran, worker):
    # 環境が1ステップ進むたびに呼ばれ、エピソード統計を集めるコールバック。
    # tran: そのステップの遷移データ（obs, action, reward, is_first, is_last など）
    # worker: 並列環境の番号（0, 1, 2, ...）。どの環境から来たデータかを識別する。

    # worker ごとに「今進行中のエピソード統計」を持つ。
    episode = episodes[worker]
    # 新しいエピソードが始まったら、前のエピソードの集計を捨てて初期化する。
    tran['is_first'] and episode.reset()
    # エピソード中の累積報酬（最終的な score になる）。
    episode.add('score', tran['reward'], agg='sum')
    # エピソードの長さ（ステップ数）。1 ステップごとに +1 する。
    episode.add('length', 1, agg='sum')
    # 各ステップの reward を時系列で保持。あとで reward_rate を計算する。
    episode.add('rewards', tran['reward'], agg='stack')
    # tran 内のその他の情報も、種類に応じてエピソード統計へ追加する。
    for key, value in tran.items():
      # uint8 の 3次元配列は画像（例: image）とみなす。
      if value.dtype == np.uint8 and value.ndim == 3:
        # 可視化コストを抑えるため、代表として worker 0 のフレームだけ保存する。
        if worker == 0:
          episode.add(f'policy_{key}', value, agg='stack')
      # agent が log/ で始まるキー名で渡すスカラ値（方策の内部指標など）。
      elif key.startswith('log/'):
        assert value.ndim == 0, (key, value.shape, value.dtype)
        # 同じキーを avg / max / sum の3通りで集計しておく。
        episode.add(key + '/avg', value, agg='avg')
        episode.add(key + '/max', value, agg='max')
        episode.add(key + '/sum', value, agg='sum')
    # エピソード終了時だけ、まとめてログ用データを出力する。
    if tran['is_last']:
      result = episode.result()
      # score / length は即時ログ。prefix='episode' なので episode/score として記録される。
      logger.add({
          'score': result.pop('score'),
          'length': result.pop('length'),
      }, prefix='episode')
      rew = result.pop('rewards')
      # 連続ステップ間で reward が 0.01 以上変化した割合。
      # reward がどれだけ「動いているか」を見る補助指標。
      if len(rew) > 1:
        result['reward_rate'] = (np.abs(rew[1:] - rew[:-1]) >= 0.01).mean()
      # 画像や log/* など残りの統計は epstats に一旦ため、should_log 時にまとめて出力する。
      epstats.add(result)

  # make_env(i) を env 数ぶん並べ、Driver がそれらをまとめて回す。
  fns = [bind(make_env, i) for i in range(args.envs)]
  driver = embodied.Driver(fns, parallel=not args.debug)
  # on_step に登録した関数は、各環境遷移ごとに毎回呼ばれる。
  driver.on_step(lambda tran, _: step.increment())
  driver.on_step(lambda tran, _: policy_fps.step())
  driver.on_step(replay.add)
  driver.on_step(logfn)

  # Replay を読むストリームを train 用と report 用で分ける。
  # report は学習ではなく、可視化や追加メトリクス計算に使う。
  stream_train = iter(agent.stream(make_stream(replay, 'train')))
  stream_report = iter(agent.stream(make_stream(replay, 'report')))

  # carry は RNN / RSSM の内部状態。
  # train と report は用途が違うので別々に持つ。
  carry_train = [agent.init_train(args.batch_size)]
  carry_report = agent.init_report(args.batch_size)

  def trainfn(tran, worker):
    #train用の関数
    # リプレイが十分たまるまでは学習しない。
    if len(replay) < args.batch_size * args.batch_length:
      return
    for _ in range(should_train(step)):
      with elements.timer.section('stream_next'):
        batch = next(stream_train)
      carry_train[0], outs, mets = agent.train(carry_train[0], batch)
      train_fps.step(batch_steps)
      if 'replay' in outs:
        replay.update(outs['replay'])
      train_agg.add(mets, prefix='train')
  driver.on_step(trainfn)

  # step / agent / replay をひとまとめに保存・再開できるようにする。
  cp = elements.Checkpoint(logdir / 'ckpt')
  cp.step = step
  cp.agent = agent
  cp.replay = replay
  if args.from_checkpoint:
    elements.checkpoint.load(args.from_checkpoint, dict(
        agent=bind(agent.load, regex=args.from_checkpoint_regex)))
  cp.load_or_save()

  print('Start training loop')
  # Driver が呼ぶ policy には mode='train' を固定して渡す。
  policy = lambda *args: agent.policy(*args, mode='train')
  driver.reset(agent.init_policy)
  while step < args.steps:

    # まず少し環境を進めてデータを集める。
    driver(policy, steps=10)

    if should_report(step) and len(replay):
      # report は「学習しない forward」で、可視化や open-loop 予測などを出す用途。
      agg = elements.Agg()
      for _ in range(args.consec_report * args.report_batches):
        carry_report, mets = agent.report(carry_report, next(stream_report))
        agg.add(mets)
      logger.add(agg.result(), prefix='report')

    if should_log(step):
      # ここまで add() でためていた統計をまとめて出力。
      logger.add(train_agg.result())
      logger.add(epstats.result(), prefix='epstats')
      logger.add(replay.stats(), prefix='replay')
      logger.add(usage.stats(), prefix='usage')
      logger.add({'fps/policy': policy_fps.result()})
      logger.add({'fps/train': train_fps.result()})
      logger.add({'timer': elements.timer.stats()['summary']})
      logger.write()

    if should_save(step):
      cp.save()

  logger.close()
