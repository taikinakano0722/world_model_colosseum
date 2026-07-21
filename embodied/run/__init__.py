"""
学習・評価の「実行ループ」を集めたパッケージ。

ここにある関数は、Agent / Env / Replay / Logger の具体実装そのものではなく、
それらをどう組み合わせて実験を回すかを担当する。

- train      : 通常の学習ループ
- train_eval : 学習しながら定期的に評価も行うループ
- eval_only  : 学習済みモデルの評価だけを行うループ
- parallel   : agent / env / replay / logger を別プロセスに分ける大規模実行
"""

from .eval_only import eval_only
from .train import train
from .train_eval import train_eval

from . import parallel
