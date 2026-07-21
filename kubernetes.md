# Kubernetes 入門（DreamerV3 との関係）

このドキュメントは、**Kubernetes（クーバネティス、略称 K8s）** が何か、なぜ使うのか、そして **このリポジトリの `main.py` とどう関係するか** を、初学者向けにまとめたものです。

> **結論から言うと**: ローカル1台で `python dreamerv3/main.py --configs debug` のように回すだけなら、Kubernetes は**不要**です。  
> Kubernetes は「複数マシン・複数コンテナで大規模実験を安定して回す」ための**実行基盤**です。

---

## 1. Kubernetes とは何か

**Kubernetes は、コンテナ化されたアプリをクラスタ（複数台のサーバー群）上で動かすための管理システム** です。

### たとえ話

| 現実世界 | Kubernetes |
|----------|------------|
| 工場の生産ライン | クラスタ（Node の集まり） |
| 1台の作業ロボット | Pod（コンテナを1つ以上載せた実行単位） |
| 「この部品を3台で作れ」という指示書 | Job / Deployment などのマニフェスト（YAML） |
| 工場長 | Kubernetes 本体（スケジューラ・監視・再起動） |

普段 `python dreamerv3/main.py ...` を **自分のPCや1台のサーバー** で実行するのに対し、Kubernetes では同じコマンドを **Docker イメージに入れたうえで、クラスタ上の複数 Pod に分配して起動** します。

### コンテナとの関係

- **Docker**: アプリと依存関係を「箱（イメージ）」にまとめる技術
- **Kubernetes**: その箱を **何個・どのマシンで・いつ・失敗したらどうするか** を管理する

このリポジトリには `Dockerfile` があり、Docker イメージを作れるようになっています。Kubernetes はそのイメージを **クラスタ上で量産・運用する** ための次のレイヤです。

---

## 2. 何のために使うのか（目的）

主な目的は次のとおりです。

| 目的 | 説明 |
|------|------|
| **スケール** | 環境シミュレーションや学習を、1台では足りないときに複数マシンへ分散 |
| **再現性** | 同じ Docker イメージ + 同じ YAML → どの Node でも同じ環境 |
| **耐障害性** | Pod が落ちても Kubernetes が再起動・別 Node へ再配置 |
| **資源管理** | GPU 付き Node だけに Job を載せる、メモリ上限を設定する、など |
| **バッチジョブ** | 「100個のワーカーを起動して終わったら片付ける」ような **Job** 向き |

機械学習・強化学習では、次のような場面で使われます。

- 環境ワーカーを **別マシン** に分離（CPU 多め）
- 学習（GPU）とデータ収集（CPU）を **物理的に分ける**
- 大規模実験を **夜間バッチ** としてクラスタに投げる

---

## 3. 最低限覚える用語

初学者が最初に押さえる5語です。

| 用語 | 意味 |
|------|------|
| **Cluster** | Kubernetes が管理するサーバー群全体 |
| **Node** | クラスタ内の1台のマシン（GPU 付き Node など） |
| **Pod** | コンテナを載せて動かす最小単位（通常1 Pod = 1プロセス群） |
| **Job** | 「N 個の Pod を起動し、終わったら成功/失敗を報告する」バッチ向けリソース |
| **Manifest (YAML)** | 「こういう Pod をこう動かせ」と Kubernetes に渡す設定ファイル |

その他、よく出る語:

- **Deployment**: 常時起動するサービス向け（Web API など）
- **Service**: Pod へのネットワーク入口
- **ConfigMap / Secret**: 設定やパスワードの注入
- **Namespace**: クラスタ内の論理的分区

DreamerV3 の分散学習イメージには **Job** が特に近いです（「ワーカーを N 個起動して学習」）。

---

## 4. このリポジトリと Kubernetes の関係

### 4.1 通常のローカル実行（Kubernetes 不要）

```sh
python dreamerv3/main.py \
  --logdir ~/logdir/dreamer/{timestamp} \
  --configs crafter \
  --run.train_ratio 32
```

このとき `configs.yaml` のデフォルトは:

```yaml
replica: 0
replicas: 1
script: train
```

- **replica**: 「自分は N 個のうち何番目のプロセスか」（0 始まり）
- **replicas**: 「全体で何個のプロセス/ワーカーがいるか」

1台・1プロセスなら `0 / 1` のまま動きます。**Kubernetes を意識する必要はありません。**

### 4.2 `main.py` にある Kubernetes 向けコード

```python
# Kubernetes Job などでは JOB_COMPLETION_INDEX で何番目のレプリカかが渡る。
if 'JOB_COMPLETION_INDEX' in os.environ:
  config = config.update(replica=int(os.environ['JOB_COMPLETION_INDEX']))
print('Replica:', config.replica, '/', config.replicas)
```

**何をしているか**

- Kubernetes **Job** で複数 Pod を起動すると、各 Pod に **環境変数 `JOB_COMPLETION_INDEX`** が自動で入る（0, 1, 2, ...）
- `main.py` はそれを読んで **`config.replica` を上書き** する
- 手動で `--replica 3` を渡す代わりに、**「Kubernetes が割り当てた番号」を使う** 仕組み

つまりこの数行は、「クラスタ上で同じコマンドを N 回起動したとき、各 Pod が **自分の役割（何番目か）** を自動判別する」ためのフックです。

### 4.3 `replica` が効く場所

| 場所 | 挙動 |
|------|------|
| `make_replay` | `replicas > 1` のとき、リプレイ保存先が `logdir/replay/00003/` のように **replica ごとに分かれる** |
| `make_agent` | 複数 replica 時、チェックポイント共有用に logdir の親ディレクトリを参照 |
| `script: parallel_env` | `replica >= envs` なら **評価用環境** ワーカーとして動く |
| `embodied/core/clock.py` | 複数 replica 間でログタイミングを揃える（`clock_addr` 使用時） |

---

## 5. 分散学習の2レイヤ（混同しやすい点）

DreamerV3 には **Kubernetes なしでも使える並列** と **Kubernetes でさらに広げる並列** があります。

```
┌─────────────────────────────────────────────────────────────┐
│ レイヤ A: 1台のマシン内の並列（Kubernetes 不要）               │
│   script: train  → Driver が複数 env を multiprocessing       │
│   script: parallel → portal で agent/env/replay をプロセス分割 │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼ さらに大きくしたいとき
┌─────────────────────────────────────────────────────────────┐
│ レイヤ B: 複数マシン / 複数 Pod（Kubernetes が活きる）        │
│   同じ Docker イメージを Job で N Pod 起動                    │
│   JOB_COMPLETION_INDEX → replica 番号                         │
│   script: parallel_env / parallel_replay などを Pod ごとに分ける │
└─────────────────────────────────────────────────────────────┘
```

| script | 典型的な用途 |
|--------|--------------|
| `train` | 1プロセス系。Driver 内で env 並列 |
| `parallel` | 1台内で agent / env / replay / logger をプロセス分割 |
| `parallel_env` | **環境ワーカー1つ** だけ起動（Kubernetes Job の1 Pod 向け） |
| `parallel_replay` | **リプレイサーバー1つ** だけ起動 |
| `parallel_envs` | 複数 env ワーカーを1 Pod 内で起動 |

Kubernetes 上では、例えば次のように **役割ごとに Pod を分ける** イメージです。

```
Pod 0 (replica=0): script=parallel      … メイン（agent + logger）
Pod 1 (replica=1): script=parallel_env  … 学習 env #0
Pod 2 (replica=2): script=parallel_env  … 学習 env #1
...
Pod K:             script=parallel_replay … リプレイサーバー
```

（実際の構成はクラスタ運用者が YAML で決めます。このリポジトリには Kubernetes 用 YAML は同梱されていません。）

---

## 6. データの流れ（Kubernetes 上のイメージ）

```
  [Kubernetes Job]
        │
        ├── Pod 0 (JOB_COMPLETION_INDEX=0) ──► replica=0, env ワーカー
        ├── Pod 1 (JOB_COMPLETION_INDEX=1) ──► replica=1, env ワーカー
        └── Pod 2 (JOB_COMPLETION_INDEX=2) ──► replica=2, replay サーバー
                    │
                    │  portal / TCP で通信
                    ▼
        観測・行動・遷移が replay / logger へ集約
                    │
                    ▼
        共有 logdir（ローカル disk または NFS / GCS など）
        metrics.jsonl, ckpt/, replay/00000/ ...
```

ポイント:

- **各 Pod は同じ `main.py` を実行** するが、`script` と `replica` で役割が変わる
- **`JOB_COMPLETION_INDEX` があると replica 番号を手動指定しなくてよい**
- ログやチェックポointは **共有ストレージ** に書く設計が多い（Node ローカル disk だけだと Pod が消えるとデータも消える）

---

## 7. 実際の使い方（概念レベル）

このリポジトリ単体では `kubectl apply -f job.yaml` 用のファイルは付いていません。  
一般的な流れは次のとおりです。

### ステップ 1: Docker イメージを作る

```sh
docker build -t my-dreamerv3:latest .
```

### ステップ 2: イメージをクラスタが pull できる場所へ push

（例: Google Container Registry, Amazon ECR, 社内レジストリ）

### ステップ 3: Kubernetes Job の YAML を書く（イメージ例）

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: dreamerv3-train
spec:
  completions: 4          # 合計 4 Pod（replicas に相当）
  parallelism: 4          # 同時に 4 個起動
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: dreamerv3
        image: my-dreamerv3:latest
        command: ["python", "dreamerv3/main.py"]
        args:
          - "--logdir=/logs/experiment1"
          - "--configs=crafter"
          - "--replicas=4"
          - "--script=parallel_env"   # Pod ごとに script を変える構成もあり
        env:
          # JOB_COMPLETION_INDEX は Job が自動注入（手動設定不要）
        resources:
          limits:
            nvidia.com/gpu: 0        # env ワーカーなら CPU のみ、など
        volumeMounts:
          - mountPath: /logs
            name: shared-logs
      volumes:
        - name: shared-logs
          persistentVolumeClaim:
            claimName: dreamerv3-logs-pvc
```

### ステップ 4: クラスタに投入

```sh
kubectl apply -f job.yaml
kubectl get pods
kubectl logs <pod-name>
```

**初学者向けメモ**: 上記 YAML は「こういうものを書く」という**概念例**です。GPU Node の選択（`nodeSelector`）、ネットワーク、共有ストレージはクラスタ環境ごとに異なります。

---

## 8. ローカル開発者が知っておけば十分なこと

| 質問 | 答え |
|------|------|
| 今すぐ Kubernetes を入れる必要ある？ | **ない**（単機 `train` で十分） |
| `JOB_COMPLETION_INDEX` とは？ | Job の Pod に付く **連番（0, 1, 2, ...）** |
| `replica` / `replicas` とは？ | 分散実行時の **自分の番号 / 全体数** |
| `parallel` と Kubernetes の関係は？ | `parallel` は1台内のプロセス分割。Kubernetes はそれを **複数マシンに広げる外側の枠** |
| この repo を clone しただけで K8s 学習が走る？ | **走らない**。クラスタと YAML は別途必要 |

ローカルで replica の挙動だけ試すなら、環境変数を手動で渡せます。

```sh
JOB_COMPLETION_INDEX=2 python dreamerv3/main.py \
  --logdir ~/logdir/replica_test \
  --configs debug \
  --replicas 4 \
  --script parallel_env
# → Replica: 2 / 4 と表示され、replica=2 として動作
```

---

## 9. `main.py` 読み解きチェックリスト

Kubernetes 関連だけに絞った確認項目:

- [ ] Kubernetes は **コンテナをクラスタで動かす管理システム** だと説明できる
- [ ] ローカル1台の通常学習では **replica=0, replicas=1 のまま** でよい
- [ ] `JOB_COMPLETION_INDEX` は **Job が Pod に渡す番号** で、`config.replica` に入る
- [ ] `replicas > 1` のとき replay の保存パスが **replica ごとに分かれる**
- [ ] `script: parallel_*` は **役割分割** のためのモードで、K8s 上では Pod ごとに使い分ける
- [ ] このリポジトリの `Dockerfile` は **イメージ作成用**、Kubernetes YAML は **同梱されていない**

---

## 10. もっと学ぶとき

- [Kubernetes 公式ドキュメント（日本語）](https://kubernetes.io/ja/docs/home/)
- [Kubernetes Job](https://kubernetes.io/docs/concepts/workloads/controllers/job/) — `JOB_COMPLETION_INDEX` の仕様
- このリポジトリ内: `CODE_GUIDE.md` §4（実験基盤）、`embodied/run/parallel.py`（1台内の分散の中身）

---

## まとめ

| 項目 | 内容 |
|------|------|
| **Kubernetes とは** | コンテナアプリをクラスタ上でスケール・運用する仕組み |
| **目的** | 大規模・分散・再現可能・耐障害な実験実行 |
| **この repo での接点** | `JOB_COMPLETION_INDEX` → `replica`、`replicas` 設定、`parallel_*` script |
| **初学者の最初の一歩** | まず `script: train` をローカルで理解し、K8s は「必要になったら」でよい |

アルゴリズムや実験基盤（ログ・環境・設定）の読み方は `CODE_GUIDE.md` を参照してください。
