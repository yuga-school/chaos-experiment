# 追加検証・再現確認スクリプト 実行手順（`outputs/code/README.md`）

## 1. 概要
`run_extra.py` は，卒業論文の付録Aのアルゴリズム（Chua 回路の RK4 積分，60,000 点サンプル集合，4ステージ構成，2進ビット極性割り当て，ステージ独立同期）を土台に，以下を一括実行する独立スクリプトである．既存の作業用スクリプトには一切依存しない．

1. **手順0（再現確認）**：論文と同一条件（$4 \times 4$ マス・$R=4$・$\Delta\tau=0.008$・$5{,}000$ 歩・先頭 $400$ 歩除外・$\mathrm{seed}=100 \sim 139$・$\gamma_{\mathrm{scale}}=0.80$）で提案手法・非同期・同相同期を再実行し，表5.1・表5.2の再現を確認する．
2. **手順1（統計検算）**：6.3節①の要約統計量からの Welch の $t$ 検定，および表5.2の8検定に対する Holm 補正を検算する．
3. **手順2 実験B（極性割り当ての構造確認と改良案）**：現行極性と事前定義した改良極性案について，$2 \times 2$ ブロック占有割合・同ブロック滞在割合・クリップ前点対称残差・5指標の40試行比較と4指標 Holm 補正検定を行う．
4. **手順2 実験C（$2 \times 2$ ブロック固定 Chua の追加比較）**：割線法で平均速度を提案手法（$1.0649\ \mathrm{cell/\tau}$）へ合わせた $2 \times 2$ ブロック固定 Chua を含め，全7方式を同一スクリプトで40試行比較する．
5. **手順2 実験D（予測されにくさの簡易評価）**：ウォームアップ $1{,}500$ 歩（$12\tau$）後の状態に大きさ $\varepsilon \in \{0.01, 0.0001\}$ の誤差を加え，300試行（$\mathrm{seed}=300 \sim 599$）$\times$ 4台で $h = 1 \sim 40\tau$ の同一マス一致率・当てずっぽう水準・予測可能時間を算出し，曲線図を生成する．

## 2. 動作環境
- Python 3.10 以上
- 必要ライブラリ：`numpy`，`scipy`，`matplotlib`
- 日本語フォント（図のラベル用）：Windows 環境の `Yu Gothic` / `Meiryo` / `MS Gothic`（存在しない場合は自動で `DejaVu Sans` にフォールバック）

## 3. 実行方法
ワークスペースルート（`d:\chaos-experiment`）または `outputs\code` から以下を実行する（標準出力を逐次確認する場合は `-u` オプションを付ける）．

```powershell
python -u d:\chaos-experiment\outputs\code\run_extra.py
```

- 実行時間の目安：約 3 分（実測 175.6 秒，うち約 125 秒が実験Dの300試行計算）．

## 4. 出力ファイル一覧（`outputs/results/`）
| ファイル名 | 内容 |
| :--- | :--- |
| `step0_reproduction.csv` | 手順0：論文値と再現値の比較および $2\mathrm{SE}$ 判定 |
| `step1_sec63_welch_check.csv` | 手順1：6.3節①（条件1対条件2 重複率）の要約統計量からの Welch 検定結果 |
| `step1_stats_check.csv` | 手順1：表5.2の8検定に対する Holm 補正係数の検算一覧 |
| `expB_polarity_structure.csv` | 実験B：現行極性 vs 改良極性案の占有ブロック数・同ブロック率・点対称残差 |
| `expB_polarity_comparison.csv` | 実験B：現行極性 vs 改良極性案の5指標（40試行集計） |
| `expB_polarity_tests.csv` | 実験B：現行極性 vs 改良極性案の4指標 Holm 補正検定結果 |
| `expC_baselines_comparison.csv` | 実験C：$2 \times 2$ ブロック固定 Chua を含む全7方式の統一40試行比較 |
| `expD_predictability_eps0.01.csv` | 実験D：$\varepsilon = 0.01$ における $h = 1 \sim 40\tau$ の一致率・当てずっぽう水準 |
| `expD_predictability_eps0.0001.csv` | 実験D：$\varepsilon = 0.0001$ における $h = 1 \sim 40\tau$ の一致率・当てずっぽう水準 |
| `expD_summary_table.csv` | 実験D：$h = 5, 10, 20, 40\tau$ の一致率・当てずっぽう水準・予測可能時間の要約表 |
| `expD_predictability_curves.png` | 実験D：$\varepsilon = 0.01, 0.0001$ の予測一致率曲線図（200 dpi，日本語ラベル） |
