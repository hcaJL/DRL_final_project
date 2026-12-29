# 利用碎形特徵改善網路頻寬分配（DQN）

Deep RL and its Applications 期末專題的完整程式碼。實驗的互動版在 <https://hcajl.github.io/DRL_final_project/>。

**研究問題：**把網路流量的碎形特徵（Hurst 指數 Ĥ）放進 DQN agent 的 state，頻寬分配能不能變好？如果有幫助，這個效果是碎形特徵獨有的，還是其他從長歷史算出來的統計量也做得到？

**做法概要：**模擬一條緩衝區有限的佇列。agent 每個時槽從 7 個頻寬等級中選一個，目標是讓「頻寬成本＋延遲＋掉包」最低。流量用 fGn 產生，每隔 600 到 1500 個時槽在 H = 0.5（無記憶）和 H = 0.85（長記憶）之間切換。五個實驗組只差在 state 放了什麼，每組訓練 5 個隨機種子，再和 6 種人工規則比較。最後把訓練好的 agent 直接放到 1989 年 Bellcore 的真實網路流量上測試。

---

## 1. 建立環境

### 需要的東西

- **Python 3.10 到 3.13**（建議 3.11 或 3.12，各套件支援最完整）
- 不需要 GPU，所有實驗都在 CPU 上跑
- 約 3 GB 硬碟空間（大部分是 PyTorch）

### 步驟一：建立虛擬環境

虛擬環境可以讓這個專案的套件和電腦上其他專案分開，避免版本衝突。以下兩種方式擇一即可。

**方式 A：使用 Python 內建的 venv**

在專案資料夾（也就是這份 README 所在的資料夾）打開終端機。

Windows（PowerShell）：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

如果 PowerShell 顯示「無法載入，因為這個系統上已停用指令碼執行」，先執行下面這行再重試：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

macOS／Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

啟用成功後，終端機每一行開頭會出現 `(.venv)`。之後每次重新打開終端機，都要再執行一次啟用指令。

**方式 B：使用 conda（Anaconda／Miniconda）**

```bash
conda create -n fractal_bw python=3.11
conda activate fractal_bw
```

### 步驟二：安裝套件

建議先單獨安裝 CPU 版的 PyTorch。預設的 PyTorch 會連 GPU 套件一起下載，檔案大很多，而這個專案用不到 GPU。

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 步驟三：確認安裝成功

```bash
python -c "import torch, gymnasium, stable_baselines3; print('OK', torch.__version__)"
```

印出 `OK` 和版本號就代表環境建好了。

### 我實際使用的版本

| 套件 | 版本 |
|---|---|
| Python | 3.13 |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| torch | 2.5.1 |
| gymnasium | 1.4.0 |
| stable-baselines3 | 2.9.2 |
| matplotlib | 3.11.2 |

`requirements.txt` 寫的是最低版本，裝較新的版本通常也能執行。

### 中文字型（只影響畫圖）

`analyze.py` 畫的圖有中文標籤，會依序尋找 Noto Sans CJK、微軟正黑體（Microsoft JhengHei）、蘋方（PingFang TC）。Windows 和 macOS 內建的字型就夠用。如果圖上的中文變成方框，請安裝 [Noto Sans CJK](https://github.com/notofonts/noto-cjk)。

---

## 2. 執行程式

以下指令都在專案資料夾、已啟用虛擬環境的狀態下執行。

### 先做一次快速測試（約 1 分鐘）

```bash
python data.py
python train.py raw_H 0 20000
```

第一行產生流量資料，第二行用 B 組（加入 Ĥ）訓練 2 萬步，再到全部測試流量上評估。我在 2 核 CPU 上總共花了約 35 秒，最後印出類似下面這行就代表流程正常：

```
raw_H 0 8s test cost 14.76 onoff 14.992
```

只訓練 2 萬步時成本會比正式結果（約 14.2）高，這是正常的。

### 完整重現報告的所有結果

| 步驟 | 指令 | 做什麼 | 所需時間（2 核 CPU） |
|---|---|---|---|
| 1 | `python data.py` | 產生並快取固定的流量資料集 | 約 5 秒 |
| 2 | `python eval_baselines.py` | 調整並評估 6 種人工規則 | 約 3 分鐘 |
| 3 | `python run_all.py` | 5 個實驗組 × 5 個種子，每次 50 萬步 | 約 1.5 小時 |
| 4 | `python run_all.py --modes raw_H --seeds 0 1 2 --config v1 --outdir results/v1_500k` | 用第一版訓練設定再跑 B 組，給 `fig7_stability.png` 比較用 | 約 10 分鐘 |
| 5 | `python analyze.py` | 彙整結果、做統計檢定、畫出 fig1 到 fig7 | 約 1 分鐘 |
| 6 | `python real_trace.py` | 把 Bellcore 真實流量轉成每槽封包數，和模擬流量比較，並測試已訓練好的 A 到 D 組與人工規則，畫出 fig10、fig11 | 約 4 到 8 分鐘 |

幾點說明：

- `run_all.py` 預設同時跑 2 個訓練，每個大約佔用一個 CPU 核心。電腦核心較多時可以加 `--jobs 4` 加快速度。
- `run_all.py` 會跳過已經有結果檔的組合，所以中途中斷後直接重新執行即可，會從沒跑完的地方繼續。
- 這個資料夾的 `results/` 已經附上我跑完的所有結果。只想重畫圖或重新看統計數字的話，可以跳過步驟 2 到 4，直接執行步驟 1、5、6。步驟 6 若只想重畫圖，可以改用 `python real_trace.py --figures`。步驟 1 一定要先跑，因為 `analyze.py` 需要流量資料，而資料檔太大沒有附上，不過每次產生的結果都完全相同。

### 只跑某一組

```bash
python train.py <組別> <種子> [訓練步數]
```

例如 `python train.py raw_stats 3 500000`，就是 C 組、種子 3、訓練 50 萬步。

### 可以調整的環境變數

| 變數 | 預設值 | 作用 |
|---|---|---|
| `OUTDIR` | `results` | 結果檔要存到哪個資料夾 |
| `GAMMA` | `0.9` | DQN 的折扣因子 γ |
| `CONFIG` | （不設） | 設成 `v1` 會改用第一版的訓練設定 |

設定方式在 Windows PowerShell 是 `$env:GAMMA="0.95"`，在 macOS／Linux 是在指令前面加上 `GAMMA=0.95`。

---

## 3. 每份程式在做什麼

整個流程的資料流向是：

```
traffic.py ─┐
            ├─► data.py ──► results/banks.pkl（固定的流量資料集）
features.py ┘                     │
                                  ▼
             env.py（佇列環境）◄──┤
                │                 │
     ┌──────────┴──────────┐      │
     ▼                     ▼      │
baselines.py          train.py ◄──┘
     │                     ▲
     ▼                     │
eval_baselines.py     run_all.py（批次呼叫 train.py）
     │                     │
     ▼                     ▼
results/baselines.json  results/<組別>_s<種子>.json / .zip
     └──────────┬──────────┘
                ▼
           analyze.py ──► figures/fig1–7、results/summary.json

real/BC-*.TL.Z（真實流量）＋ 訓練好的模型 ──► real_trace.py ──► figures/fig10–11、results/real_summary.json
```

### `traffic.py`：產生流量

負責產生模擬的網路流量，也就是每個時槽到達的封包數。

- `fgn(n, H, rng)`：用 Davies–Harte 法（循環嵌入加上 FFT）精確產生長度 n、指定 Hurst 指數 H 的 fractional Gaussian noise。
- `fgn_autocov(k, H)`：fGn 的理論自相關函數。`baselines.py` 會用它來算最佳線性預測。
- `regime_fgn(...)`：主實驗用的流量。每隔 600 到 1500 個時槽，在 H = 0.5 和 H = 0.85 之間切換一次，到達量為 max(0, 10 + 4 × fGn)。會同時回傳每個時槽的真實 H。
- `onoff(...)`：泛化測試用的流量。由 50 個使用者疊加而成，每個使用者在「傳送」和「閒置」之間切換。長記憶時段的切換時間服從重尾的 Pareto 分布（α = 1.3，理論上 H = 0.85），無記憶時段則讓每個使用者每槽獨立以一半機率傳送（H = 0.5）。兩種時段都標準化成相同的平均值和標準差，所以只差在相關結構。

### `features.py`：從過去流量計算特徵

所有特徵都只用到「做決定之前」的資料，不會偷看未來。為了模擬實際的監測器，每 8 個時槽才更新一次，中間沿用上一次的數值。

- `dfa_hurst_windows(X)`：用 DFA（去趨勢波動分析）一次估計很多個窗口的 Hurst 指數 Ĥ。做法是把序列累加成輪廓、切成長度 4、8、16、32、64 的小段、去掉每段的線性趨勢，殘差大小在 log–log 圖上的斜率就是 Ĥ。
- `rolling_features(a, L=256)`：對整條流量算出每個時槽的 Ĥ、lag-1 自相關 ρ̂₁、變異係數，都用最近 256 個時槽計算。

### `env.py`：佇列環境（Gymnasium 介面）

- `BandwidthEnv`：每一步的流程是 agent 選擇頻寬 c，接著有 a 個封包到達，服務 min(佇列 + a, c) 個，超過緩衝區 30 的部分丟棄。成本 = 1 × 頻寬 + 2 × 佇列長度 + 5 × 掉包數，reward = −成本 / 10。
  - action：7 個頻寬等級（6、8、10、12、14、16、18）
  - 訓練時每個 episode 從資料集中隨機截取 1000 個時槽，評估時（`full_episodes=True`）則跑完整條流量
- `obs_mode` 決定 state 的內容，對應報告中的五個實驗組：

| 組別 | `obs_mode` | state 內容 |
|---|---|---|
| A | `raw` | 最近 8 槽到達量、目前佇列長度、上一槽頻寬 |
| B | `raw_H` | A ＋ DFA 估計的 Ĥ |
| C | `raw_stats` | A ＋ lag-1 自相關與變異係數 |
| D | `raw_L` | 把 8 槽換成最近 256 槽的原始到達量 |
| E | `raw_trueH` | A ＋ 真實的 H（上限） |

- `make_bank(...)`：產生一批流量，並把特徵一起算好。

### `data.py`：固定的流量資料集

第一次執行時產生資料並存到 `results/banks.pkl`，之後直接讀取。每種資料使用固定的亂數種子，所以在任何電腦上產生的資料都完全相同。

| 資料集 | 數量 × 長度 | 用途 |
|---|---|---|
| `train` | 64 條 × 6000 槽 | 訓練 DQN、調整人工規則 |
| `val` | 2 條 × 2000 槽 | 畫學習曲線 |
| `test` | 32 條 × 6000 槽 | fGn 測試 |
| `onoff` | 16 條 × 6000 槽 | Pareto ON/OFF 泛化測試 |

### `baselines.py`：人工規則

除了隨機和固定頻寬，其他規則都是「先預測這個時槽的到達量 â，再選能涵蓋 â + 佇列/τ + m 的最小頻寬等級」，差別只在怎麼預測：

| 規則 | 怎麼預測到達量 |
|---|---|
| `random` | 不預測，隨機選頻寬 |
| `fixed` | 不預測，永遠用同一個頻寬等級 |
| `queue` | 永遠預測為平均值 10，只靠佇列長度調整 |
| `movavg` | 最近 8 槽的平均 |
| `ewma` | 指數加權移動平均 |
| `hhat_lp` | 把 Ĥ 代入 fGn 的自相關公式，用最近 64 槽算最佳線性預測（手寫的碎形規則） |
| `oracle_lp` | 同上，但用真實的 H（參考上限） |

### `eval_baselines.py`：評估人工規則

在 8 條訓練流量上，用格點搜尋找出每種規則最好的 τ 和 m，再到 fGn 與 ON/OFF 測試流量上評估。結果存到 `results/baselines.json`。

### `train.py`：訓練並評估一個 DQN

用法是 `python train.py <組別> <種子> [步數]`。

- 使用 Stable-Baselines3 的 DQN：Q 網路為兩層、各 128 個神經元；學習率從 3×10⁻⁴ 線性遞減到 1×10⁻⁵；γ = 0.9；batch 256；replay buffer 20 萬；target network 每 4000 步同步一次；ε 在前 20% 的步數從 1 降到 0.02。
- 訓練期間每 2 萬步在驗證流量上評估一次，用來畫學習曲線。
- 訓練結束後，在全部 fGn 與 ON/OFF 測試流量上評估，分別記錄整體以及 H = 0.5、H = 0.85 兩種時段的成本。
- 輸出 `<組別>_s<種子>.json`（數據）和 `<組別>_s<種子>.zip`（訓練好的模型，可以用 `DQN.load` 讀回來）。

### `run_all.py`：批次訓練

依序（或平行）呼叫 `train.py`，跑完所有組別和種子的組合。可以用 `--modes`、`--seeds`、`--steps`、`--jobs`、`--outdir`、`--config` 調整，執行 `python run_all.py -h` 會列出所有選項。已經有結果檔的組合會自動跳過。

### `analyze.py`：彙整結果與畫圖

讀取所有結果檔，計算各組 5 個種子的平均和 95% 信賴區間，做相同種子的成對 t 檢定（例如 B vs A、B vs C），結果存到 `results/summary.json`，並畫出 7 張圖。檔名的編號是畫圖時的順序，和報告裡的圖號不同：

| 圖檔 | 內容 |
|---|---|
| `fig1_traffic.png` | 一條測試流量，以及真實 H 和 Ĥ 的對照 |
| `fig2_hhat_hist.png` | 兩種時段中 Ĥ 的分布（fGn 與 ON/OFF） |
| `fig3_curves.png` | 五個實驗組的學習曲線 |
| `fig4_bars.png` | 所有方法的測試成本 |
| `fig5_regime.png` | 各組相對於 A 組的成本變化，分時段畫 |
| `fig6_behavior.png` | A、B 兩組在同一段流量上分配的頻寬 |
| `fig7_stability.png` | 第一版與最終版訓練設定的學習曲線比較 |

畫 `fig6_behavior.png` 需要 `results/raw_s0.zip` 和 `results/raw_H_s0.zip`，畫 `fig7_stability.png` 需要 `results/v1_500k/` 的結果。缺少的話，對應的圖會畫不出來或少一條線。

### `real_trace.py`：在真實流量上測試

讀取 `real/` 裡的四個 Bellcore 紀錄檔，不重新訓練，直接測試 `results/` 裡已訓練好的 A 到 D 組與人工規則。

1. **轉換**：把每個封包的時間戳轉成每個時槽的封包數。區域網路用 0.01 秒與 0.1 秒，廣域網路用 1 秒與 10 秒。
2. **縮放**：把每條流量線性縮放到平均 10、標準差 4，和訓練流量相同，負值截為 0。
3. **比較性質**：用變異數–時間圖估計 H，並計算偏度、Ĥ 的分布、Ĥ 低於 0.6 的時間比例，和模擬流量用同一套方法比較。
4. **測試**：計算每組 5 個種子的平均成本，做相同種子的成對 t 檢定，也把同一種網路的四組結果平均後再檢定一次。

真實流量沒有已知的 H，所以 E 組和 `oracle_lp` 規則不參加。

| 圖檔 | 內容 |
|---|---|
| `fig10_real_traffic.png` | 模擬流量與真實流量的比較（變異數–時間圖、Ĥ 的分布、到達量的分布） |
| `fig11_real_results.png` | 各組在真實流量上相對於 A 組的成本變化 |

紀錄檔的來源是 The Internet Traffic Archive（<https://ita.ee.lbl.gov/html/contrib/BC.html>），由 W. E. Leland 與 D. V. Wilson 提供。

| 檔案 | 網路 | 長度（各 100 萬個封包） |
|---|---|---|
| `BC-pAug89.TL.Z` | 區域網路 | 約 52 分鐘 |
| `BC-pOct89.TL.Z` | 區域網路 | 約 29 分鐘 |
| `BC-Oct89Ext.TL.Z` | 廣域網路 | 約 34 小時 |
| `BC-Oct89Ext4.TL.Z` | 廣域網路 | 約 21 小時 |

檔案保留原本的 `.Z` 壓縮格式，程式會自動解壓縮，不需要手動處理。

---

## 4. 輸出檔案說明

```
results/
├── banks.pkl                 流量資料集（執行 data.py 產生，檔案太大沒有附上）
├── baselines.json            人工規則的參數與測試結果
├── <組別>_s<種子>.json        每次訓練的結果：學習曲線、測試成本、各時段成本、訓練時間
├── <組別>_s<種子>.zip         訓練好的 DQN 模型
├── v1_500k/                  第一版訓練設定的結果（圖 7 用）
├── summary.json              analyze.py 彙整後的統計數字
├── real_summary.json         real_trace.py 的結果（流量性質、成本、檢定）
└── train.log                 run_all.py 的訓練紀錄
figures/                      analyze.py 與 real_trace.py 畫出的圖
real/                         Bellcore 真實流量紀錄（.TL.Z）
```

`summary.json` 中，`dqn` 是各組平均 ± 信賴區間，`baselines` 是人工規則結果，`paired_tests` 是成對 t 檢定（`diff` 為平均差值，負值代表前者較好），`behavior` 是各組頻寬與到達量的相關係數和平均調整幅度。

---

## 5. 常見問題

**一定要跑完 25 次訓練嗎？**不用。想快速看到差異，可以只跑 A、B 兩組、各 2 個種子，例如 `python run_all.py --modes raw raw_H --seeds 0 1`。但兩組的差距很小（每槽約 0.06），種子太少時結論可能不穩定。

**為什麼每次重跑的數字和報告有一點點不同？**流量資料完全固定，但 PyTorch 在不同電腦、不同版本上的浮點運算可能有些微差異，所以訓練結果可能和附上的結果有小幅差距。結論（B 優於 A、B 與 C 相近、D 最差）應該不變。
