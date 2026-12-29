# 利用碎形特徵改善網路頻寬分配

深度強化學習期末專題。把網路流量的碎形特徵（Hurst 指數）放進 DQN agent 的 state，看頻寬分配能不能變好。

這個 repo 有兩個部分：

- **互動網頁**：不用安裝任何東西，打開就能玩。
- **實驗程式**：在 [`fractal_bw/`](fractal_bw/)，包含訓練、評估、畫圖的 Python 程式，以及 25 個訓練好的模型和所有結果。安裝與執行方式寫在[裡面的 README](fractal_bw/README.md)。

**網頁：<https://hcajl.github.io/DRL_final_project/>**

也可以下載整個 repo，直接用瀏覽器打開 `index.html`，不需要架伺服器。

## 可以做什麼

- **自相似**：拉動時間尺度，比較 1989 年 Bellcore 的真實流量，和同一份資料打亂順序之後的樣子。
- **觀察分配**：選兩個 agent 或人工規則，讓它們面對同一段流量，看頻寬、排隊長度和成本怎麼變化。流量可以選模擬的、自己調 H 的，或真實的。
- **親自操作**：自己當 agent，玩完和訓練好的 agent 比同一段流量。
- **實驗結果**：報告的完整數字，每組訓練 5 次的平均、95% 信賴區間和檢定結果。

## 網頁裡跑的是真的模擬

佇列環境、Ĥ 的估計（DFA）、DQN 的推論和人工規則都用 JavaScript 重寫，直接在瀏覽器裡計算，agent 的權重就是報告裡訓練好的那些。`tools/check.js` 會把結果和原本的 Python 程式比對，285 組模擬的平均成本完全相同。

## 檔案

```
index.html           網頁
css/style.css        樣式
js/sim.js            模擬核心：環境、特徵、流量產生、DQN 推論、人工規則
js/app.js            畫面與互動
data/nets/           25 個訓練好的 DQN（5 組 × 5 次訓練）
data/traffic.js      測試流量，真實流量取三段等間隔的片段
data/bellcore.js     BC-pAug89 每 0.01 秒的封包數
data/results.js      報告的結果數字
tools/               匯出資料、比對結果的程式
fractal_bw/          實驗的 Python 程式、訓練好的模型與結果
```

## 資料與授權

- 真實流量：W. E. Leland and D. V. Wilson, [Bellcore Ethernet traces](https://ita.ee.lbl.gov/html/contrib/BC.html), The Internet Traffic Archive.
