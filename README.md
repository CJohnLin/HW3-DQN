# Homework 3: DQN 及其變體

本儲存庫包含了 Homework 3 的實作，目的為在不同程度隨機化的自訂 Gridworld (網格世界) 環境中，實作深度 Q 網路 (Deep Q-Networks, DQN) 及其各項變體。

## 環境配置 (Environment Layouts)
Gridworld 支援 3 種模式：
- **Static (靜態模式)**：所有的物件每次都會固定放置在同一個確定性的位置。
- **Player (玩家隨機模式)**：只有玩家 (Player) 的初始生成位置是隨機的，而陷阱 (Pit)、終點 (Goal) 以及牆壁 (Wall) 的位置保持固定。
- **Random (全隨機模式)**：每一個物件 (Player, Goal, Pit, Wall) 的生成位置都是完全隨機的。

## 儲存庫內容

### 1. `hw3_1_naive_dqn.py` (Static 模式)
在 `static` 模式的 Gridworld 中訓練一個結合了經驗回放緩衝區 (Experience Replay Buffer) 的 Naive DQN。
- **執行方式**：`python hw3_1_naive_dqn.py`
- 輸出訓練進度、勝率，並會自動儲存損失圖表為 `hw3_1_loss.png`。

### 2. `hw3_2_variants.py` (Player 模式)
在 `player` 模式的 Gridworld 中實作並比較 **Double DQN** 與 **Dueling DQN** 兩種變體的效能。
- **執行方式**：`python hw3_2_variants.py`
- 輸出兩種模型並列比較的勝率，並自動儲存比較的損失圖表為 `hw3_2_loss.png`。

### 3. `hw3_3_lightning_dqn.py` (Random 模式)
將 DQN 架構改寫為 PyTorch Lightning Module，並加入進階的訓練技巧，以在完全 `random` 的 Gridworld 環境中進行泛化學習。
- 實作了 **Gradient Clipping (梯度裁剪)** (透過 Trainer 設定 `gradient_clip_val=1.0`)。
- 實作了 **Learning Rate Scheduling (學習率排程器)** (`StepLR`)。
- 實作了 **Reward Shaping (獎勵塑形)** (若撞牆給予額外的 `-5` 懲罰以加快收斂)。
- **執行方式**：`python hw3_3_lightning_dqn.py`
- 輸出訓練日誌、測試勝率，並自動儲存損失圖表為 `hw3_3_loss.png`。

### 4. `HW3_Report.md`
一份簡短的理解報告，內容記錄了：
- 基本 DQN 與 Experience Replay (經驗回放) 的原理解釋。
- Double DQN 與 Dueling DQN 之間的差異。
- 關於 PyTorch Lightning 以及訓練技巧 (梯度裁剪、學習率排程器) 的使用說明。

## 執行前準備 (Prerequisites)
請確保已安裝以下套件：
```bash
pip install torch numpy matplotlib pytorch-lightning
```
