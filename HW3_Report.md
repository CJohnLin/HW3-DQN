# 作業 3：DQN 及其變體 - 理解報告

## HW3-1：針對 Static 模式的 Naive DQN
**Q：理解基本的 DQN 實作與經驗回放 (Experience Replay)**
1. **Basic DQN (基本深度 Q 網路)**：DQN 使用神經網路來逼近 Q 值函數 (Q-value function)。其輸入為 Gridworld 環境的狀態 (攤平為長度 64 的一維陣列)，輸出則代表採取每一種可能動作 (上、下、左、右) 後的預期未來獎勵。我們使用 $\epsilon$-greedy 策略來選擇動作，以在探索 (Exploration) 與利用 (Exploitation) 之間取得平衡。
2. **Experience Replay (經驗回放)**：如果直接從連續且高度相關的狀態轉換中學習，很容易導致神經網路的訓練不穩定。經驗回放透過將過去的轉換經驗 `(state, action, reward, next_state, done)` 儲存到回放緩衝區 (Replay Buffer, 如 deque) 中來解決這個問題。在訓練時，我們從這個緩衝區中隨機抽取一個「小批次 (mini-batch)」的經驗來進行梯度下降，這樣做能打破連續樣本之間的時間相關性，使訓練的分佈更加平滑穩定。

## HW3-2：針對 Player 模式的增強版 DQN 變體
在 Player 模式中，玩家的初始位置是隨機的，這使得環境變得更複雜且更難以解決。
1. **Double DQN (雙重 DQN)**：在標準的 DQN 中，同一個神經網路同時被用來「選擇動作」以及「評估該動作的價值」，這會導致 Q 值的過度估計 (Overestimation Bias)。Double DQN 透過使用兩個網路來解決此問題：使用**在線網路 (Online Network)**來選擇下一個狀態的最佳動作，並使用**目標網路 (Target Network)**來估計該動作的 Q 值。這樣的解耦大幅減輕了過度估計的問題。
2. **Dueling DQN (競爭 DQN)**：Dueling DQN 不使用單一串聯的全連接層，而是將神經網路架構拆分為兩個分支 (Streams)：一個用來估計**狀態價值函數 (State Value function, $V(s)$)**，另一個用來估計**優勢函數 (Advantage function, $A(s,a)$)**。最後再於輸出層將它們結合起來，公式為 $Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))$。這在 Gridworld 中非常實用，因為在許多狀態下，選擇什麼動作並不重要 (只要能避開陷阱就好)，因此網路可以獨立學習狀態的價值，而不用綁定具體動作的優勢。

## HW3-3：針對 Random 模式的 PyTorch Lightning 與訓練技巧
Random 模式在每次初始化時都會改變所有物件 (Player、Pit、Goal、Wall) 的位置，這要求代理人 (Agent) 學習到一個泛化的策略，而不是單純記住某張特定的地圖。
- **PyTorch Lightning**：我們將模型改寫為繼承 `pl.LightningModule`。這移除了冗長的訓練迴圈樣板程式碼，能自動處理優化器 (Optimizers)、損失追蹤與步驟更新。
- **訓練技巧 (Training Tips)**：
  - **Gradient Clipping (梯度裁剪)**：在 Lightning 的 Trainer 中加入了 `gradient_clip_val=1.0`。當使用巨大的目標差異來更新權重時，這能防止梯度爆炸 (Exploding Gradients) 的發生。
  - **Learning Rate Scheduler (學習率排程器)**：使用了 `torch.optim.lr_scheduler.StepLR`，讓學習率隨著訓練的進度逐漸衰減。這允許模型在初期邁出較大的步伐來探索損失地景，而在後期以更精細的更新來達到完美收斂。
  - **Reward Shaping (獎勵塑形)**：實作了針對撞牆的自訂懲罰。若代理人撞牆 (`validateMove == 1`)，則會給予額外的 `-5` 獎勵懲罰，這有助於加速收斂並防止無效的重複探索。
