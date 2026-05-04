import numpy as np
import torch
import torch.nn as nn
import pytorch_lightning as pl
import random
from collections import deque
from matplotlib import pylab as plt
from Gridworld import Gridworld

# Configuration
L1 = 64
L2 = 150
L3 = 100
L4 = 4
MEM_SIZE = 1000
BATCH_SIZE = 200
GAMMA = 0.9
LEARNING_RATE = 1e-3
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY = 500

class LitDQN(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(L1, L2),
            nn.ReLU(),
            nn.Linear(L2, L3),
            nn.ReLU(),
            nn.Linear(L3, L4)
        )
        self.target_net = nn.Sequential(
            nn.Linear(L1, L2),
            nn.ReLU(),
            nn.Linear(L2, L3),
            nn.ReLU(),
            nn.Linear(L3, L4)
        )
        self.target_net.load_state_dict(self.net.state_dict())
        self.target_net.eval()
        
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = deque(maxlen=MEM_SIZE)
        
        # Env setup
        self.game = Gridworld(size=4, mode='random')
        self.state = self.get_state()
        self.epsilon = EPSILON_START
        self.action_set = {0: 'u', 1: 'd', 2: 'l', 3: 'r'}
        
        self.global_step_count = 0
        self.sync_freq = 500
        self.losses = []

    def get_state(self):
        state_ = self.game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
        return torch.from_numpy(state_).float()

    def forward(self, x):
        return self.net(x)
        
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.net.parameters(), lr=LEARNING_RATE)
        # Training Tip: Learning Rate Scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.9)
        return [optimizer], [scheduler]

    def training_step(self, batch, batch_idx):
        # 1. Play a step in the environment
        qval = self(self.state)
        qval_ = qval.detach().numpy()
        
        if random.random() < self.epsilon:
            action_idx = np.random.randint(0, 4)
        else:
            action_idx = np.argmax(qval_)
            
        action = self.action_set[action_idx]
        
        # Training Tip: Reward Shaping (penalize hitting walls)
        move_pos = [(-1,0),(1,0),(0,-1),(0,1)]
        hit_wall = self.game.validateMove('Player', move_pos[action_idx]) == 1
        
        self.game.makeMove(action)
        
        next_state = self.get_state()
        reward = -5 if hit_wall else self.game.reward()
        done = True if reward > 0 else False
        
        # Store experience
        self.replay_buffer.append((self.state, action_idx, reward, next_state, done))
        self.state = next_state
        self.global_step_count += 1
        
        # Reset game if finished or max moves reached
        if reward != -1 or self.global_step_count % 50 == 0:
            self.game = Gridworld(size=4, mode='random')
            self.state = self.get_state()
            
        # Update epsilon
        if self.epsilon > EPSILON_END:
            self.epsilon -= (EPSILON_START - EPSILON_END) / EPSILON_DECAY
            
        # 2. Train on a batch from replay buffer if enough samples
        if len(self.replay_buffer) < BATCH_SIZE:
            return None # Skip training until buffer is large enough
            
        minibatch = random.sample(self.replay_buffer, BATCH_SIZE)
        state1_batch = torch.cat([s1 for (s1,a,r,s2,d) in minibatch]).to(self.device)
        action_batch = torch.Tensor([a for (s1,a,r,s2,d) in minibatch]).to(self.device)
        reward_batch = torch.Tensor([r for (s1,a,r,s2,d) in minibatch]).to(self.device)
        state2_batch = torch.cat([s2 for (s1,a,r,s2,d) in minibatch]).to(self.device)
        done_batch = torch.Tensor([d for (s1,a,r,s2,d) in minibatch]).to(self.device)
        
        Q1 = self(state1_batch)
        with torch.no_grad():
            Q2 = self.target_net(state2_batch)
            
        Y = reward_batch + GAMMA * ((1 - done_batch) * torch.max(Q2, dim=1)[0])
        X = Q1.gather(dim=1, index=action_batch.long().unsqueeze(1)).squeeze()
        
        loss = self.loss_fn(X, Y.detach())
        
        # Sync target network
        if self.global_step_count % self.sync_freq == 0:
            self.target_net.load_state_dict(self.net.state_dict())
            
        self.log('train_loss', loss, prog_bar=True)
        self.losses.append(loss.item())
        return loss

    def train_dataloader(self):
        # Dummy dataloader since we generate data interactively
        from torch.utils.data import DataLoader, Dataset
        class DummyDataset(Dataset):
            def __len__(self): return 5000 # Number of training steps
            def __getitem__(self, idx): return torch.tensor(0)
        return DataLoader(DummyDataset(), batch_size=1)

def test_model(model, mode='random'):
    action_set = {0: 'u', 1: 'd', 2: 'l', 3: 'r'}
    i = 0
    test_game = Gridworld(mode=mode)
    state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
    state = torch.from_numpy(state_).float()
    
    status = 1
    while(status == 1):
        with torch.no_grad():
            qval = model(state)
        qval_ = qval.numpy()
        action_ = np.argmax(qval_)
        action = action_set[action_]
        
        test_game.makeMove(action)
        state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
        state = torch.from_numpy(state_).float()
            
        reward = test_game.reward()
        if reward != -1:
            if reward > 0:
                status = 2
            else:
                status = 0
        i += 1
        if (i > 15):
            break
            
    win = True if status == 2 else False
    return win

if __name__ == "__main__":
    print("Training PyTorch Lightning DQN on random mode...")
    model = LitDQN()
    
    # Training Tip: Gradient Clipping using Lightning's Trainer
    trainer = pl.Trainer(
        max_epochs=1, 
        enable_progress_bar=True,
        enable_model_summary=False,
        gradient_clip_val=1.0 # Gradient clipping technique
    )
    trainer.fit(model)
    
    plt.figure(figsize=(10,7))
    plt.plot(model.losses)
    plt.xlabel("Training Steps", fontsize=16)
    plt.ylabel("Loss", fontsize=16)
    plt.title("PyTorch Lightning DQN Loss on Random Mode")
    plt.savefig("hw3_3_loss.png")
    print("\nLoss plot saved as hw3_3_loss.png")
    
    print("\n--- Evaluating Lightning Model ---")
    model.eval()
    max_games = 500
    wins = sum([test_model(model, mode='random') for _ in range(max_games)])
    
    print(f"Games played: {max_games}, # of wins: {wins}")
    print(f"Win percentage: {100.0 * wins / max_games:.2f}%")
