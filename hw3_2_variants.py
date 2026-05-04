import numpy as np
import torch
import torch.nn as nn
import random
from matplotlib import pylab as plt
from collections import deque
import copy
from Gridworld import Gridworld

# Configuration
L1 = 64
L2 = 150
L3 = 100
L4 = 4
EPOCHS = 2000 # Increased for player mode
MEM_SIZE = 1000
BATCH_SIZE = 200
SYNC_FREQ = 500
GAMMA = 0.9
LEARNING_RATE = 1e-3

action_set = {0: 'u', 1: 'd', 2: 'l', 3: 'r'}

# Model Definitions
class StandardDQN(nn.Module):
    def __init__(self):
        super(StandardDQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(L1, L2),
            nn.ReLU(),
            nn.Linear(L2, L3),
            nn.ReLU(),
            nn.Linear(L3, L4)
        )
    def forward(self, x):
        return self.net(x)

class DuelingDQN(nn.Module):
    def __init__(self):
        super(DuelingDQN, self).__init__()
        self.feature_layer = nn.Sequential(
            nn.Linear(L1, L2),
            nn.ReLU()
        )
        self.value_stream = nn.Sequential(
            nn.Linear(L2, L3),
            nn.ReLU(),
            nn.Linear(L3, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(L2, L3),
            nn.ReLU(),
            nn.Linear(L3, L4)
        )
    
    def forward(self, x):
        features = self.feature_layer(x)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        qvals = values + (advantages - advantages.mean(dim=1, keepdim=True))
        return qvals

def train_model(model_type='double_dqn'):
    print(f"\nTraining {model_type} on player mode...")
    
    if model_type == 'dueling_dqn':
        online_model = DuelingDQN()
    else:
        online_model = StandardDQN()
        
    target_model = copy.deepcopy(online_model)
    target_model.load_state_dict(online_model.state_dict())
    
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(online_model.parameters(), lr=LEARNING_RATE)
    
    epsilon = 0.5
    epsilon_decay = 0.5 / EPOCHS
    
    replay = deque(maxlen=MEM_SIZE)
    max_moves = 50
    losses = []
    
    j = 0
    for i in range(EPOCHS):
        game = Gridworld(size=4, mode='player')
        state1_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
        state1 = torch.from_numpy(state1_).float()
        status = 1
        mov = 0
        
        while(status == 1):
            j += 1
            mov += 1
            qval = online_model(state1)
            qval_ = qval.data.numpy()
            
            if (random.random() < epsilon):
                action_ = np.random.randint(0,4)
            else:
                action_ = np.argmax(qval_)
                
            action = action_set[action_]
            game.makeMove(action)
            
            state2_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
            state2 = torch.from_numpy(state2_).float()
            reward = game.reward()
            done = True if reward > 0 else False
            
            exp = (state1, action_, reward, state2, done)
            replay.append(exp)
            state1 = state2
            
            if len(replay) > BATCH_SIZE:
                minibatch = random.sample(replay, BATCH_SIZE)
                state1_batch = torch.cat([s1 for (s1,a,r,s2,d) in minibatch])
                action_batch = torch.Tensor([a for (s1,a,r,s2,d) in minibatch])
                reward_batch = torch.Tensor([r for (s1,a,r,s2,d) in minibatch])
                state2_batch = torch.cat([s2 for (s1,a,r,s2,d) in minibatch])
                done_batch = torch.Tensor([d for (s1,a,r,s2,d) in minibatch])
                
                Q1 = online_model(state1_batch)
                with torch.no_grad():
                    if model_type == 'double_dqn':
                        # Double DQN: online model selects action, target model evaluates
                        online_next_q = online_model(state2_batch)
                        next_action = torch.argmax(online_next_q, dim=1)
                        target_next_q = target_model(state2_batch)
                        target_val = target_next_q.gather(dim=1, index=next_action.unsqueeze(1)).squeeze()
                    else:
                        # Standard Target Network (for Dueling DQN evaluation)
                        target_next_q = target_model(state2_batch)
                        target_val = torch.max(target_next_q, dim=1)[0]
                        
                Y = reward_batch + GAMMA * ((1 - done_batch) * target_val)
                X = Q1.gather(dim=1, index=action_batch.long().unsqueeze(1)).squeeze()
                loss = loss_fn(X, Y.detach())
                
                optimizer.zero_grad()
                loss.backward()
                losses.append(loss.item())
                optimizer.step()
                
                if j % SYNC_FREQ == 0:
                    target_model.load_state_dict(online_model.state_dict())
                    
            if reward != -1 or mov > max_moves:
                status = 0
                mov = 0
                
        if epsilon > 0.05:
            epsilon -= epsilon_decay
            
        if (i+1) % 500 == 0:
            print(f"Epoch {i+1}/{EPOCHS} completed.")
            
    return online_model, losses

def test_model(model, mode='player'):
    action_set = {0: 'u', 1: 'd', 2: 'l', 3: 'r'}
    i = 0
    test_game = Gridworld(mode=mode)
    state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
    state = torch.from_numpy(state_).float()
    
    status = 1
    while(status == 1):
        with torch.no_grad():
            qval = model(state)
        qval_ = qval.data.numpy()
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
    # Train Double DQN
    double_model, double_losses = train_model('double_dqn')
    
    # Train Dueling DQN
    dueling_model, dueling_losses = train_model('dueling_dqn')
    
    # Plotting Losses
    plt.figure(figsize=(12,6))
    plt.plot(double_losses, alpha=0.7, label='Double DQN')
    plt.plot(dueling_losses, alpha=0.7, label='Dueling DQN')
    plt.xlabel("Training Steps", fontsize=16)
    plt.ylabel("Loss", fontsize=16)
    plt.legend()
    plt.title("Double vs Dueling DQN Loss on Player Mode")
    plt.savefig("hw3_2_loss.png")
    print("\nLoss plot saved as hw3_2_loss.png")
    
    # Evaluation
    print("\n--- Evaluating Models ---")
    max_games = 200
    
    double_wins = sum([test_model(double_model, mode='player') for _ in range(max_games)])
    dueling_wins = sum([test_model(dueling_model, mode='player') for _ in range(max_games)])
    
    print(f"Double DQN Win rate:  {100.0 * double_wins / max_games:.2f}%")
    print(f"Dueling DQN Win rate: {100.0 * dueling_wins / max_games:.2f}%")
