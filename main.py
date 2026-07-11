import numpy as np
import random
import time
import os

class Maze:
    def __init__(self, size=5):
        self.size = size
        self.state = (0, 0)
        self.goal = (size - 1, size - 1)
        self.obstacles = [(1, 1), (2, 2), (3, 1), (1, 3)]
        
    def reset(self):
        self.state = (0, 0)
        return self.state
        
    def step(self, action):
        x, y = self.state
        if action == 0:   # up
            x = max(0, x - 1)
        elif action == 1: # down
            x = min(self.size - 1, x + 1)
        elif action == 2: # left
            y = max(0, y - 1)
        elif action == 3: # right
            y = min(self.size - 1, y + 1)
            
        new_state = (x, y)
        if new_state in self.obstacles:
            return self.state, -1, False
        
        self.state = new_state
        if self.state == self.goal:
            return self.state, 10, True
        return self.state, -0.1, False
        
    def render(self):
        os.system('cls' if os.name == 'nt' else 'clear')
        for i in range(self.size):
            for j in range(self.size):
                if (i, j) == self.state:
                    print(" A ", end="")
                elif (i, j) == self.goal:
                    print(" G ", end="")
                elif (i, j) in self.obstacles:
                    print(" X ", end="")
                else:
                    print(" . ", end="")
            print()
        print("\n")

def train_q_learning(episodes=500):
    env = Maze()
    q_table = np.zeros((env.size, env.size, 4))
    
    alpha = 0.1
    gamma = 0.9
    epsilon = 0.1
    
    print("Training agent...")
    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            if random.uniform(0, 1) < epsilon:
                action = random.randint(0, 3)
            else:
                action = np.argmax(q_table[state[0], state[1]])
                
            next_state, reward, done = env.step(action)
            
            old_value = q_table[state[0], state[1], action]
            next_max = np.max(q_table[next_state[0], next_state[1]])
            
            new_value = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)
            q_table[state[0], state[1], action] = new_value
            state = next_state
            
    print("Training complete! Visualizing optimal policy...")
    time.sleep(2)
    
    state = env.reset()
    env.render()
    done = False
    steps = 0
    while not done and steps < 20:
        time.sleep(0.5)
        action = np.argmax(q_table[state[0], state[1]])
        state, _, done = env.step(action)
        env.render()
        steps += 1
        
    print("Goal Reached!" if done else "Failed to reach goal.")

if __name__ == "__main__":
    train_q_learning()
