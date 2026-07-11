# Q-Learning Maze Solver

A clean, minimalist implementation of a Reinforcement Learning agent solving a grid maze using the classic Q-Learning algorithm. 

## Overview
The AI starts knowing nothing about its environment. Through trial and error (epsilon-greedy exploration), it discovers the optimal path to the goal while avoiding obstacles. It updates its Q-Table using the Bellman equation.

## Features
- Terminal-based visualization of the grid environment.
- Configurable grid sizes and obstacle placements.
- Hyperparameter tuning variables (alpha, gamma, epsilon) available in code for experimentation.

## Setup & Run

1. Clone the repository.
2. Install the single dependency (numpy):
   ```bash
   pip install -r requirements.txt
   ```
3. Run the solver:
   ```bash
   python main.py
   ```
Watch the terminal as the AI trains in the background and then visually executes the optimal policy!
