# Escape Maze RL Environment - COMP4010 Project

## Overview
This project implements a **custom reinforcement learning environment** inspired by a treasure hunt maze. An RL agent must explore, collect treasures, and escape while avoiding a roaming enemy pirate.

## Setup
1. Create a python venv: `python3 -m venv venv`
2. Initialize the venv: 
   - **macOS/Linux**: `source venv/bin/activate`
   - **Windows**: `venv\Scripts\activate`
3. Install the requirements: `pip install -r requirements.txt`
4. Start the game: `python3 maze_layout.py`

## Objectives
- Create a maze environment with treasures and enemy.
- Implement an RL-compatible step/reset/reward system.
- Train and evaluate RL agents on survival and treasure-maximization strategies.
- Compare different baseline RL algorithms.

## Features
- **Agent**: Moves through maze, collects treasures, survives hazards.
- **Pirates**: Non-learning agent with patrol/chase behavior.
- **Reward System**: Balances exploration, risk, and survival.

## Team Members
- **Caitlin Wardle** - Pirate Movement / Documentation 
- **Rami Golea** - Maze Layout & Map System
- **Tyler Rubino** - Reseting Env and Agent Observations
- **Amna Shahbaz** - Agent Movement (Step)
- **Muskaan Raheja** - Rendering 

## Project Timeline
- **Sept. 28** – Submit proposal  
- **Oct. 12** – Initial environment design  
- **Oct. 27** – Environment demo (Gym API working)  
- **Nov. 9** – Integrate baseline RL algorithms  
- **Nov. 23** – Collect and compare results  
- **Dec. 1** – Results demo (performance & learning curves)  
- **Dec. 7** – Final report submission  

## Branch Naming Convention
**Format:**
`<name>/<feature-name>`

**Examples:**
- `rami/maze-layout`
- `amna/agent-controls`
- `tyler/enemy-pirates`
- `caitlin/traps`
- `muskaan/treasures`

All feature branches should be merged into `main` via pull requests. Branches should only be merged into `main` once it has been reviewed by a peer.
