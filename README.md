# Escape Maze RL Environment - COMP4010 Project

## Overview
This project implements a **custom reinforcement learning environment** inspired by a treasure hunt maze. An RL agent must explore, collect treasures, and escape while avoiding traps, hazards, and roaming enemy pirates.

## Setup
1. Create a python venv: `python3 -m venv venv`
2. Initialize the venv: 
   - **macOS/Linux**: `source venv/bin/activate`
   - **Windows**: `venv\Scripts\activate`
3. Install the requirements: `pip install -r requirements.txt`
4. Start the game: `python3 maze_layout.py`

## Objectives
- Create a maze environment with treasures, traps, and enemies.
- Implement an RL-compatible step/reset/reward system.
- Train and evaluate RL agents on survival and treasure-maximization strategies.
- Compare different baseline RL algorithms.

## Features
- **Agent**: Moves through maze, collects treasures, survives hazards.
- **Pirates**: Non-learning agents with patrol/chase behavior.
- **Hazards**: Hidden traps that trigger when stepped on.
- **Treasures/Tools**: Items of varying value.
- **Reward System**: Balances exploration, risk, and survival.

## Team Members
- **Caitlin Wardle** - Hazards (Traps) / Documentation 
- **Rami Golea** - Maze Layout & Map System
- **Tyler Rubino** - Enemy Pirates
- **Amna Shahbaz** - Agent Movement & Controls
- **Muskaan Raheja** - Tools & Treasures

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
