# AlphaChess

A deep reinforcement learning chess engine implemented in Python and PyTorch, utilizing a self-play pipeline modeled after the AlphaZero architecture. 

The primary objective of this project is to develop an engine that learns chess positioning and move evaluation entirely from ground-up self-play, bypassing traditional human-designed heuristic evaluation functions.

## Architecture

The engine splits computational overhead between raw pattern intuition and lookahead calculation:

* **State Representation:** The current board state is encoded into a 12x8x8 binary tensor. Six channels map the positions of White's pieces (pawn, knight, bishop, rook, queen, king), and six channels map Black's pieces.
* **Dual-Headed Network:** The encoded tensor passes through a series of convolutional layers before splitting into two distinct heads:
  * **Policy Head:** Outputs a 4096-dimensional vector representing raw move probabilities across the board's entry and exit squares.
  * **Value Head:** Outputs a scalar value bounded between -1.0 (Black advantage) and +1.0 (White advantage), estimating the expected game outcome from the current state.

## Core Modules

* `encoder.py`: Handles serialization of `python-chess` board states into NumPy arrays and PyTorch tensors.
* `decoder.py`: Converts between chess moves and the network's 4096 policy indices.
* `model.py`: Defines the dual-headed convolutional network architecture.
* `mcts.py`: Defines the search tree node and its UCB score.
* `train.py`: Runs a single optimization step on the combined policy and value loss.
* `run_training.py`: Plays a short game of random moves with mock targets and trains on it once.
* `main.py`: Entry point for initializing the network and evaluating the starting position.

## Getting Started

### Prerequisites
* Python 3.8+
* PyTorch
* NumPy
* python-chess

### Installation
Clone the repository and install the required dependencies:

```bash
git clone https://github.com/ayaanokoji792/AlphaChess-RL.git
cd AlphaChess-RL
pip install -r requirements.txt
```

### Usage
Evaluate the starting position with an untrained network:

```bash
python main.py
```

Run the short training demo:

```bash
python run_training.py
```
