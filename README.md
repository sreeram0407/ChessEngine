# ChessEngine

A hybrid chess engine that blends neural network evaluation with classical negamax search and alpha-beta pruning.

## Architecture

- **HybridChessEngine** — Main engine. Blends a CNN-based value network with a traditional handcrafted evaluation, adjusting weights based on position type (quiet vs tactical vs endgame).
- **BaseChessEngine** — Shared search infrastructure: negamax with alpha-beta pruning, transposition tables, null move pruning, late move reductions, killer/history heuristics, and quiescence search.
- **TraditionalChessEngine** — Handcrafted evaluation: material, piece-square tables, pawn structure, king safety, mobility, development, center control.
- **SoulChessEngine** — Endgame specialist with check extensions, static exchange evaluation (SEE), and fork detection.
- **Neural Networks** — A value network (position evaluation) and policy network (move suggestion) trained on GM games. 3-layer CNN → fully connected, ~2.4M parameters.

## Setup

```bash
pip install python-chess torch numpy pygame
```

### Model Files (not included due to size)

Train the value and policy networks:
```bash
python train_chess_nn.py --pgn your_games.pgn
```

This produces `chess_nn_model.pth` and `chess_policy_nn_model.pth`. The engine runs in negamax-only mode if these are missing.

The opening book (`elite_opening_book.json`) is also too large for GitHub — generate one from PGN databases or use the engine without it.

## Usage

**GUI (PyGame):**
```bash
python ChessMain.py
```

**CLI:**
```bash
python play_hybrid_chess.py
```

## How It Works

The engine uses iterative deepening with aspiration windows at the root. At each leaf node, evaluation is a weighted blend:
- Quiet positions: 60% neural network + 40% traditional
- Tactical positions / checks: 30% neural + 70% traditional
- Endgames: delegated entirely to the specialized SoulChessEngine

The policy network guides move ordering by suggesting high-probability moves to search first, similar to AlphaZero's approach but using alpha-beta instead of MCTS.

Search techniques: PVS, null move pruning (R=2), late move reductions, check extensions, killer moves, history heuristic, transposition table with Zobrist-style hashing, SEE-based capture pruning in quiescence search.
