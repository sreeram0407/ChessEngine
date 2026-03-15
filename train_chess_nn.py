import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import chess
import chess.pgn
import os
import random
import time
from collections import deque
from typing import List, Tuple, Dict

from board_representation import (
    board_to_planes,
    create_move_history_tracker,
    update_move_history
)


class ChessValueNN(nn.Module):
    def __init__(self, input_channels=12):
        super(ChessValueNN, self).__init__()
        self.input_channels = input_channels

        self.conv1 = nn.Conv2d(self.input_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.drop1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 256)
        self.drop2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(256, 1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.dim() == 4 and x.size(1) != self.input_channels:
            x = x.permute(0, 3, 1, 2)

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))

        x = x.reshape(-1, 64 * 8 * 8)

        x = self.relu(self.fc1(x))
        x = self.drop1(x)
        x = self.relu(self.fc2(x))
        x = self.drop2(x)
        x = self.sigmoid(self.fc3(x))

        return x


class ChessPolicyNN(nn.Module):
    def __init__(self, input_channels=12):
        super(ChessPolicyNN, self).__init__()
        self.input_channels = input_channels

        self.conv1 = nn.Conv2d(self.input_channels, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)

        self.fc1 = nn.Linear(64 * 8 * 8, 1024)
        self.drop1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(1024, 512)
        self.drop2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(512, 4096)

        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        if x.dim() == 4 and x.size(1) != self.input_channels:
            x = x.permute(0, 3, 1, 2)

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))

        x = x.reshape(-1, 64 * 8 * 8)
        x = self.relu(self.fc1(x))
        x = self.drop1(x)
        x = self.relu(self.fc2(x))
        x = self.drop2(x)
        logits = self.fc3(x)

        policy = self.softmax(logits)
        return policy


def load_pgn_games(pgn_file: str, max_games: int = 1000) -> List[chess.pgn.Game]:
    games = []

    try:
        print(f"Loading games from {pgn_file}...")
        pgn = open(pgn_file, encoding="utf-8-sig")

        for i in range(max_games):
            game = chess.pgn.read_game(pgn)
            if game is None:
                break
            games.append(game)

            if (i + 1) % 100 == 0:
                print(f"Loaded {i + 1} games...")

        pgn.close()
        print(f"Successfully loaded {len(games)} games")
        return games

    except Exception as e:
        print(f"Error loading games: {e}")
        return []


def extract_position_data(games: List[chess.pgn.Game], max_positions: int = 10000) -> Tuple[List[np.ndarray], List[float], List[np.ndarray]]:
    positions = []
    evaluations = []
    move_probs = np.zeros((0, 4096))

    position_count = 0

    print(f"Extracting positions from {len(games)} games...")

    for game_idx, game in enumerate(games):
        if game.headers.get("Result", "*") == "*":
            continue

        result = game.headers.get("Result", "*")
        result_value = 0.5
        if result == "1-0":
            result_value = 1.0
        elif result == "0-1":
            result_value = 0.0

        move_history = create_move_history_tracker(max_history=4)
        board = chess.Board()
        mainline_moves = list(game.mainline_moves())

        if len(mainline_moves) < 20:
            continue

        for move_idx, move in enumerate(mainline_moves):
            update_move_history(move_history, board)

            if move_idx < 5:
                board.push(move)
                continue

            if board.is_game_over():
                break

            if position_count >= max_positions:
                break

            if random.random() < 0.1:
                try:
                    position_planes = board_to_planes(board)

                    material_eval = calculate_material_evaluation(board)

                    move_weight = min(1.0, move_idx / 40.0)
                    result_eval = result_value if board.turn == chess.WHITE else 1.0 - result_value

                    eval_value = material_eval * (1.0 - move_weight) + result_eval * move_weight

                    positions.append(position_planes)
                    evaluations.append(eval_value)

                    policy = np.zeros(4096)
                    move_idx = move.from_square * 64 + move.to_square
                    policy[move_idx] = 1.0
                    move_probs = np.vstack([move_probs, policy])

                    position_count += 1
                except Exception as e:
                    print(f"Error processing position: {e}")

            board.push(move)

        if (game_idx + 1) % 50 == 0 or position_count >= max_positions:
            print(f"Processed {game_idx + 1} games, extracted {position_count} positions")

        if position_count >= max_positions:
            break

    print(f"Total positions extracted: {position_count}")
    return positions, evaluations, move_probs


def calculate_material_evaluation(board: chess.Board) -> float:
    piece_values = {
        chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
        chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0
    }

    white_material = sum(
        len(list(board.pieces(piece_type, chess.WHITE))) * piece_values[piece_type]
        for piece_type in piece_values
    )
    black_material = sum(
        len(list(board.pieces(piece_type, chess.BLACK))) * piece_values[piece_type]
        for piece_type in piece_values
    )

    material_diff = white_material - black_material
    max_material = 39

    eval_value = 0.5 + material_diff / (2 * max_material)
    eval_value = max(0.01, min(0.99, eval_value))

    return eval_value


def train_value_network(positions: List[np.ndarray], evaluations: List[float],
                       batch_size: int = 64, epochs: int = 10, save_path: str = "chess_nn_model.pth",
                       num_workers: int = 4):
    sample_position = positions[0]
    input_channels = sample_position.shape[2]
    print(f"Input data shape: {sample_position.shape}, channels: {input_channels}")

    X = torch.FloatTensor(np.array(positions))
    y = torch.FloatTensor(np.array(evaluations)).view(-1, 1)

    dataset = torch.utils.data.TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size,
        num_workers=num_workers, pin_memory=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = ChessValueNN(input_channels=input_channels)
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0

    print(f"\nTraining value network on {train_size} positions...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()

            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)

        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            print(f"Saving best model to {save_path}...")
            torch.save({
                'model_state_dict': model.state_dict(),
                'input_channels': input_channels,
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_loss': val_loss,
                'class_name': 'ChessValueNN'
            }, save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping after {epoch+1} epochs")
                break

    print(f"Value network training complete. Best validation loss: {best_val_loss:.6f}")
    model = model.to("cpu")
    return model


def train_policy_network(positions: List[np.ndarray], move_probs: np.ndarray,
                       batch_size: int = 64, epochs: int = 10, save_path: str = "chess_policy_nn_model.pth",
                       num_workers: int = 4):
    sample_position = positions[0]
    input_channels = sample_position.shape[2]
    print(f"Input data shape: {sample_position.shape}, channels: {input_channels}")

    X = torch.FloatTensor(np.array(positions))
    y = torch.FloatTensor(move_probs)

    dataset = torch.utils.data.TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size,
        num_workers=num_workers, pin_memory=True
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ChessPolicyNN(input_channels=input_channels)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    scaler = torch.cuda.amp.GradScaler() if torch.cuda.is_available() else None

    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0

    print(f"\nTraining policy network on {train_size} positions...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()

            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

            train_loss += loss.item() * inputs.size(0)

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)

        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            print(f"Saving best model to {save_path}...")
            torch.save({
                'model_state_dict': model.state_dict(),
                'input_channels': input_channels,
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'val_loss': val_loss,
                'class_name': 'ChessPolicyNN'
            }, save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping after {epoch+1} epochs")
                break

    print(f"Policy network training complete. Best validation loss: {best_val_loss:.6f}")
    model = model.to("cpu")
    return model


def test_model(model_path: str = "chess_nn_model.pth"):
    print(f"Loading model from {model_path}...")

    try:
        checkpoint = torch.load(model_path)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            input_channels = checkpoint.get('input_channels', 12)
            class_name = checkpoint.get('class_name', 'ChessValueNN')

            if class_name == 'ChessValueNN':
                model = ChessValueNN(input_channels=input_channels)
            else:
                model = ChessPolicyNN(input_channels=input_channels)

            model.load_state_dict(checkpoint['model_state_dict'])
            print("Model loaded from state dictionary")
        else:
            torch.serialization.add_safe_globals([ChessValueNN, ChessPolicyNN])
            model = torch.load(model_path, weights_only=False)
            print("Model loaded directly")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Could not load model for testing.")
        return

    model.eval()

    test_positions = [
        chess.Board(),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
        chess.Board("r4rk1/pp2ppbp/3p1np1/q7/3PPBB1/2N2Q1P/PPP3P1/3RR1K1 b - - 0 15"),
        chess.Board("8/8/8/8/5k2/8/4p3/4K3 w - - 0 50")
    ]

    print("\nTesting model on sample positions:")

    for i, board in enumerate(test_positions):
        print(f"\nPosition {i+1}:")
        print(board)

        position_planes = board_to_planes(board)
        position_tensor = torch.FloatTensor(np.array([position_planes]))

        with torch.no_grad():
            evaluation = model(position_tensor).item()

        centipawn = (evaluation - 0.5) * 2000
        print(f"Raw evaluation: {evaluation:.4f}")
        print(f"Centipawn value: {centipawn:.1f}")
        print(f"{'White' if evaluation > 0.5 else 'Black'} is {'slightly ' if abs(evaluation - 0.5) < 0.1 else ''}better")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train a chess neural network")
    parser.add_argument("--pgn", type=str, default="high_rated_games.pgn", help="PGN file to train on")
    parser.add_argument("--games", type=int, default=1000, help="Number of games to load")
    parser.add_argument("--positions", type=int, default=10000, help="Maximum positions to extract")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--test-only", action="store_true", help="Only test existing model")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of worker processes for data loading")

    args = parser.parse_args()

    if args.test_only:
        if os.path.exists("chess_nn_model.pth"):
            test_model("chess_nn_model.pth")
        else:
            print("No model found to test. Please train a model first.")
        return

    print(f"Starting chess neural network training with {args.games} games and {args.positions} positions")
    print(f"Using {args.num_workers} worker threads for data loading")

    games = load_pgn_games(args.pgn, args.games)
    if not games:
        print("No games loaded. Exiting...")
        return

    positions, evaluations, move_probs = extract_position_data(games, args.positions)
    if not positions:
        print("No positions extracted. Exiting...")
        return

    train_value_network(
        positions=positions, evaluations=evaluations,
        batch_size=args.batch_size, epochs=args.epochs,
        save_path="chess_nn_model.pth", num_workers=args.num_workers
    )

    train_policy_network(
        positions=positions, move_probs=move_probs,
        batch_size=args.batch_size, epochs=args.epochs,
        save_path="chess_policy_nn_model.pth", num_workers=args.num_workers
    )

    test_model("chess_nn_model.pth")


if __name__ == "__main__":
    start_time = time.time()
    main()
    elapsed_time = time.time() - start_time
    print(f"Total execution time: {elapsed_time:.2f} seconds")
