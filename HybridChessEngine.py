import chess
import time
import numpy as np
import torch
import os
import sys
from typing import Optional, List

from base_engine import BaseChessEngine
from TraditionalChessEngine import TraditionalChessEngine
from ChessAI import SoulChessEngine
from opening_book import EliteOpeningBook

sys.path.append(os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir))

try:
    from board_representation import (
        board_to_planes, enhanced_board_to_planes,
        create_move_history_tracker, update_move_history,
        move_to_policy_index, policy_index_to_move
    )
    try:
        from train_chess_nn import ChessValueNN, ChessPolicyNN
    except ImportError:
        print("Warning: Neural network classes not found in train_chess_nn.py")

    NEURAL_MODULES_AVAILABLE = True
except ImportError:
    print("Warning: Neural network modules not found. Running in negamax-only mode.")
    NEURAL_MODULES_AVAILABLE = False


class HybridChessEngine(BaseChessEngine):

    def __init__(self, nn_model_path='chess_nn_model.pth', use_opening_book=True, debug_mode=False):
        super().__init__(debug_mode=debug_mode)

        self.board = chess.Board()

        self.negamax_engine = TraditionalChessEngine(debug_mode=debug_mode)

        self.soul_engine = SoulChessEngine()

        self.nn_model_path = nn_model_path
        self.value_network = None
        self.policy_network = None
        self.nn_available = NEURAL_MODULES_AVAILABLE

        if self.nn_available:
            try:
                if os.path.exists(nn_model_path):
                    self.value_network = self._load_model(nn_model_path)
                    print(f"Loaded value network from {nn_model_path}")
                else:
                    print(f"Value network file not found: {nn_model_path}")

                policy_model_path = 'chess_policy_nn_model.pth'
                if os.path.exists(policy_model_path):
                    self.policy_network = self._load_model(policy_model_path)
                    print(f"Loaded policy network from {policy_model_path}")
                else:
                    print(f"Policy network file not found: {policy_model_path}")

                self.move_history = create_move_history_tracker(max_history=4)
                self.nn_available = (self.value_network is not None) or (self.policy_network is not None)
            except Exception as e:
                print(f"Error loading neural networks: {e}")
                self.nn_available = False

        self.use_opening_book = use_opening_book
        self.opening_book = None
        if use_opening_book:
            try:
                self.opening_book = EliteOpeningBook('elite_opening_book.json')
                print("Loaded elite opening book")
            except Exception as e:
                print(f"Error loading opening book: {e}")
                self.use_opening_book = False

        self.SELECTIVE_DEPTH = 8
        self.time_limit = 10.0

        self.nn_eval_weight = 0.60
        self.negamax_eval_weight = 0.40

        self.using_soul_engine = False
        self.nn_confidence_threshold = 0.7

        self.last_eval_time = 0
        self.move_log = []
        self.log_printed = False

        print(f"Hybrid Chess Engine initialized with SoulChessEngine for endgames "
              f"(Neural: {'Available' if self.nn_available else 'Not available'}, "
              f"Opening book: {'Enabled' if self.use_opening_book else 'Disabled'})")


    def _load_model(self, model_path):
        try:
            checkpoint = torch.load(model_path)

            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                from train_chess_nn import ChessValueNN, ChessPolicyNN
                input_channels = checkpoint.get('input_channels', 12)
                class_name = checkpoint.get('class_name', 'ChessValueNN')

                if class_name == 'ChessPolicyNN' or 'policy' in model_path.lower():
                    model = ChessPolicyNN(input_channels=input_channels)
                else:
                    model = ChessValueNN(input_channels=input_channels)

                model.load_state_dict(checkpoint['model_state_dict'])
                print("Model loaded from state dictionary")
                model.eval()
                return model
            else:
                torch.serialization.add_safe_globals([ChessValueNN, ChessPolicyNN])
                model = torch.load(model_path, weights_only=False)
                print("Model loaded directly")
                model.eval()
                return model

        except Exception as e:
            print(f"Error loading model {model_path}: {e}")
            if "ChessValueNN" in str(e) or "ChessPolicyNN" in str(e):
                try:
                    from train_chess_nn import ChessValueNN, ChessPolicyNN
                    torch.serialization.add_safe_globals([ChessValueNN, ChessPolicyNN])
                    model = torch.load(model_path, weights_only=False)
                    model.eval()
                    return model
                except Exception as inner_e:
                    print(f"Second loading attempt failed: {inner_e}")
            return None


    def get_best_move(self, board: chess.Board) -> Optional[chess.Move]:
        self.board = board.copy()
        start = time.time()

        try:
            if self.is_enhanced_endgame(board):
                if self.debug_mode:
                    print("Using SoulChessEngine for endgame position")
                self.using_soul_engine = True
                self.soul_engine.time_limit = self.time_limit
                move = self.soul_engine.get_best_move(board)
                self.last_eval_time = time.time() - start
                return move

            self.using_soul_engine = False

            if self.nn_available:
                update_move_history(self.move_history, board)

            self.start_time = time.time()

            if self.use_opening_book and self.opening_book:
                book_move = self.opening_book.get_move(board)
                if book_move:
                    if self.debug_mode:
                        print(f"Book move found: {book_move}")
                    self.last_eval_time = time.time() - start
                    return book_move

            candidate_moves = []
            if self.nn_available and self.policy_network:
                nn_moves = self.get_nn_move_candidates(board)
                if nn_moves:
                    candidate_moves.extend(nn_moves)

            if len(candidate_moves) < 5:
                ordered = self.order_moves(board)
                for move in ordered:
                    if move not in candidate_moves:
                        candidate_moves.append(move)
                        if len(candidate_moves) >= 10:
                            break

            candidate_moves = [m for m in candidate_moves if m in board.legal_moves]
            if not candidate_moves:
                candidate_moves = list(board.legal_moves)

            self.nodes_evaluated = 0
            self.positions_analyzed = 0
            self.cutoffs = 0
            self._abort_search = False

            best_move = None
            best_score = 0

            for depth in range(1, self.MAX_DEPTH + 1):
                elapsed = time.time() - self.start_time
                if elapsed > self.time_limit * 0.6 and depth > 1:
                    break

                if depth <= 3:
                    alpha, beta = float('-inf'), float('inf')
                else:
                    window = 50
                    alpha, beta = best_score - window, best_score + window

                tt_score, tt_move = self._tt_lookup(board, depth, alpha, beta)
                moves_to_search = self._order_moves_full(board, tt_move, 0)

                if candidate_moves:
                    nn_set = set(id(m) for m in candidate_moves)
                    nn_first = [m for m in candidate_moves if m in board.legal_moves]
                    rest = [m for m in moves_to_search if m not in nn_first]
                    moves_to_search = nn_first + rest

                current_best = -self.MATE_VALUE - 1
                current_move = None

                for i, move in enumerate(moves_to_search):
                    board.push(move)
                    if i == 0:
                        score = -self.negamax(board, depth - 1, -beta, -alpha, ply=1)
                    else:
                        score = -self.negamax(board, depth - 1, -alpha - 1, -alpha, ply=1)
                        if alpha < score < beta:
                            score = -self.negamax(board, depth - 1, -beta, -alpha, ply=1)
                    board.pop()

                    if self._abort_search:
                        break

                    if score > current_best:
                        current_best = score
                        current_move = move
                    if score > alpha:
                        alpha = score
                    if alpha >= beta:
                        break

                if self._abort_search:
                    break

                if current_best <= best_score - 50 or current_best >= best_score + 50:
                    if depth > 3:
                        alpha, beta = float('-inf'), float('inf')
                        current_best2 = -self.MATE_VALUE - 1
                        for i, move in enumerate(moves_to_search):
                            board.push(move)
                            score = -self.negamax(board, depth - 1, -beta, -alpha, ply=1)
                            board.pop()
                            if self._abort_search:
                                break
                            if score > current_best2:
                                current_best2 = score
                                current_move = move
                            if score > alpha:
                                alpha = score
                            if alpha >= beta:
                                break
                        if not self._abort_search:
                            current_best = current_best2

                if current_move:
                    best_move = current_move
                    best_score = current_best
                    if self.debug_mode:
                        print(f"Depth {depth}: best move {best_move}, score {best_score:.2f}")
                    if abs(best_score) > self.MATE_THRESHOLD:
                        break

            if best_move and self._is_hanging_piece_after_move(board, best_move):
                if self.debug_mode:
                    print(f"Potential hanging piece after {best_move}, emergency search")
                emergency_move = self._search_with_depth(board, self.MAX_DEPTH + 2)
                if emergency_move and emergency_move in board.legal_moves:
                    best_move = emergency_move

            if best_move and best_move in board.legal_moves:
                safe_move = self._check_for_blunders(board, best_move)
                if safe_move != best_move and self.debug_mode:
                    print(f"Blunder detected! Changed {best_move} to {safe_move}")
                self.last_eval_time = time.time() - start
                return safe_move

            self.last_eval_time = time.time() - start
            return self.select_fallback_move(board)

        except Exception as e:
            if self.debug_mode:
                print(f"Error in get_best_move: {e}")
            self.last_eval_time = time.time() - start
            return self.select_fallback_move(board)


    def evaluate_position(self, board: chess.Board) -> float:
        self.positions_analyzed += 1

        if board.is_checkmate():
            return -self.MATE_VALUE
        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        trad_eval_stm = self.negamax_engine.evaluate_position(board)
        trad_eval_white = trad_eval_stm if board.turn == chess.WHITE else -trad_eval_stm

        if not self.nn_available or not self.value_network:
            return trad_eval_stm

        try:
            nn_eval = self.get_nn_evaluation(board)

            if board.is_check() or self.is_endgame(board):
                nn_weight, trad_weight = 0.3, 0.7
            else:
                nn_weight = self.nn_eval_weight
                trad_weight = self.negamax_eval_weight

            white_eval = nn_eval * nn_weight + trad_eval_white * trad_weight
            return white_eval if board.turn == chess.WHITE else -white_eval

        except Exception as e:
            if self.debug_mode:
                print(f"Error in neural evaluation: {e}")
            return trad_eval_stm


    def get_nn_evaluation(self, board: chess.Board) -> float:
        if not self.nn_available or not self.value_network:
            return 0
        try:
            board_planes = board_to_planes(board)

            input_tensor = torch.FloatTensor(np.array([board_planes]))
            with torch.no_grad():
                evaluation = self.value_network(input_tensor).item()

            return (evaluation - 0.5) * 2000

        except Exception as e:
            if self.debug_mode:
                print(f"Neural network evaluation error: {e}")
            return 0

    def get_nn_move_candidates(self, board: chess.Board) -> List[chess.Move]:
        if not self.nn_available or not self.policy_network:
            return []
        try:
            board_planes = board_to_planes(board)

            input_tensor = torch.FloatTensor(np.array([board_planes]))
            with torch.no_grad():
                policy_probs = self.policy_network(input_tensor).detach().numpy()[0]

            move_scores = []
            for move in board.legal_moves:
                try:
                    policy_idx = move_to_policy_index(move)
                    move_scores.append((move, policy_probs[policy_idx]))
                except Exception:
                    move_scores.append((move, 0.01))

            move_scores.sort(key=lambda x: x[1], reverse=True)
            top_k = min(5, len(move_scores))
            return [move for move, _ in move_scores[:top_k]]

        except Exception as e:
            if self.debug_mode:
                print(f"Neural network move prediction error: {e}")
            return []


    def assess_position_type(self, board: chess.Board) -> str:
        if self.is_endgame(board):
            return "endgame"

        is_check = board.is_check()
        capture_count = sum(1 for m in board.legal_moves if board.is_capture(m))
        attacked_pieces = sum(1 for sq in chess.SQUARES
                              if board.piece_at(sq) and board.attackers(not board.piece_at(sq).color, sq))

        if is_check or capture_count >= 2 or attacked_pieces >= 3:
            return "tactical"
        return "quiet"

    def is_enhanced_endgame(self, board: chess.Board) -> bool:
        if self.soul_engine.is_endgame(board):
            return True

        non_pawn_pieces = sum(1 for pt in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
                              for _ in board.pieces(pt, chess.WHITE)) + \
                          sum(1 for pt in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
                              for _ in board.pieces(pt, chess.BLACK))

        white_pawns = len(list(board.pieces(chess.PAWN, chess.WHITE)))
        black_pawns = len(list(board.pieces(chess.PAWN, chess.BLACK)))
        total_pawns = white_pawns + black_pawns

        few_pieces = non_pawn_pieces <= 4
        balanced_few = non_pawn_pieces <= 6 and abs(white_pawns - black_pawns) <= 1

        king_and_pawns_only = (sum(1 for pt in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
                                   for _ in board.pieces(pt, chess.WHITE)) == 0) or \
                              (sum(1 for pt in [chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
                                   for _ in board.pieces(pt, chess.BLACK)) == 0)

        pawnless_few = total_pawns == 0 and non_pawn_pieces <= 6

        kings_central_few = False
        white_king_sq = board.king(chess.WHITE)
        black_king_sq = board.king(chess.BLACK)
        if white_king_sq and black_king_sq:
            wk_central = 2 <= chess.square_rank(white_king_sq) <= 5 and 2 <= chess.square_file(white_king_sq) <= 5
            bk_central = 2 <= chess.square_rank(black_king_sq) <= 5 and 2 <= chess.square_file(black_king_sq) <= 5
            kings_central_few = wk_central and bk_central and non_pawn_pieces <= 8

        queens = len(list(board.pieces(chess.QUEEN, chess.WHITE))) + len(list(board.pieces(chess.QUEEN, chess.BLACK)))
        queen_vs_pieces = queens == 1 and non_pawn_pieces <= 7
        few_with_pawns = non_pawn_pieces <= 2 and total_pawns <= 8
        repetitive = board.halfmove_clock >= 8

        rooks_only = non_pawn_pieces <= 4 and \
                     (sum(1 for _ in board.pieces(chess.ROOK, chess.WHITE)) +
                      sum(1 for _ in board.pieces(chess.ROOK, chess.BLACK))) >= 1

        return few_pieces or balanced_few or king_and_pawns_only or pawnless_few or \
            kings_central_few or queen_vs_pieces or few_with_pawns or \
            (repetitive and non_pawn_pieces <= 8) or rooks_only


    def _is_hanging_piece_after_move(self, board: chess.Board, move: chess.Move) -> bool:
        board_copy = board.copy()
        our_color = board.turn
        board_copy.push(move)

        if board_copy.is_checkmate() or board_copy.is_check():
            return False

        for square in chess.SQUARES:
            piece = board_copy.piece_at(square)
            if not piece or piece.color != our_color:
                continue

            attackers = list(board_copy.attackers(not piece.color, square))
            defenders = list(board_copy.attackers(piece.color, square))

            is_major = piece.piece_type in [chess.QUEEN, chess.ROOK]
            if is_major and attackers and not defenders:
                return True
            if attackers:
                piece_val = self.PIECE_VALUES[piece.piece_type]
                attacker_vals = [self.PIECE_VALUES[board_copy.piece_at(sq).piece_type] for sq in attackers]
                if min(attacker_vals) < piece_val:
                    return True

        return False

    def _search_with_depth(self, board: chess.Board, depth: int) -> Optional[chess.Move]:
        original_depth = self.negamax_engine.MAX_DEPTH
        original_time = self.negamax_engine.time_limit
        self.negamax_engine.MAX_DEPTH = depth
        self.negamax_engine.time_limit = self.time_limit * 1.5

        try:
            best_move = self.negamax_engine.get_best_move(board)
        except Exception as e:
            if self.debug_mode:
                print(f"Error in emergency search: {e}")
            best_move = None

        self.negamax_engine.MAX_DEPTH = original_depth
        self.negamax_engine.time_limit = original_time
        return best_move

    def _check_for_blunders(self, board: chess.Board, move: chess.Move) -> chess.Move:
        if len(list(board.legal_moves)) <= 1:
            return move

        board_copy = board.copy()
        board_copy.push(move)
        if board_copy.is_checkmate():
            return move

        piece = board.piece_at(move.from_square)
        is_blunder = False

        if piece:
            is_major = piece.piece_type in [chess.QUEEN, chess.ROOK]

            will_be_captured = any(c.to_square == move.to_square for c in board_copy.legal_moves)

            if is_major and will_be_captured:
                is_defended = any(d.to_square == move.to_square for d in board_copy.legal_moves)
                if not is_defended:
                    is_blunder = True

            is_mated = not any(True for _ in board_copy.legal_moves)
            if is_mated:
                is_blunder = True

        if is_blunder:
            for alt_move in board.legal_moves:
                if alt_move == move:
                    continue
                alt_piece = board.piece_at(alt_move.from_square)
                if not alt_piece or alt_piece.piece_type in [chess.QUEEN, chess.ROOK]:
                    continue

                board_copy = board.copy()
                board_copy.push(alt_move)
                if not any(c.to_square == alt_move.to_square for c in board_copy.legal_moves):
                    return alt_move

            for alt_move in board.legal_moves:
                if alt_move != move:
                    return alt_move

        return move


    def get_engine_stats(self):
        if self.using_soul_engine:
            return {
                "Engine type": "SoulChess (Endgame)",
                "Neural weight": "0.00",
                "Negamax weight": "1.00",
                "Last eval time": f"{self.last_eval_time:.2f}s",
                "Nodes evaluated": getattr(self.soul_engine, 'nodes', 0),
                "Search depth": getattr(self.soul_engine, 'MAX_DEPTH', 8),
            }
        return {
            "Neural weight": f"{self.nn_eval_weight:.2f}",
            "Negamax weight": f"{self.negamax_eval_weight:.2f}",
            "Last eval time": f"{self.last_eval_time:.2f}s",
            "Nodes evaluated": self.nodes_evaluated,
            "Positions analyzed": self.positions_analyzed,
            "Search depth": self.MAX_DEPTH,
            "Engine type": "Hybrid (Neural + Negamax)"
        }

    def set_nn_weight(self, weight):
        weight = max(0.0, min(1.0, weight))
        self.nn_eval_weight = weight
        self.negamax_eval_weight = 1.0 - weight

    def set_search_depth(self, depth):
        self.MAX_DEPTH = max(1, min(10, depth))

    def set_time_limit(self, seconds):
        self.time_limit = max(0.1, min(30.0, seconds))

    def reset_game(self):
        self.board = chess.Board()
        self.move_log = []
        self.log_printed = False


if __name__ == "__main__":
    engine = HybridChessEngine(debug_mode=True)

    positions = [
        chess.Board(),
        chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
        chess.Board("r4rk1/pp2ppbp/3p1np1/q7/3PPBB1/2N2Q1P/PPP3P1/3RR1K1 b - - 0 15"),
        chess.Board("8/8/8/8/5k2/8/4p3/4K3 w - - 0 50")
    ]

    for i, board in enumerate(positions):
        print(f"\nPosition {i + 1}:")
        print(board)
        move = engine.get_best_move(board)
        print(f"Best move: {move}" if move else "No move found")
