import chess
import time
from typing import Optional
from base_engine import BaseChessEngine


class TraditionalChessEngine(BaseChessEngine):

    def __init__(self, debug_mode=False):
        super().__init__(debug_mode=debug_mode)
        print("Traditional Chess Engine initialized")

    def get_best_move(self, board: chess.Board) -> Optional[chess.Move]:
        try:
            self.start_time = time.time()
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

                score = self._search_root(board, depth, alpha, beta)

                if self._abort_search:
                    break

                if score <= alpha or score >= beta:
                    score = self._search_root(board, depth, float('-inf'), float('inf'))
                    if self._abort_search:
                        break

                key = board.board_fen() + (" w" if board.turn else " b")
                tt_entry = self.transposition_table.get(key)
                if tt_entry and tt_entry[3]:
                    best_move = tt_entry[3]
                    best_score = score

                if self.debug_mode:
                    print(f"Depth {depth}: best={best_move}, score={best_score:.0f}, "
                          f"nodes={self.nodes_evaluated}")

                if abs(best_score) > self.MATE_THRESHOLD:
                    break

            if best_move and best_move in board.legal_moves:
                return best_move
            return self.select_fallback_move(board)

        except Exception as e:
            if self.debug_mode:
                print(f"Error in get_best_move: {e}")
            return self.select_fallback_move(board)

    def _search_root(self, board: chess.Board, depth: int, alpha: float, beta: float) -> float:
        tt_score, tt_move = self._tt_lookup(board, depth, alpha, beta)
        ordered_moves = self._order_moves_full(board, tt_move, 0)

        best_score = -self.MATE_VALUE - 1
        best_move = None

        for i, move in enumerate(ordered_moves):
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

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score

            if alpha >= beta:
                break

        if not self._abort_search and best_move:
            from chess_constants import TT_EXACT
            self._tt_store(board, depth, TT_EXACT, best_score, best_move)

        return best_score


    def evaluate_position(self, board: chess.Board) -> float:
        self.positions_analyzed += 1

        if board.is_checkmate():
            return -self.MATE_VALUE
        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        material = self.evaluate_material(board)
        pst = self.evaluate_pst(board)
        pawn_structure = self.evaluate_pawn_structure(board)
        mobility = self.evaluate_mobility(board)
        king_safety = self.evaluate_king_safety(board)

        if self.is_endgame(board):
            king_position = self._evaluate_king_centralization(board)
            white_eval = material + pst + pawn_structure * 1.5 + mobility * 0.3 + king_position
        else:
            development = self._evaluate_development(board)
            center = self._evaluate_center_control(board)
            white_eval = material + pst + pawn_structure + mobility * 0.3 + \
                         king_safety + development * 0.3 + center * 0.3

        return white_eval if board.turn == chess.WHITE else -white_eval


    def _evaluate_development(self, board: chess.Board) -> float:
        score = 0
        for piece_type in [chess.KNIGHT, chess.BISHOP]:
            for sq in board.pieces(piece_type, chess.WHITE):
                if chess.square_rank(sq) > 0:
                    score += 15
            for sq in board.pieces(piece_type, chess.BLACK):
                if chess.square_rank(sq) < 7:
                    score -= 15

        if board.has_castling_rights(chess.WHITE):
            score += 10
        if board.has_castling_rights(chess.BLACK):
            score -= 10

        return score

    def _evaluate_center_control(self, board: chess.Board) -> float:
        score = 0
        for square in [chess.E4, chess.D4, chess.E5, chess.D5]:
            w_att = len(list(board.attackers(chess.WHITE, square)))
            b_att = len(list(board.attackers(chess.BLACK, square)))
            score += (w_att - b_att) * 8

            piece = board.piece_at(square)
            if piece:
                bonus = 15 if piece.piece_type == chess.PAWN else 10
                score += bonus if piece.color == chess.WHITE else -bonus

        return score

    def _evaluate_king_centralization(self, board: chess.Board) -> float:
        score = 0
        white_king = board.king(chess.WHITE)
        black_king = board.king(chess.BLACK)

        if white_king and black_king:
            w_dist = abs(chess.square_file(white_king) - 3.5) + abs(chess.square_rank(white_king) - 3.5)
            b_dist = abs(chess.square_file(black_king) - 3.5) + abs(chess.square_rank(black_king) - 3.5)
            score += (b_dist - w_dist) * 10

        return score

    def evaluate_exchange(self, move: chess.Move, board: chess.Board) -> float:
        if not board.is_capture(move):
            return 0
        captured = board.piece_at(move.to_square)
        moving = board.piece_at(move.from_square)
        if not captured or not moving:
            return 0
        return self.PIECE_VALUES[captured.piece_type] - self.PIECE_VALUES[moving.piece_type]
