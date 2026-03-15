import chess
import time
import random
from typing import Optional, List, Tuple
from chess_constants import (
    PIECE_VALUES, MATE_VALUE, MATE_THRESHOLD, MAX_DEPTH, QUIESCENCE_DEPTH,
    TT_EXACT, TT_LOWERBOUND, TT_UPPERBOUND,
    NULL_MOVE_R, LMR_FULL_DEPTH_MOVES, LMR_REDUCTION_LIMIT,
    PIECE_SQUARE_TABLES, KING_MIDDLEGAME_PST, KING_ENDGAME_PST,
)


class BaseChessEngine:

    def __init__(self, debug_mode=False):
        self.PIECE_VALUES = PIECE_VALUES
        self.MATE_VALUE = MATE_VALUE
        self.MATE_THRESHOLD = MATE_THRESHOLD
        self.MAX_DEPTH = MAX_DEPTH
        self.QUIESCENCE_DEPTH = QUIESCENCE_DEPTH

        self.start_time = 0
        self.time_limit = 15.0
        self._abort_search = False

        self.nodes_evaluated = 0
        self.positions_analyzed = 0
        self.cutoffs = 0

        self.transposition_table = {}
        self.tt_max_size = 1_000_000


        self.history_table = {}

        self.killer_moves = [[None, None] for _ in range(128)]

        self.debug_mode = debug_mode


    def _check_time(self) -> bool:
        if self.nodes_evaluated % 2048 == 0:
            if time.time() - self.start_time > self.time_limit:
                self._abort_search = True
        return self._abort_search


    def _tt_lookup(self, board: chess.Board, depth: int, alpha: float, beta: float):
        key = board.board_fen() + (" w" if board.turn else " b")
        entry = self.transposition_table.get(key)
        if entry is None:
            return None, None

        tt_depth, tt_flag, tt_score, tt_move = entry

        if tt_depth >= depth:
            if tt_flag == TT_EXACT:
                return tt_score, tt_move
            elif tt_flag == TT_LOWERBOUND and tt_score >= beta:
                return tt_score, tt_move
            elif tt_flag == TT_UPPERBOUND and tt_score <= alpha:
                return tt_score, tt_move

        return None, tt_move

    def _tt_store(self, board: chess.Board, depth: int, flag: int, score: float, best_move):
        key = board.board_fen() + (" w" if board.turn else " b")
        existing = self.transposition_table.get(key)

        if existing is None or existing[0] <= depth:
            if len(self.transposition_table) >= self.tt_max_size:
                keys = list(self.transposition_table.keys())
                for k in keys[:len(keys) // 2]:
                    del self.transposition_table[k]
            self.transposition_table[key] = (depth, flag, score, best_move)


    def negamax(self, board: chess.Board, depth: int, alpha: float, beta: float,
                ply: int = 0, allow_null: bool = True) -> float:
        self.nodes_evaluated += 1

        if self._check_time():
            return 0

        if board.is_repetition(2) or board.is_fifty_moves():
            return 0
        if board.is_stalemate() or board.is_insufficient_material():
            return 0
        if board.is_checkmate():
            return -(self.MATE_VALUE - ply)

        is_pv = beta - alpha > 1
        in_check = board.is_check()

        if in_check:
            depth += 1

        tt_score, tt_move = self._tt_lookup(board, depth, alpha, beta)
        if tt_score is not None:
            return tt_score

        if depth <= 0:
            return self.quiescence_search(board, alpha, beta, self.QUIESCENCE_DEPTH, ply)

        if allow_null and not in_check and not is_pv and depth >= 3 and \
           not self._is_endgame_material(board):
            board.push(chess.Move.null())
            null_score = -self.negamax(board, depth - 1 - NULL_MOVE_R, -beta, -beta + 1,
                                       ply + 1, allow_null=False)
            board.pop()

            if self._abort_search:
                return 0
            if null_score >= beta:
                return beta

        ordered_moves = self._order_moves_full(board, tt_move, ply)

        best_move = None
        best_score = -self.MATE_VALUE - 1
        moves_searched = 0
        tt_flag = TT_UPPERBOUND

        for move in ordered_moves:
            board.push(move)

            if moves_searched >= LMR_FULL_DEPTH_MOVES and depth >= LMR_REDUCTION_LIMIT and \
               not in_check and not board.is_check() and \
               not board.is_capture(move) and not move.promotion:
                score = -self.negamax(board, depth - 2, -alpha - 1, -alpha, ply + 1)
                if score > alpha:
                    score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)

            elif not is_pv and moves_searched > 0:
                score = -self.negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            else:
                score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)

            board.pop()

            if self._abort_search:
                return 0

            moves_searched += 1

            if score > best_score:
                best_score = score
                best_move = move

            if score > alpha:
                alpha = score
                tt_flag = TT_EXACT

            if alpha >= beta:
                self.cutoffs += 1

                if not board.is_capture(move):
                    if self.killer_moves[ply][0] != move:
                        self.killer_moves[ply][1] = self.killer_moves[ply][0]
                        self.killer_moves[ply][0] = move

                piece = board.piece_at(move.from_square)
                if piece:
                    key = (piece.piece_type, piece.color, move.to_square)
                    self.history_table[key] = self.history_table.get(key, 0) + depth * depth

                tt_flag = TT_LOWERBOUND
                break

        if not self._abort_search:
            self._tt_store(board, depth, tt_flag, best_score, best_move)

        return best_score

    def quiescence_search(self, board: chess.Board, alpha: float, beta: float,
                          depth: int, ply: int) -> float:
        self.nodes_evaluated += 1

        if self._check_time():
            return 0

        if board.is_checkmate():
            return -(self.MATE_VALUE - ply)
        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        stand_pat = self.evaluate_position(board)

        if stand_pat >= beta:
            return beta

        if stand_pat + self.PIECE_VALUES[chess.QUEEN] < alpha:
            return alpha

        alpha = max(alpha, stand_pat)

        if depth <= 0:
            return stand_pat

        tactical_moves = []
        for move in board.legal_moves:
            if board.is_capture(move):
                tactical_moves.append((self._score_capture(board, move) + 10000, move))
            elif board.gives_check(move):
                tactical_moves.append((5000, move))

        tactical_moves.sort(key=lambda x: x[0], reverse=True)

        for _, move in tactical_moves:
            if board.is_capture(move) and not self._see_ge(board, move, 0):
                continue

            board.push(move)
            score = -self.quiescence_search(board, -beta, -alpha, depth - 1, ply + 1)
            board.pop()

            if self._abort_search:
                return 0

            if score >= beta:
                return beta
            alpha = max(alpha, score)

        return alpha


    def _order_moves_full(self, board: chess.Board, tt_move, ply: int) -> List[chess.Move]:
        scored_moves = []

        for move in board.legal_moves:
            score = 0

            if tt_move and move == tt_move:
                score = 1_000_000

            elif board.is_capture(move):
                score = 100_000 + self._score_capture(board, move)

            elif ply < len(self.killer_moves):
                if move == self.killer_moves[ply][0]:
                    score = 90_000
                elif move == self.killer_moves[ply][1]:
                    score = 80_000

            if move.promotion:
                score += 95_000 if move.promotion == chess.QUEEN else 70_000

            if score == 0:
                piece = board.piece_at(move.from_square)
                if piece:
                    key = (piece.piece_type, piece.color, move.to_square)
                    score = self.history_table.get(key, 0)

            scored_moves.append((score, move))

        scored_moves.sort(key=lambda x: x[0], reverse=True)
        return [move for _, move in scored_moves]

    def order_moves(self, board: chess.Board) -> List[chess.Move]:
        return self._order_moves_full(board, None, 0)

    def _score_capture(self, board: chess.Board, move: chess.Move) -> int:
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if not victim or not attacker:
            return 0
        return self.PIECE_VALUES[victim.piece_type] * 10 - self.PIECE_VALUES[attacker.piece_type]

    def score_capture(self, board: chess.Board, move: chess.Move) -> int:
        return self._score_capture(board, move)

    def _see_ge(self, board: chess.Board, move: chess.Move, threshold: int) -> bool:
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if not victim or not attacker:
            return False

        gain = self.PIECE_VALUES[victim.piece_type]
        risk = self.PIECE_VALUES[attacker.piece_type]

        if gain >= risk:
            return True

        board.push(move)
        recaptured = any(r.to_square == move.to_square for r in board.legal_moves)
        board.pop()

        if not recaptured:
            return gain >= threshold
        return gain - risk >= threshold

    def is_good_capture(self, board: chess.Board, move: chess.Move) -> bool:
        return self._see_ge(board, move, 0)

    def select_fallback_move(self, board: chess.Board) -> Optional[chess.Move]:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return None

        for move in legal_moves:
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)
                if victim and attacker and victim.piece_type > attacker.piece_type:
                    return move
            board_copy = board.copy()
            board_copy.push(move)
            if board_copy.is_check():
                return move
            if move.promotion == chess.QUEEN:
                return move

        return random.choice(legal_moves)


    def evaluate_position(self, board: chess.Board) -> float:
        raise NotImplementedError

    def evaluate_material(self, board: chess.Board) -> float:
        score = 0
        for pt in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]:
            score += len(board.pieces(pt, chess.WHITE)) * self.PIECE_VALUES[pt]
            score -= len(board.pieces(pt, chess.BLACK)) * self.PIECE_VALUES[pt]
        return score

    def evaluate_pst(self, board: chess.Board) -> float:
        score = 0
        is_endgame = self._is_endgame_material(board)

        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if not piece:
                continue

            idx = square if piece.color == chess.WHITE else (square ^ 56)

            if piece.piece_type == chess.KING:
                pst = KING_ENDGAME_PST if is_endgame else KING_MIDDLEGAME_PST
            else:
                pst = PIECE_SQUARE_TABLES.get(piece.piece_type)

            if pst:
                value = pst[idx]
                score += value if piece.color == chess.WHITE else -value

        return score

    def evaluate_mobility(self, board: chess.Board) -> float:
        original_turn = board.turn
        board.turn = chess.WHITE
        white_mobility = len(list(board.legal_moves))
        board.turn = chess.BLACK
        black_mobility = len(list(board.legal_moves))
        board.turn = original_turn
        return (white_mobility - black_mobility) * 5

    def evaluate_pawn_structure(self, board: chess.Board) -> float:
        score = 0

        for color in [chess.WHITE, chess.BLACK]:
            sign = 1 if color == chess.WHITE else -1
            pawns = list(board.pieces(chess.PAWN, color))
            pawn_files = [chess.square_file(sq) for sq in pawns]

            for f in range(8):
                count = pawn_files.count(f)
                if count > 1:
                    score -= sign * 15 * (count - 1)

            for sq in pawns:
                f = chess.square_file(sq)
                has_neighbor = any(abs(chess.square_file(other) - f) == 1
                                   for other in pawns if other != sq)
                if not has_neighbor:
                    score -= sign * 20

            for sq in pawns:
                if self._is_passed_pawn(board, sq, color):
                    rank = chess.square_rank(sq)
                    advancement = rank if color == chess.WHITE else (7 - rank)
                    score += sign * (20 + advancement * 15)

        return score

    def _is_passed_pawn(self, board: chess.Board, square: int, color: bool) -> bool:
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        direction = 1 if color == chess.WHITE else -1

        for f in range(max(0, file - 1), min(8, file + 2)):
            r = rank + direction
            while 0 <= r <= 7:
                sq = chess.square(f, r)
                piece = board.piece_at(sq)
                if piece and piece.piece_type == chess.PAWN and piece.color != color:
                    return False
                r += direction

        return True

    def evaluate_king_safety(self, board: chess.Board) -> float:
        if self._is_endgame_material(board):
            return 0

        score = 0
        for color in [chess.WHITE, chess.BLACK]:
            sign = 1 if color == chess.WHITE else -1
            king_sq = board.king(color)
            if king_sq is None:
                continue

            king_file = chess.square_file(king_sq)
            king_rank = chess.square_rank(king_sq)

            if 2 <= king_file <= 5 and board.fullmove_number > 10:
                if not board.has_castling_rights(color):
                    score -= sign * 40

            shield_bonus = 0
            shield_rank = king_rank + (1 if color == chess.WHITE else -1)
            if 0 <= shield_rank <= 7:
                for f in range(max(0, king_file - 1), min(8, king_file + 2)):
                    sq = chess.square(f, shield_rank)
                    piece = board.piece_at(sq)
                    if piece and piece.piece_type == chess.PAWN and piece.color == color:
                        shield_bonus += 10
                    else:
                        shield_bonus -= 10
            score += sign * shield_bonus

            for f in range(max(0, king_file - 1), min(8, king_file + 2)):
                has_pawn = False
                for r in range(8):
                    piece = board.piece_at(chess.square(f, r))
                    if piece and piece.piece_type == chess.PAWN and piece.color == color:
                        has_pawn = True
                        break
                if not has_pawn:
                    score -= sign * 15

        return score

    def detect_hanging_pieces(self, board: chess.Board) -> float:
        penalty = 0
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if not piece or piece.piece_type == chess.KING:
                continue

            attackers = list(board.attackers(not piece.color, square))
            defenders = list(board.attackers(piece.color, square))

            sign = 1 if piece.color == chess.WHITE else -1
            if attackers and not defenders:
                penalty -= sign * self.PIECE_VALUES[piece.piece_type] * 0.5
            elif attackers and defenders:
                min_attacker_val = min(self.PIECE_VALUES[board.piece_at(sq).piece_type]
                                       for sq in attackers if board.piece_at(sq))
                if min_attacker_val < self.PIECE_VALUES[piece.piece_type]:
                    penalty -= sign * (self.PIECE_VALUES[piece.piece_type] - min_attacker_val) * 0.3

        return penalty

    def _is_endgame_material(self, board: chess.Board) -> bool:
        white_queens = len(board.pieces(chess.QUEEN, chess.WHITE))
        black_queens = len(board.pieces(chess.QUEEN, chess.BLACK))

        if white_queens == 0 and black_queens == 0:
            return True

        white_minor_major = len(board.pieces(chess.KNIGHT, chess.WHITE)) + \
                            len(board.pieces(chess.BISHOP, chess.WHITE)) + \
                            len(board.pieces(chess.ROOK, chess.WHITE))
        black_minor_major = len(board.pieces(chess.KNIGHT, chess.BLACK)) + \
                            len(board.pieces(chess.BISHOP, chess.BLACK)) + \
                            len(board.pieces(chess.ROOK, chess.BLACK))

        if white_queens + black_queens == 1 and white_minor_major + black_minor_major <= 1:
            return True

        return white_minor_major + black_minor_major <= 3

    def is_endgame(self, board: chess.Board) -> bool:
        return self._is_endgame_material(board)
