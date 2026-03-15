from typing import Optional, List, Dict, Tuple
import chess
import time
import random

from chess_constants import MATE_VALUE, MATE_THRESHOLD
from opening_book import EliteOpeningBook


class SoulChessEngine:
    def __init__(self):
        self.opening_book = EliteOpeningBook('elite_opening_book.json')
        self.PIECE_VALUES = {
            chess.PAWN: 100,
            chess.KNIGHT: 280,
            chess.BISHOP: 320,
            chess.ROOK: 479,
            chess.QUEEN: 929,
            chess.KING: 60000
        }
        self.move_log = []
        self.log_printed = False

        self.MATE_VALUE = MATE_VALUE
        self.MATE_THRESHOLD = MATE_THRESHOLD
        self.MAX_DEPTH = 8
        self.QUIESCENCE_DEPTH = 4

        self.history_table = {}
        self.killer_moves = [[None, None] for _ in range(100)]
        self.tp_score = {}
        self.tp_move = {}
        self.history = set()
        self.nodes = 0
        self.best_move = None

        self.start_time = 0
        self.time_limit = 5

        self.pst = self._init_piece_square_tables()


    def log_move(self, board: chess.Board, move: chess.Move, player: str) -> None:
        move_number = board.fullmove_number
        move_notation = f"{move_number}. {board.san(move)}" if player == "White" else board.san(move)
        self.move_log.append(move_notation)
        if player == "White":
            print(f"{move_number}. {board.san(move)}", end=" ")
        else:
            print(f"{board.san(move)}")

    def print_game_log(self):
        if not self.log_printed:
            print("\nGame Log:")
            for i in range(0, len(self.move_log), 2):
                white_move = self.move_log[i]
                black_move = self.move_log[i + 1] if i + 1 < len(self.move_log) else ""
                print(f"{white_move} {black_move}")
            self.log_printed = True


    def get_best_move(self, board: chess.Board) -> Optional[chess.Move]:
        try:
            original_fen = board.fen()

            book_move = self.opening_book.get_move(board)
            if book_move:
                return book_move

            self.nodes = 0
            self.start_time = time.time()
            best_move = None
            best_score = float('-inf')

            scored_moves = []
            for move in board.legal_moves:
                score = 0
                piece = board.piece_at(move.from_square)

                if piece and piece.piece_type == chess.KING and \
                        not board.is_castling(move) and board.fullmove_number < 15:
                    score -= 1000

                if board.fullmove_number < 10:
                    if self._is_development_move(board, move):
                        score += 200
                    if piece and piece.piece_type == chess.QUEEN and not board.is_capture(move):
                        score -= 300
                    if piece and piece.piece_type == chess.PAWN:
                        to_file = chess.square_file(move.to_square)
                        if 2 <= to_file <= 5:
                            score += 100

                if board.is_capture(move):
                    victim = board.piece_at(move.to_square)
                    attacker = board.piece_at(move.from_square)
                    if victim and attacker:
                        score += self.PIECE_VALUES[victim.piece_type] - \
                                 (self.PIECE_VALUES[attacker.piece_type] / 10)

                scored_moves.append((score, move))

            scored_moves.sort(reverse=True, key=lambda x: x[0])

            for depth in range(1, self.MAX_DEPTH + 1):
                try:
                    score, move = self.negamax(board, depth, float('-inf'), float('inf'), True)
                    if move and move in board.legal_moves:
                        board.push(move)
                        if not board.is_repetition(2):
                            best_move = move
                            best_score = score
                        board.pop()

                    if abs(score) >= self.MATE_THRESHOLD:
                        break
                    if time.time() - self.start_time > self.time_limit:
                        break
                except TimeoutError:
                    break

            board.set_fen(original_fen)
            if best_move and best_move in board.legal_moves:
                return best_move

            return self.get_safe_fallback_move(board)

        except Exception as e:
            print(f"Error in get_best_move: {e}")
            return self.get_safe_fallback_move(board)


    def negamax(self, board: chess.Board, depth: int, alpha: float, beta: float,
                can_null: bool = True, is_pv: bool = True) -> Tuple[float, Optional[chess.Move]]:
        if board.is_checkmate():
            return -self.MATE_VALUE + board.ply(), None
        if board.is_stalemate() or board.is_insufficient_material():
            return 0, None

        if board.is_check():
            depth += 1

        if depth <= 0:
            return self.evaluate_position(board), None

        best_move = None
        best_value = float('-inf')

        ordered_moves = []
        for move in board.legal_moves:
            score = 0
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                attacker = board.piece_at(move.from_square)
                if victim and attacker:
                    score = self.PIECE_VALUES[victim.piece_type] - (self.PIECE_VALUES[attacker.piece_type] / 10)
                    if not self._is_move_safe(board, move):
                        score -= 1000
            ordered_moves.append((score, move))

        ordered_moves.sort(reverse=True, key=lambda x: x[0])

        for _, move in ordered_moves:
            board.push(move)
            value, _ = self.negamax(board, depth - 1, -beta, -alpha, not can_null, False)
            value = -value
            board.pop()

            if value > best_value:
                best_value = value
                best_move = move
                alpha = max(alpha, value)
                if alpha >= beta:
                    break

        return best_value, best_move


    def evaluate_position(self, board: chess.Board) -> float:
        if board.is_checkmate():
            return -self.MATE_VALUE if board.turn else self.MATE_VALUE
        if board.is_stalemate() or board.is_insufficient_material():
            return 0

        score = 0
        score += self.evaluate_material(board) * 1.0
        score += self._evaluate_hanging_pieces(board) * 0.8
        score += self.evaluate_mobility(board) * 0.1

        return score if board.turn else -score

    def evaluate_material(self, board: chess.Board) -> float:
        score = 0
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if not piece:
                continue

            value = self.PIECE_VALUES[piece.piece_type]
            score += value if piece.color == chess.WHITE else -value

            attackers = list(board.attackers(not piece.color, square))
            defenders = list(board.attackers(piece.color, square))

            if attackers and not defenders:
                adj = value * 0.8
                score += -adj if piece.color == chess.WHITE else adj
            elif attackers:
                min_attacker_value = min(self.PIECE_VALUES[board.piece_at(sq).piece_type] for sq in attackers)
                if min_attacker_value < value:
                    adj = value * 0.3
                    score += -adj if piece.color == chess.WHITE else adj

        return score

    def evaluate_mobility(self, board: chess.Board) -> float:
        original_turn = board.turn
        board.turn = chess.WHITE
        white_mobility = len(list(board.legal_moves))
        board.turn = chess.BLACK
        black_mobility = len(list(board.legal_moves))
        board.turn = original_turn
        return (white_mobility - black_mobility) * 10

    def is_endgame(self, board: chess.Board) -> bool:
        white_material = sum(len(board.pieces(pt, chess.WHITE)) * self.PIECE_VALUES[pt]
                             for pt in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT])
        black_material = sum(len(board.pieces(pt, chess.BLACK)) * self.PIECE_VALUES[pt]
                             for pt in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT])

        no_queens = not board.pieces(chess.QUEEN, chess.WHITE) and \
                    not board.pieces(chess.QUEEN, chess.BLACK)
        queen_alone = (len(board.pieces(chess.QUEEN, chess.WHITE)) == 1 and
                       white_material == self.PIECE_VALUES[chess.QUEEN]) or \
                      (len(board.pieces(chess.QUEEN, chess.BLACK)) == 1 and
                       black_material == self.PIECE_VALUES[chess.QUEEN])
        low_material = white_material + black_material <= \
                       (self.PIECE_VALUES[chess.ROOK] + self.PIECE_VALUES[chess.BISHOP])

        return no_queens or queen_alone or low_material


    def _is_move_safe(self, board: chess.Board, move: chess.Move) -> bool:
        piece = board.piece_at(move.from_square)
        if not piece:
            return True

        board.push(move)
        attackers = list(board.attackers(not board.turn, move.to_square))
        defenders = list(board.attackers(board.turn, move.to_square))
        board.pop()

        if not attackers:
            return True
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            if victim and self.PIECE_VALUES[victim.piece_type] >= self.PIECE_VALUES[piece.piece_type]:
                return True
        return len(defenders) >= len(attackers)

    def _evaluate_hanging_pieces(self, board: chess.Board) -> float:
        score = 0
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if not piece:
                continue

            attackers = list(board.attackers(not piece.color, square))
            defenders = list(board.attackers(piece.color, square))

            if attackers and not defenders:
                mult = 1 if piece.color == chess.WHITE else -1
                score -= self.PIECE_VALUES[piece.piece_type] * mult
            elif attackers:
                min_attacker_value = min(self.PIECE_VALUES[board.piece_at(sq).piece_type] for sq in attackers)
                if min_attacker_value < self.PIECE_VALUES[piece.piece_type]:
                    mult = 1 if piece.color == chess.WHITE else -1
                    score -= 50 * mult

        return score

    def _is_development_move(self, board: chess.Board, move: chess.Move) -> bool:
        piece = board.piece_at(move.from_square)
        if not piece:
            return False

        back_rank = 0 if piece.color == chess.WHITE else 7
        if chess.square_rank(move.from_square) == back_rank:
            if piece.piece_type in [chess.KNIGHT, chess.BISHOP]:
                to_rank = chess.square_rank(move.to_square)
                to_file = chess.square_file(move.to_square)
                if piece.color == chess.WHITE:
                    return 2 <= to_rank <= 4 and 1 <= to_file <= 6
                else:
                    return 3 <= to_rank <= 5 and 1 <= to_file <= 6
        return False

    def _get_capture_value(self, board: chess.Board, move: chess.Move) -> int:
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if not victim or not attacker:
            return 0

        victim_value = self.PIECE_VALUES[victim.piece_type]
        attacker_value = self.PIECE_VALUES[attacker.piece_type]

        board.push(move)
        defenders = list(board.attackers(not board.turn, move.to_square))
        if defenders:
            min_defender_value = min(self.PIECE_VALUES[board.piece_at(sq).piece_type] for sq in defenders)
            board.pop()
            return victim_value - attacker_value if min_defender_value > attacker_value else -100
        board.pop()

        pre_capture_defenders = list(board.attackers(victim.color, move.to_square))
        if pre_capture_defenders:
            if attacker_value > victim_value and not board.is_check():
                return -50
        return victim_value - attacker_value

    def order_captures(self, board: chess.Board) -> List[chess.Move]:
        captures = []
        for move in board.legal_moves:
            if board.is_capture(move):
                score = self._score_capture(board, move)
                captures.append((score, move))
        captures.sort(key=lambda x: x[0], reverse=True)
        return [move for _, move in captures]

    def _score_capture(self, board: chess.Board, move: chess.Move) -> float:
        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if not victim or not attacker:
            return -1000

        score = self.PIECE_VALUES[victim.piece_type] - (self.PIECE_VALUES[attacker.piece_type] / 10)

        defenders = list(board.attackers(victim.color, move.to_square))
        if defenders and attacker.piece_type > victim.piece_type:
            score -= 500
        if attacker.piece_type < victim.piece_type:
            score += 200

        if self._static_exchange_evaluation(board, move):
            score += 300
        else:
            score -= 1000
        return score

    def evaluate_capture_sequence(self, board: chess.Board, move: chess.Move, depth: int = 3) -> float:
        if depth == 0 or not board.is_capture(move):
            return 0

        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if not victim or not attacker:
            return 0

        board.push(move)
        score = self.PIECE_VALUES[victim.piece_type]
        best_recapture_score = 0
        for recapture in board.legal_moves:
            if board.is_capture(recapture) and recapture.to_square == move.to_square:
                recapture_score = -self.evaluate_capture_sequence(board, recapture, depth - 1)
                best_recapture_score = max(best_recapture_score, recapture_score)
        board.pop()
        return score - best_recapture_score

    def _find_fork_targets(self, board: chess.Board, from_square: int) -> List[Tuple[int, int]]:
        piece = board.piece_at(from_square)
        if not piece:
            return []

        targets = []
        for to_square in chess.SQUARES:
            if board.piece_at(to_square) and chess.Move(from_square, to_square) in board.legal_moves:
                targets.append((to_square, self.PIECE_VALUES[board.piece_at(to_square).piece_type]))

        fork_targets = []
        for i, (sq1, val1) in enumerate(targets):
            for sq2, val2 in targets[i + 1:]:
                if val1 + val2 >= self.PIECE_VALUES[piece.piece_type]:
                    fork_targets.append((sq1, sq2))
        return fork_targets

    def enhanced_quiescence(self, board: chess.Board, alpha: float, beta: float) -> float:
        stand_pat = self.evaluate_position(board)
        if stand_pat >= beta:
            return beta
        if stand_pat < alpha - self.PIECE_VALUES[chess.QUEEN]:
            return alpha
        alpha = max(alpha, stand_pat)

        for move in self.order_captures(board):
            if not board.is_capture(move) and not board.gives_check(move):
                continue
            if not self._static_exchange_evaluation(board, move):
                continue
            board.push(move)
            score = -self.enhanced_quiescence(board, -beta, -alpha)
            board.pop()
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha


    def _has_castled(self, board: chess.Board, color: bool) -> bool:
        king_square = board.king(color)
        if not king_square:
            return False
        king_file = chess.square_file(king_square)
        return king_file in [2, 6] or \
            (king_file != 4 and not board.has_castling_rights(color))

    def _evaluate_pawn_shield(self, board: chess.Board, king_square: int, color: bool) -> int:
        score = 0
        king_file = chess.square_file(king_square)
        king_rank = chess.square_rank(king_square)

        if king_file == 0:
            shield_files = [0, 1, 2]
        elif king_file == 7:
            shield_files = [5, 6, 7]
        else:
            shield_files = [max(0, king_file - 1), king_file, min(7, king_file + 1)]

        for f in shield_files:
            found_shield = False
            for r in range(max(0, king_rank - 2), min(8, king_rank + 2)):
                square = chess.square(f, r)
                piece = board.piece_at(square)
                if piece and piece.piece_type == chess.PAWN:
                    distance = abs(r - king_rank) + abs(f - king_file)
                    if piece.color == color:
                        found_shield = True
                        score += max(0, 20 - distance * 5)
                        if (color == chess.WHITE and r > king_rank) or \
                                (color == chess.BLACK and r < king_rank):
                            score += 5
                    else:
                        score -= max(0, 25 - distance * 5)
                        if (color == chess.WHITE and r > king_rank) or \
                                (color == chess.BLACK and r < king_rank):
                            score -= 10
            if not found_shield:
                score -= 15
        return score

    def _is_file_open(self, board: chess.Board, file: int) -> bool:
        for rank in range(8):
            piece = board.piece_at(chess.square(file, rank))
            if piece and piece.piece_type == chess.PAWN:
                return False
        return True

    def _is_file_semi_open(self, board: chess.Board, file: int, color: bool) -> bool:
        for rank in range(8):
            piece = board.piece_at(chess.square(file, rank))
            if piece and piece.piece_type == chess.PAWN and piece.color == color:
                return False
        return True

    def _get_king_attack_zone(self, king_square: int) -> list:
        files = list(range(max(0, chess.square_file(king_square) - 2),
                           min(8, chess.square_file(king_square) + 2)))
        ranks = list(range(max(0, chess.square_rank(king_square) - 2),
                           min(8, chess.square_rank(king_square) + 2)))
        return [chess.square(f, r) for f in files for r in ranks if 0 <= chess.square(f, r) <= 63]

    def is_passed_pawn(self, board: chess.Board, square: int, color: bool) -> bool:
        file = chess.square_file(square)
        rank = chess.square_rank(square)
        direction = 1 if color == chess.WHITE else -1

        for f in range(max(0, file - 1), min(8, file + 2)):
            r = rank + direction
            while (color == chess.WHITE and r <= 7) or (color == chess.BLACK and r >= 0):
                sq = chess.square(f, r)
                piece = board.piece_at(sq)
                if piece and piece.piece_type == chess.PAWN and piece.color != color:
                    return False
                r += direction
        return True

    def _static_exchange_evaluation(self, board: chess.Board, move: chess.Move) -> bool:
        if not board.is_capture(move):
            return True

        victim = board.piece_at(move.to_square)
        attacker = board.piece_at(move.from_square)
        if not victim or not attacker:
            return True

        total_gain = self.PIECE_VALUES[victim.piece_type]
        current_value = self.PIECE_VALUES[attacker.piece_type]

        board.push(move)
        while True:
            attackers = list(board.attackers(not board.turn, move.to_square))
            if not attackers:
                board.pop()
                return total_gain >= current_value

            min_attacker = None
            min_attacker_value = float('inf')
            for square in attackers:
                piece = board.piece_at(square)
                if piece and self.PIECE_VALUES[piece.piece_type] < min_attacker_value:
                    min_attacker = square
                    min_attacker_value = self.PIECE_VALUES[piece.piece_type]

            if min_attacker is None:
                board.pop()
                return total_gain >= current_value

            recapture = chess.Move(min_attacker, move.to_square)
            board.push(recapture)

            total_gain = -total_gain + current_value
            current_value = min_attacker_value

            if total_gain < -current_value:
                board.pop()
                board.pop()
                return False

        board.pop()
        return total_gain >= current_value


    def get_safe_fallback_move(self, board: chess.Board) -> Optional[chess.Move]:
        try:
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                return None

            scored_moves = []
            for move in legal_moves:
                score = 0
                piece = board.piece_at(move.from_square)
                if not piece:
                    continue

                if piece.piece_type == chess.KING and not board.is_castling(move):
                    score -= 1000
                if piece.piece_type == chess.QUEEN and board.fullmove_number < 10:
                    score -= 500
                if self._is_development_move(board, move):
                    score += 300
                if board.is_capture(move):
                    victim = board.piece_at(move.to_square)
                    if victim:
                        score += self.PIECE_VALUES[victim.piece_type]
                        if piece.piece_type != chess.QUEEN:
                            score += 50

                board.push(move)
                if board.is_check() and self._is_safe_check(board):
                    score += 200
                board.pop()

                to_file = chess.square_file(move.to_square)
                to_rank = chess.square_rank(move.to_square)
                if 2 <= to_file <= 5 and 2 <= to_rank <= 5:
                    score += 100

                scored_moves.append((score, move))

            if scored_moves:
                scored_moves.sort(reverse=True, key=lambda x: x[0])
                return scored_moves[0][1]
            return legal_moves[0]

        except Exception as e:
            print(f"Error in get_safe_fallback_move: {e}")
            try:
                return next(iter(board.legal_moves))
            except:
                return None

    def _is_safe_check(self, board: chess.Board) -> bool:
        for checker in board.checkers():
            attackers = len(list(board.attackers(not board.turn, checker)))
            defenders = len(list(board.attackers(board.turn, checker)))
            if attackers > defenders:
                return False
        return True


    def _init_piece_square_tables(self) -> Dict:
        return {
            chess.PAWN: [
                0, 0, 0, 0, 0, 0, 0, 0,
                78, 83, 86, 73, 102, 82, 85, 90,
                7, 29, 21, 44, 40, 31, 44, 7,
                -17, 16, -2, 15, 14, 0, 15, -13,
                -26, 3, 10, 9, 6, 1, 0, -23,
                -22, 9, 5, -11, -10, -2, 3, -19,
                -31, 8, -7, -37, -36, -14, 3, -31,
                0, 0, 0, 0, 0, 0, 0, 0
            ],
            chess.KNIGHT: [
                -66, -53, -75, -75, -10, -55, -58, -70,
                -3, -6, 100, -36, 4, 62, -4, -14,
                10, 67, 1, 74, 73, 27, 62, -2,
                24, 24, 45, 37, 33, 41, 25, 17,
                -1, 5, 31, 21, 22, 35, 2, 0,
                -18, 10, 13, 22, 18, 15, 11, -14,
                -23, -15, 2, 0, 2, 0, -23, -20,
                -74, -23, -26, -24, -19, -35, -22, -69
            ],
            chess.BISHOP: [
                -59, -78, -82, -76, -23, -107, -37, -50,
                -11, 20, 35, -42, -39, 31, 2, -22,
                -9, 39, -32, 41, 52, -10, 28, -14,
                25, 17, 20, 34, 26, 25, 15, 10,
                13, 10, 17, 23, 17, 16, 0, 7,
                14, 25, 24, 15, 8, 25, 20, 15,
                19, 20, 11, 6, 7, 6, 20, 16,
                -7, 2, -15, -12, -14, -15, -10, -10
            ],
            chess.ROOK: [
                35, 29, 33, 4, 37, 33, 56, 50,
                55, 29, 56, 67, 55, 62, 34, 60,
                19, 35, 28, 33, 45, 27, 25, 15,
                0, 5, 16, 13, 18, -4, -9, -6,
                -28, -35, -16, -21, -13, -29, -46, -30,
                -42, -28, -42, -25, -25, -35, -26, -46,
                -53, -38, -31, -26, -29, -43, -44, -53,
                -30, -24, -18, 5, -2, -18, -31, -32
            ],
            chess.QUEEN: [
                6, 1, -8, -104, 69, 24, 88, 26,
                14, 32, 60, -10, 20, 76, 57, 24,
                -2, 43, 32, 60, 72, 63, 43, 2,
                1, -16, 22, 17, 25, 20, -13, -6,
                -14, -15, -2, -5, -1, -10, -20, -22,
                -30, -6, -13, -11, -16, -11, -16, -27,
                -36, -18, 0, -19, -15, -15, -21, -38,
                -39, -30, -31, -13, -31, -36, -34, -42
            ],
            chess.KING: [
                4, 54, 47, -99, -99, 60, 83, -62,
                -32, 10, 55, 56, 56, 55, 10, 3,
                -62, 12, -57, 44, -67, 28, 37, -31,
                -55, 50, 11, -4, -19, 13, 0, -49,
                -55, -43, -52, -28, -51, -47, -8, -50,
                -47, -42, -43, -79, -64, -32, -29, -32,
                -4, 3, -14, -50, -57, -18, 13, 4,
                17, 30, -3, -14, 6, -1, 40, 18
            ]
        }
