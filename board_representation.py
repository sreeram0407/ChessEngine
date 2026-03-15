import numpy as np
import chess
import collections
from typing import List, Dict, Tuple, Optional, Deque


def enhanced_board_to_planes(board, move_history=None):
    basic_planes = basic_board_to_planes(board)
    additional_planes = []

    attack_map_white = np.zeros((8, 8), dtype=np.float32)
    attack_map_black = np.zeros((8, 8), dtype=np.float32)

    for square in chess.SQUARES:
        white_attackers = len(list(board.attackers(chess.WHITE, square)))
        attack_map_white[7 - chess.square_rank(square), chess.square_file(square)] = white_attackers

        black_attackers = len(list(board.attackers(chess.BLACK, square)))
        attack_map_black[7 - chess.square_rank(square), chess.square_file(square)] = black_attackers

    attack_map_white = np.minimum(attack_map_white / 3.0, 1.0)
    attack_map_black = np.minimum(attack_map_black / 3.0, 1.0)

    additional_planes.append(attack_map_white)
    additional_planes.append(attack_map_black)

    material_values = {
        chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
        chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0
    }

    total_material = 0
    for piece_type in material_values:
        total_material += len(list(board.pieces(piece_type, chess.WHITE))) * material_values[piece_type]
        total_material += len(list(board.pieces(piece_type, chess.BLACK))) * material_values[piece_type]

    phase_plane = np.ones((8, 8), dtype=np.float32) * (total_material / 78.0)
    additional_planes.append(phase_plane)

    if board.has_kingside_castling_rights(chess.WHITE):
        additional_planes.append(np.ones((8, 8), dtype=np.float32))
    else:
        additional_planes.append(np.zeros((8, 8), dtype=np.float32))

    if board.has_queenside_castling_rights(chess.WHITE):
        additional_planes.append(np.ones((8, 8), dtype=np.float32))
    else:
        additional_planes.append(np.zeros((8, 8), dtype=np.float32))

    if board.has_kingside_castling_rights(chess.BLACK):
        additional_planes.append(np.ones((8, 8), dtype=np.float32))
    else:
        additional_planes.append(np.zeros((8, 8), dtype=np.float32))

    if board.has_queenside_castling_rights(chess.BLACK):
        additional_planes.append(np.ones((8, 8), dtype=np.float32))
    else:
        additional_planes.append(np.zeros((8, 8), dtype=np.float32))

    if board.turn == chess.WHITE:
        additional_planes.append(np.ones((8, 8), dtype=np.float32))
    else:
        additional_planes.append(np.zeros((8, 8), dtype=np.float32))

    if move_history is not None:
        for prev_board in list(move_history)[-2:]:
            piece_planes = basic_board_to_planes(prev_board)

            white_pieces = np.zeros((8, 8), dtype=np.float32)
            black_pieces = np.zeros((8, 8), dtype=np.float32)

            for i in range(6):
                white_pieces += piece_planes[:, :, i]
                black_pieces += piece_planes[:, :, i + 6]

            prev_attack_white = np.zeros((8, 8), dtype=np.float32)
            prev_attack_black = np.zeros((8, 8), dtype=np.float32)

            for square in chess.SQUARES:
                white_attackers = len(list(prev_board.attackers(chess.WHITE, square)))
                black_attackers = len(list(prev_board.attackers(chess.BLACK, square)))

                prev_attack_white[7 - chess.square_rank(square), chess.square_file(square)] = min(white_attackers / 3.0, 1.0)
                prev_attack_black[7 - chess.square_rank(square), chess.square_file(square)] = min(black_attackers / 3.0, 1.0)

            additional_planes.append(white_pieces)
            additional_planes.append(black_pieces)
            additional_planes.append(prev_attack_white)
            additional_planes.append(prev_attack_black)

    all_planes = np.dstack([basic_planes] + additional_planes)

    return all_planes


def basic_board_to_planes(board):
    planes = np.zeros((8, 8, 12), dtype=np.float32)

    piece_to_channel = {
        (chess.PAWN, chess.WHITE): 0,
        (chess.KNIGHT, chess.WHITE): 1,
        (chess.BISHOP, chess.WHITE): 2,
        (chess.ROOK, chess.WHITE): 3,
        (chess.QUEEN, chess.WHITE): 4,
        (chess.KING, chess.WHITE): 5,
        (chess.PAWN, chess.BLACK): 6,
        (chess.KNIGHT, chess.BLACK): 7,
        (chess.BISHOP, chess.BLACK): 8,
        (chess.ROOK, chess.BLACK): 9,
        (chess.QUEEN, chess.BLACK): 10,
        (chess.KING, chess.BLACK): 11
    }

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            rank = 7 - (square // 8)
            file = square % 8

            channel = piece_to_channel[(piece.piece_type, piece.color)]
            planes[rank, file, channel] = 1.0

    return planes


def create_move_history_tracker(max_history=4):
    return collections.deque(maxlen=max_history)


def update_move_history(history, board):
    board_copy = board.copy()
    history.append(board_copy)
    return history


def board_to_planes(board):
    return basic_board_to_planes(board)


def move_to_policy_index(move):
    return move.from_square * 64 + move.to_square


def policy_index_to_move(index, board):
    from_square = index // 64
    to_square = index % 64

    piece = board.piece_at(from_square)
    is_promotion = (piece and piece.piece_type == chess.PAWN and
                    ((piece.color == chess.WHITE and chess.square_rank(to_square) == 7) or
                     (piece.color == chess.BLACK and chess.square_rank(to_square) == 0)))

    if is_promotion:
        return chess.Move(from_square, to_square, promotion=chess.QUEEN)
    else:
        return chess.Move(from_square, to_square)
