import chess
import json
from typing import Optional


class EliteOpeningBook:

    def __init__(self, filename='elite_opening_book.json', debug=True):
        self.book = {}
        self.debug = debug
        self.load_book(filename)

    def load_book(self, filename: str):
        try:
            with open(filename, 'r') as f:
                self.book = json.load(f)
                print(f"Loaded {len(self.book)} positions into opening book")
        except Exception as e:
            print(f"Error loading opening book: {e}")
            self.book = {}

    def get_move(self, board: chess.Board) -> Optional[chess.Move]:
        try:
            position = board.fen().split(' ')[0]

            if position in self.book:
                moves = self.book[position]
                moves.sort(key=lambda x: float(x[1]), reverse=True)

                for move_uci, _ in moves:
                    move = chess.Move.from_uci(move_uci)
                    if move in board.legal_moves:
                        if self.debug:
                            return move
        except Exception as e:
            print(f"Error retrieving book move: {e}")
        return None
