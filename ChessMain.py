import pygame
import chess
from HybridChessEngine import HybridChessEngine
import os


class PromotionDialog:
    def __init__(self, screen, x, y, square_size, is_white):
        self.screen = screen
        self.pieces = ['q', 'r', 'b', 'n']
        self.piece_images = {}
        self.rects = []

        self.x = x
        self.y = y
        self.square_size = square_size
        self.width = square_size
        self.height = square_size * 4

        piece_prefix = 'w' if is_white else 'b'
        for piece in self.pieces:
            image = pygame.image.load(f"chessPieces/{piece_prefix}{piece.upper()}.png")
            self.piece_images[piece] = pygame.transform.scale(image, (square_size, square_size))

    def draw(self):
        dialog_rect = pygame.Rect(self.x, self.y, self.width, self.height)
        pygame.draw.rect(self.screen, (255, 255, 255), dialog_rect)
        pygame.draw.rect(self.screen, (0, 0, 0), dialog_rect, 2)

        self.rects = []
        for i, piece in enumerate(self.pieces):
            piece_rect = pygame.Rect(self.x, self.y + i * self.square_size,
                                     self.square_size, self.square_size)
            self.rects.append((piece_rect, piece))
            pygame.draw.rect(self.screen, (200, 200, 200), piece_rect)
            self.screen.blit(self.piece_images[piece], piece_rect)
            pygame.draw.rect(self.screen, (0, 0, 0), piece_rect, 1)

    def handle_click(self, pos):
        for rect, piece in self.rects:
            if rect.collidepoint(pos):
                return chess.Piece.from_symbol(piece.upper()).piece_type
        return None


class ChessGUI:
    def __init__(self, engine=None):
        pygame.init()
        self.BOARD_SIZE = 640
        self.SQUARE_SIZE = self.BOARD_SIZE // 8
        self.SIDE_PANEL_WIDTH = 300

        self.WINDOW_SIZE = (self.BOARD_SIZE + self.SIDE_PANEL_WIDTH, self.BOARD_SIZE)
        self.screen = pygame.display.set_mode(self.WINDOW_SIZE)
        pygame.display.set_caption("Hybrid Chess Engine")

        self.LIGHT_SQUARE = pygame.Color('#EEEED2')
        self.DARK_SQUARE = pygame.Color('#769656')
        self.HIGHLIGHT = pygame.Color('#BACA44')
        self.LAST_MOVE = pygame.Color('#AAC789')
        self.PANEL_BG = pygame.Color('#2C2C2C')
        self.TEXT_COLOR = pygame.Color('#FFFFFF')

        if engine is None:
            self.engine = HybridChessEngine(use_opening_book=True, debug_mode=True)
        else:
            self.engine = engine
        self.ai = self.engine

        self.move_log = []
        self.log_printed = False

        self.debug_button = pygame.Rect(self.BOARD_SIZE + 20, self.BOARD_SIZE - 40, 160, 30)
        self.debug_enabled = True

        self.font = pygame.font.Font(None, 24)
        self.title_font = pygame.font.Font(None, 32)

        self.selected_square = None
        self.highlighted_square = None
        self.last_move = None
        self.is_player_turn = True
        self.game_running = True
        self.captured_pieces = {'white': [], 'black': []}
        self.CAPTURED_PIECE_SIZE = self.SQUARE_SIZE // 7
        self.small_piece_images = self.load_pieces(size=self.CAPTURED_PIECE_SIZE)
        self.CAPTURE_SPACING = 30
        self.SECTION_SPACING = 100
        self.board_flipped = False

        self.flip_button = pygame.Rect(
            self.BOARD_SIZE + 20,
            self.BOARD_SIZE - 100,
            160,
            30
        )

        self.piece_images = self.load_pieces()
        self.small_piece_images = self.load_pieces(size=self.SQUARE_SIZE // 2)

        self.square_positions = [
            pygame.Rect(col * self.SQUARE_SIZE, row * self.SQUARE_SIZE,
                        self.SQUARE_SIZE, self.SQUARE_SIZE)
            for row in range(8) for col in range(8)
        ]

        if not hasattr(self.engine, 'board'):
            print("Creating board attribute on engine")
            self.engine.board = chess.Board()

    def log_move(self, move: chess.Move, is_player: bool):
        try:
            move_number = self.engine.board.fullmove_number
            move_str = move.uci()

            if is_player:
                log_entry = f"{move_number}. {move_str}"
                print(f"{move_number}. {move_str}", end=" ")
            else:
                log_entry = move_str
                print(f"{move_str}")

            self.move_log.append(log_entry)

        except Exception as e:
            print(f"Error logging move: {e}")

    def load_pieces(self, size=None):
        if size is None:
            size = self.SQUARE_SIZE

        piece_map = {
            'P': 'wP', 'R': 'wR', 'N': 'wN', 'B': 'wB', 'Q': 'wQ', 'K': 'wK',
            'p': 'bP', 'r': 'bR', 'n': 'bN', 'b': 'bB', 'q': 'bQ', 'k': 'bK'
        }
        pieces = {}
        for piece, filename in piece_map.items():
            image = pygame.image.load(f"chessPieces/{filename}.png")
            pieces[piece] = pygame.transform.smoothscale(image, (size, size))
        return pieces

    def draw_side_panel(self):
        panel_rect = pygame.Rect(self.BOARD_SIZE, 0, self.SIDE_PANEL_WIDTH, self.BOARD_SIZE)
        pygame.draw.rect(self.screen, self.PANEL_BG, panel_rect)

        title = self.title_font.render("Hybrid Chess Engine", True, self.TEXT_COLOR)
        self.screen.blit(title, (self.BOARD_SIZE + 20, 20))

        white_y = 80
        black_y = white_y + self.SECTION_SPACING

        for color, y_pos in [('white', white_y), ('black', black_y)]:
            text = self.font.render(f"{color.capitalize()} captures:", True, self.TEXT_COLOR)
            self.screen.blit(text, (self.BOARD_SIZE + 20, y_pos))

            pieces_per_row = (self.SIDE_PANEL_WIDTH - 40) // self.CAPTURE_SPACING
            for i, piece in enumerate(self.captured_pieces[color]):
                row = i // pieces_per_row
                col = i % pieces_per_row
                x = self.BOARD_SIZE + 20 + (col * self.CAPTURE_SPACING)
                y = y_pos + 30 + (row * self.CAPTURE_SPACING)
                self.screen.blit(self.small_piece_images[piece], (x, y))

        turn_y = black_y + 100
        turn_text = "White's turn" if self.engine.board.turn else "Black's turn"
        text = self.font.render(turn_text, True, self.TEXT_COLOR)
        self.screen.blit(text, (self.BOARD_SIZE + 20, turn_y))

        button_y = turn_y + 50
        self.debug_button.y = button_y
        button_color = (0, 255, 0) if self.debug_enabled else (255, 0, 0)
        pygame.draw.rect(self.screen, button_color, self.debug_button)
        text = self.font.render("Debug Mode", True, (0, 0, 0))
        text_rect = text.get_rect(center=self.debug_button.center)
        self.screen.blit(text, text_rect)

        flip_button_color = pygame.Color('gray')
        pygame.draw.rect(self.screen, flip_button_color, self.flip_button)
        flip_text = self.font.render("Flip Board", True, (0, 0, 0))
        flip_text_rect = flip_text.get_rect(center=self.flip_button.center)
        self.screen.blit(flip_text, flip_text_rect)

        if self.debug_enabled:
            try:
                debug_y = button_y + 50

                try:
                    material_score = self.ai.evaluate_material(self.engine.board)
                    position_score = self.ai.evaluate_position(self.engine.board)

                    eval_color = pygame.Color('white')
                    if position_score > 100:
                        eval_color = pygame.Color('light green')
                    elif position_score < -100:
                        eval_color = pygame.Color('light coral')

                    eval_text = f"Evaluation: {position_score:.2f} cp"
                    text = self.font.render(eval_text, True, eval_color)
                    self.screen.blit(text, (self.BOARD_SIZE + 20, debug_y))
                    debug_y += 25
                except Exception as e:
                    print(f"Error in evaluation: {e}")

                try:
                    is_endgame = self.ai.is_endgame(self.engine.board)
                    phase_text = "Endgame" if is_endgame else "Middlegame"
                    text = self.font.render(f"Phase: {phase_text}", True, self.TEXT_COLOR)
                    self.screen.blit(text, (self.BOARD_SIZE + 20, debug_y))
                    debug_y += 25
                except Exception as e:
                    print(f"Error in phase detection: {e}")

                if hasattr(self.ai, 'get_engine_stats'):
                    try:
                        stats = self.ai.get_engine_stats()
                        for key, value in stats.items():
                            if key not in ["Positions analyzed", "Engine type", "Nodes evaluated"]:
                                text = self.font.render(f"{key}: {value}", True, self.TEXT_COLOR)
                                self.screen.blit(text, (self.BOARD_SIZE + 20, debug_y))
                                debug_y += 25
                    except Exception as e:
                        print(f"Error in engine stats: {e}")

                try:
                    white_pieces = len(list(self.engine.board.pieces(chess.PAWN, chess.WHITE))) + \
                                   len(list(self.engine.board.pieces(chess.KNIGHT, chess.WHITE))) + \
                                   len(list(self.engine.board.pieces(chess.BISHOP, chess.WHITE))) + \
                                   len(list(self.engine.board.pieces(chess.ROOK, chess.WHITE))) + \
                                   len(list(self.engine.board.pieces(chess.QUEEN, chess.WHITE)))

                    black_pieces = len(list(self.engine.board.pieces(chess.PAWN, chess.BLACK))) + \
                                   len(list(self.engine.board.pieces(chess.KNIGHT, chess.BLACK))) + \
                                   len(list(self.engine.board.pieces(chess.BISHOP, chess.BLACK))) + \
                                   len(list(self.engine.board.pieces(chess.ROOK, chess.BLACK))) + \
                                   len(list(self.engine.board.pieces(chess.QUEEN, chess.BLACK)))

                    text = self.font.render(f"Pieces W/B: {white_pieces}/{black_pieces}", True, self.TEXT_COLOR)
                    self.screen.blit(text, (self.BOARD_SIZE + 20, debug_y))
                    debug_y += 25
                except Exception as e:
                    print(f"Error in piece counts: {e}")

                try:
                    check_status = "Yes" if self.engine.board.is_check() else "No"
                    text = self.font.render(f"In check: {check_status}", True, self.TEXT_COLOR)
                    self.screen.blit(text, (self.BOARD_SIZE + 20, debug_y))
                    debug_y += 25
                except Exception as e:
                    print(f"Error in check status: {e}")

                bottom_y = self.BOARD_SIZE - 120

                if hasattr(self.ai, 'get_engine_stats'):
                    try:
                        stats = self.ai.get_engine_stats()

                        if "Nodes evaluated" in stats:
                            nodes_text = f"Nodes: {stats['Nodes evaluated']:,}"
                            text = self.font.render(nodes_text, True, self.TEXT_COLOR)
                            self.screen.blit(text, (self.BOARD_SIZE + 20, bottom_y))
                            bottom_y += 25

                        if "Engine type" in stats:
                            engine_type = stats["Engine type"]
                            text = self.font.render(f"Engine: {engine_type}", True, pygame.Color('green'))
                            self.screen.blit(text, (self.BOARD_SIZE + 20, bottom_y))
                    except Exception as e:
                        print(f"Error in performance metrics: {e}")

            except Exception as e:
                error_text = self.font.render(f"Debug error: {str(e)}", True, pygame.Color('red'))
                self.screen.blit(error_text, (self.BOARD_SIZE + 20, button_y + 50))

    def draw_board(self):
        for i, rect in enumerate(self.square_positions):
            row, col = divmod(i, 8)
            if self.board_flipped:
                square = chess.square(7 - col, row)
            else:
                square = chess.square(col, 7 - row)

            color = self.LIGHT_SQUARE if (row + col) % 2 == 0 else self.DARK_SQUARE

            if self.selected_square == square:
                color = self.HIGHLIGHT
            elif self.selected_square is not None and \
                    chess.Move(self.selected_square, square) in self.engine.board.legal_moves:
                color = pygame.Color('yellow')

            if self.last_move and square in [self.last_move.from_square, self.last_move.to_square]:
                color = pygame.Color('light blue')

            pygame.draw.rect(self.screen, color, rect)

        for square in chess.SQUARES:
            piece = self.engine.board.piece_at(square)
            if piece:
                if self.board_flipped:
                    col = 7 - chess.square_file(square)
                    row = chess.square_rank(square)
                else:
                    col = chess.square_file(square)
                    row = 7 - chess.square_rank(square)

                piece_img = self.piece_images[piece.symbol()]
                self.screen.blit(piece_img,
                                 (col * self.SQUARE_SIZE, row * self.SQUARE_SIZE))
        self.draw_coordinates()
        self.draw_side_panel()

        pygame.display.flip()
        if not self.game_running:
            self.game_over()

    def update_captured_pieces(self, move):
        captured = None
        if self.engine.board.is_capture(move):
            target_square = move.to_square
            captured = self.engine.board.piece_at(target_square)

        if captured:
            if captured.color == chess.WHITE:
                self.captured_pieces['black'].append(captured.symbol())
            else:
                self.captured_pieces['white'].append(captured.symbol())

    def handle_click(self, pos):
        if not self.game_running:
            return

        if not self.is_player_turn:
            return

        if self.debug_button.collidepoint(pos):
            self.debug_enabled = not self.debug_enabled
            self.ai.debug_mode = self.debug_enabled
            return

        if self.flip_button.collidepoint(pos):
            self.board_flipped = not self.board_flipped
            self.draw_board()
            return

        if pos[0] >= self.BOARD_SIZE:
            return

        col = pos[0] // self.SQUARE_SIZE
        row = pos[1] // self.SQUARE_SIZE

        if self.board_flipped:
            square = chess.square(7 - col, row)
        else:
            square = chess.square(col, 7 - row)

        if 0 <= col <= 7 and 0 <= row <= 7:
            if self.selected_square is None:
                piece = self.engine.board.piece_at(square)
                if piece and piece.color == chess.WHITE:
                    self.selected_square = square
                    self.highlighted_square = square
            else:
                piece = self.engine.board.piece_at(self.selected_square)
                is_promotion = (piece and piece.piece_type == chess.PAWN and
                                ((piece.color == chess.WHITE and chess.square_rank(square) == 7) or
                                 (piece.color == chess.BLACK and chess.square_rank(square) == 0)))

                move = chess.Move(self.selected_square, square,
                                  promotion=chess.QUEEN if is_promotion else None)

                if move in self.engine.board.legal_moves:
                    self.update_captured_pieces(move)
                    self.engine.board.push(move)
                    self.log_move(move, True)
                    self.last_move = move
                    self.selected_square = None
                    self.highlighted_square = None

                    if self.engine.board.is_game_over():
                        self.game_over()
                        return

                    self.is_player_turn = False
                    self.make_ai_move()
                else:
                    self.selected_square = None
                    self.highlighted_square = None

    def make_ai_move(self):
        if not self.game_running:
            return

        if self.is_player_turn:
            print("Warning: make_ai_move called during player's turn")
            return

        try:
            if self.engine.board.turn != chess.BLACK:
                print("Error: It's not black's turn but AI is trying to make a move!")
                print(f"Current turn: {'White' if self.engine.board.turn else 'Black'}")
                print(f"Board state: {self.engine.board.fen()}")
                self.is_player_turn = True
                return

            ai_move = self.ai.get_best_move(self.engine.board)

            if ai_move is None:
                print("AI returned None as a move!")
                self.is_player_turn = True
                return

            if ai_move not in self.engine.board.legal_moves:
                print(f"AI move {ai_move.uci()} is not legal in the current board state")
                print(f"Legal moves: {[m.uci() for m in self.engine.board.legal_moves]}")
                self.is_player_turn = True
                return

            piece = self.engine.board.piece_at(ai_move.from_square)
            if (piece and piece.piece_type == chess.PAWN and
                    ((piece.color == chess.WHITE and chess.square_rank(ai_move.to_square) == 7) or
                     (piece.color == chess.BLACK and chess.square_rank(ai_move.to_square) == 0))):
                ai_move = chess.Move(ai_move.from_square, ai_move.to_square, promotion=chess.QUEEN)

            self.update_captured_pieces(ai_move)
            self.engine.board.push(ai_move)
            self.log_move(ai_move, False)
            self.last_move = ai_move

            self.is_player_turn = True

            if self.engine.board.is_game_over():
                self.game_over()

        except Exception as e:
            print(f"Error in make_ai_move: {e}")
            import traceback
            traceback.print_exc()
            self.is_player_turn = True

    def draw_coordinates(self):
        for i in range(8):
            if self.board_flipped:
                rank_label = str(i + 1)
            else:
                rank_label = str(8 - i)
            text = self.font.render(rank_label, True, pygame.Color('white'))
            self.screen.blit(text, (5, i * self.SQUARE_SIZE + self.SQUARE_SIZE // 3))

            if self.board_flipped:
                file_label = chr(104 - i)
            else:
                file_label = chr(97 + i)
            text = self.font.render(file_label, True, pygame.Color('white'))
            self.screen.blit(text, (i * self.SQUARE_SIZE + self.SQUARE_SIZE // 3, self.BOARD_SIZE - 20))

    def print_game_log(self):
        if not self.log_printed:
            print("\nGame Log:")
            current_board = chess.Board()
            formatted_log = []

            for i in range(0, len(self.move_log), 2):
                try:
                    white_move = self.move_log[i]
                    if '.' in white_move:
                        white_move = white_move.split('. ')[1]

                    white_move_obj = chess.Move.from_uci(white_move)
                    white_san = current_board.san(white_move_obj)
                    current_board.push(white_move_obj)

                    if i + 1 < len(self.move_log):
                        black_move = self.move_log[i + 1]
                        black_move_obj = chess.Move.from_uci(black_move)
                        black_san = current_board.san(black_move_obj)
                        current_board.push(black_move_obj)
                    else:
                        black_san = ""

                    move_number = i // 2 + 1
                    formatted_log.append(f"{move_number}. {white_san} {black_san}")

                except Exception as e:
                    print(f"Error formatting move: {e}")
                    continue

            for line in formatted_log:
                print(line)

            self.log_printed = True

    def game_over(self):
        self.game_running = False
        self.print_game_log()

        if self.engine.board.is_checkmate():
            winner = "White" if not self.engine.board.turn else "Black"
            result_text = f"Checkmate! {winner} wins!"
        elif self.engine.board.is_stalemate():
            result_text = "Game Over - Stalemate!"
        elif self.engine.board.is_insufficient_material():
            result_text = "Game Over - Insufficient Material!"
        elif self.engine.board.is_fifty_moves():
            result_text = "Game Over - Fifty Move Rule!"
        elif self.engine.board.is_repetition():
            result_text = "Game Over - Threefold Repetition!"
        else:
            result_text = "Game Over!"

        overlay = pygame.Surface((self.BOARD_SIZE, self.BOARD_SIZE))
        overlay.set_alpha(128)
        overlay.fill((0, 0, 0))
        self.screen.blit(overlay, (0, 0))

        font = pygame.font.Font(None, 64)
        text = font.render(result_text, True, (255, 0, 0))
        text_rect = text.get_rect(center=(self.BOARD_SIZE // 2, self.BOARD_SIZE // 2))
        self.screen.blit(text, text_rect)

        button_rect = pygame.Rect(
            self.BOARD_SIZE // 2 - 60,
            self.BOARD_SIZE // 2 + 40,
            120,
            40
        )
        pygame.draw.rect(self.screen, (0, 255, 0), button_rect)
        button_text = self.font.render("Play Again", True, (0, 0, 0))
        button_text_rect = button_text.get_rect(center=button_rect.center)
        self.screen.blit(button_text, button_text_rect)

        pygame.display.flip()

    def run(self):
        clock = pygame.time.Clock()
        running = True

        if not hasattr(self.engine, 'board'):
            print("Creating board attribute on engine in run method")
            self.engine.board = chess.Board()

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if not self.game_running:
                        mouse_pos = pygame.mouse.get_pos()
                        button_rect = pygame.Rect(
                            self.BOARD_SIZE // 2 - 60,
                            self.BOARD_SIZE // 2 + 40,
                            120,
                            40
                        )
                        if button_rect.collidepoint(mouse_pos):
                            if hasattr(self.engine, 'reset_game'):
                                self.engine.reset_game()
                            else:
                                self.engine.board = chess.Board()

                            self.game_running = True
                            self.is_player_turn = True
                            self.selected_square = None
                            self.highlighted_square = None
                            self.last_move = None
                            self.captured_pieces = {'white': [], 'black': []}
                            self.move_log = []
                            self.log_printed = False
                            continue

                    self.handle_click(event.pos)

            self.draw_board()
            clock.tick(60)

        pygame.quit()


if __name__ == "__main__":
    gui = ChessGUI()
    gui.run()
