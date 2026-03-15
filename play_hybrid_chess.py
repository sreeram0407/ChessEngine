import os
import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description='Launch the Hybrid Chess Engine')
    parser.add_argument('--nn-weight', type=float, default=0.7,
                        help='Weight for neural network evaluation (0.0-1.0)')
    parser.add_argument('--nn-model', type=str, default='chess_nn_model.pth',
                        help='Path to neural network model file')
    parser.add_argument('--depth', type=int, default=5,
                        help='Maximum search depth (1-10)')
    parser.add_argument('--time-limit', type=float, default=5.0,
                        help='Time limit per move in seconds')
    parser.add_argument('--no-book', action='store_true',
                        help='Disable opening book')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode')
    args = parser.parse_args()

    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)

    try:
        from ChessMain import ChessGUI
        from HybridChessEngine import HybridChessEngine
    except ImportError as e:
        print(f"Error importing required modules: {e}")
        print("Please ensure all required files are in the correct location.")
        sys.exit(1)

    engine = HybridChessEngine(
        nn_model_path=args.nn_model,
        use_opening_book=not args.no_book,
        debug_mode=args.debug
    )
    if args.nn_weight is not None:
        engine.set_nn_weight(args.nn_weight)
    if args.depth is not None:
        engine.set_search_depth(args.depth)
    if args.time_limit is not None:
        engine.set_time_limit(args.time_limit)

    print("\n--- Hybrid Chess Engine Configuration ---")
    print(f"Neural network weight: {engine.nn_eval_weight:.2f}")
    print(f"Negamax weight: {engine.negamax_eval_weight:.2f}")
    print(f"Maximum search depth: {engine.MAX_DEPTH}")
    print(f"Time limit per move: {engine.time_limit:.1f}s")
    print(f"Opening book: {'Enabled' if not args.no_book else 'Disabled'}")
    print(f"Debug mode: {'Enabled' if args.debug else 'Disabled'}")
    print("----------------------------------------\n")

    try:
        gui = ChessGUI(engine=engine)
        gui.debug_enabled = args.debug
        gui.run()
    except Exception as e:
        print(f"Error running GUI: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
