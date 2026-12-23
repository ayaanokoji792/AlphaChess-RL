import chess

def decode_action(action_index, board=None):
    """
    Translates a neural network output index (0-4095) back into a chess move.

    An index only stores the from and to squares, so it can't say what a pawn
    promotes to. Pass the current board to get a legal move for promotions:
    the pawn always becomes a queen.
    """
    from_square = action_index // 64
    to_square = action_index % 64
    
    move_string = chess.square_name(from_square) + chess.square_name(to_square)
    
    if board is not None:
        piece = board.piece_at(from_square)
        is_pawn = piece is not None and piece.piece_type == chess.PAWN
        if is_pawn and chess.square_rank(to_square) in (0, 7):
            move_string += "q"
    
    return move_string

def encode_move(move_string):
    """
    The reverse operation: translates a move (like 'e2e4') into an index (0-4095).
    v.v.v important for training the model
    """
    from_square = chess.parse_square(move_string[:2])
    to_square = chess.parse_square(move_string[2:4])
    
    action_index = (from_square * 64) + to_square
    return action_index


if __name__ == "__main__":
    test_move = "e2e4"
    idx = encode_move(test_move)
    decoded = decode_action(idx)
    print(f"Original: {test_move} -> Encoded Index: {idx} -> Decoded: {decoded}")