import unittest

import chess

from decoder import decode_action, encode_move


class DecoderTest(unittest.TestCase):
    def assert_round_trip(self, fen, uci):
        board = chess.Board(fen)
        decoded = decode_action(encode_move(uci), board)
        self.assertEqual(decoded, uci)
        self.assertIn(chess.Move.from_uci(decoded), board.legal_moves)

    def test_every_opening_move_round_trips(self):
        board = chess.Board()
        for move in board.legal_moves:
            self.assert_round_trip(board.fen(), move.uci())

    def test_white_promotion(self):
        self.assert_round_trip("8/4P3/8/8/8/k7/8/7K w - - 0 1", "e7e8q")

    def test_black_promotion(self):
        self.assert_round_trip("7k/8/K7/8/8/8/4p3/8 b - - 0 1", "e2e1q")

    def test_capture_promotion(self):
        self.assert_round_trip("3r4/4P3/8/8/8/k7/8/7K w - - 0 1", "e7d8q")

    def test_other_pieces_do_not_promote(self):
        self.assert_round_trip("8/4R3/8/8/8/k7/8/7K w - - 0 1", "e7e8")

    def test_board_is_optional(self):
        self.assertEqual(decode_action(encode_move("e2e4")), "e2e4")


if __name__ == "__main__":
    unittest.main()
