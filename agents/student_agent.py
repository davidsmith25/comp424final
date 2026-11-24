"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def evaluate(self, board, player, opponent):
        owners, sizes = top_view(board)
        score = 0

        for line in LINES[WIN_LENGTH]:
            player_pieces = 0
            opponent_pieces = 0
            has_obstacle = False

            for (r,c) in line:
                if owners[r,c] == OBSTACLE:
                    has_obstacle = True
                    break
                elif owners[r,c] == player:
                    player_pieces += 1
                elif owners[r,c] == opponent:
                    opponent_pieces += 1

            if has_obstacle:
                continue

            if player_pieces > 0 and opponent_pieces == 0:
                if player_pieces == 1:
                    score += 1
                elif player_pieces == 2:
                    score += 10
                elif player_pieces == 3:
                    score += 100

            elif opponent_pieces > 0 and player_pieces == 0:
                if opponent_pieces == 1:
                    score -= 1
                elif opponent_pieces == 2:
                    score -= 15
                elif opponent_pieces == 3:
                    score -= 120

        return score
            

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.

        margin = 0.2
        moves = get_valid_moves(board, reserves, player)
        best_move = None
        best_score = float('-inf')

        for move in moves:
            if (time.perf_counter() - start) >= STEP_TIME_LIMIT - margin:
                break

            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)

            winner = check_winner(next_board, player)
            if winner == player:
                return move
            if winner == opponent:
                continue

            score = self.evaluate(next_board, player, opponent)
            if score > best_score:
                best_score = score
                best_move = move

        if best_move is None:
            return moves[0]
        return best_move
