"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time


#search settings
MAX_DEPTH = 4          # deepest search we try (1 = only our move, 2 = includes their reply, 3 = also includes our next move)
TIME_MARGIN = 0.2      # stops at 1.8s to not cut it too close
IMMEDIATE_WIN = 5000   # side to move can complete a line next move. almost a win but our threat check is approximate
WIN_SCORE = 100000     # score of a won position; much bigger than anything evaluate() returns

class SearchTimeout(Exception):
    """Stops search when out of time"""
    pass


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def evaluate(self, board, player, opponent, reserves, our_turn):
        owners, sizes = top_view(board)
        owners = owners.tolist()
        sizes = sizes.tolist()
        stacks = board.tolist()
        score = 0

        player_threats = 0
        opponent_threats = 0
    
        player_gaps = []
        opponent_gaps = []

        for line in LINES[WIN_LENGTH]:
            player_pieces = 0
            opponent_pieces = 0
            has_obstacle = False
            player_large = 0
            opponent_large = 0
            player_max = -1
            opponent_max = -1

            for (r,c) in line:
                owner = owners[r][c]
                size = sizes[r][c]
                if owner == OBSTACLE:
                    has_obstacle = True
                    break
                elif owner == player:
                    player_pieces += 1
                    if size == LARGE:
                        player_large += 1
                    if size > player_max:
                        player_max = size
                elif owner == opponent:
                    opponent_pieces += 1
                    if size == LARGE:
                        opponent_large += 1
                    if size > opponent_max:
                        opponent_max = size

            if has_obstacle:
                continue

            if player_pieces > 0 and opponent_pieces == 0:
                if player_pieces == WIN_LENGTH - 1:
                    player_threats += 1
                    player_gaps.append(-1)  
                if player_pieces == 1:
                    score += 1
                elif player_pieces == 2:
                    score += 10
                elif player_pieces == 3:
                    score += 100
                score += 5 * player_large * player_pieces

            elif opponent_pieces > 0 and player_pieces == 0:
                if opponent_pieces == WIN_LENGTH - 1:
                    opponent_threats += 1
                    opponent_gaps.append(-1)
                if opponent_pieces == 1:
                    score -= 1
                elif opponent_pieces == 2:
                    score -= 15
                elif opponent_pieces == 3:
                    score -= 120
                score -= 5 * opponent_large * opponent_pieces

            elif player_pieces == WIN_LENGTH - 1 and opponent_pieces == 1 and opponent_max < LARGE:
                player_threats += 1
                player_gaps.append(opponent_max)
                score += 40 + 5 * player_large

            elif opponent_pieces == WIN_LENGTH - 1 and player_pieces == 1 and player_max < LARGE:
                opponent_threats += 1
                opponent_gaps.append(player_max)
                score -= 50 + 5 * opponent_large

        
        if our_turn:
            biggest = self.biggest_piece(player, reserves, owners, sizes)
            if any(gap < biggest for gap in player_gaps):
                score += IMMEDIATE_WIN
        else:
            biggest = self.biggest_piece(opponent, reserves, owners, sizes)
            if any(gap < biggest for gap in opponent_gaps):
                score -= IMMEDIATE_WIN

        if player_threats >= 2:
                score += 180 * (player_threats - 1)
        if opponent_threats >= 2:
                score -= 200 * (opponent_threats - 1)

        size_values = (1,3,7)
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                owner = owners[r][c]
                if owner == EMPTY or owner == OBSTACLE:
                    continue
                if owner == player:
                    score += size_values[sizes[r][c]]
                else:
                    score -= size_values[sizes[r][c]]

                stack = stacks[r][c]
                under = EMPTY
                if sizes[r][c] == LARGE and stack[MEDIUM] != EMPTY:
                    under = stack[MEDIUM]
                elif sizes[r][c] >= MEDIUM and stack[SMALL] != EMPTY:
                    under = stack[SMALL]

                if under != EMPTY:
                    if owner == player and under == opponent:
                        score -= 4
                    elif owner == opponent and under == player:
                        score += 4
                    elif owner == player and under == player:
                        score -= 6
                    elif owner == opponent and under == opponent:
                        score += 6

        reserve_values = (0,1,2)
        for size in (SMALL, MEDIUM, LARGE):
            score += reserve_values[size] * (int(reserves[player][size]) - int(reserves[opponent][size]))
        
        return score


    def biggest_piece(self, who, reserves, owners, sizes):
        biggest = -1
        for size in (LARGE, MEDIUM, SMALL):
            if reserves[who][size] > 0:
                biggest = size
                break
        if ALLOW_MOVES:
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    if owners[r][c] == who and sizes[r][c] > biggest:
                        biggest = sizes[r][c]
        return biggest
    
    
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
    
        self.deadline = start + STEP_TIME_LIMIT - TIME_MARGIN

        moves = get_valid_moves(board, reserves, player)
        best_move = moves[0] 
        self.best_moves = {}      # transposition table: position -> best move found there (this turn only)
        self.last_depth = 0

        for depth in range(1, MAX_DEPTH + 1):
            try:
                move, score = self.search_root(board, reserves, moves, depth, player, opponent)
            except SearchTimeout:
                break                # out of time: keep the answer of the last finished depth
  
            best_move = move
            self.last_depth = depth
  
            if score >= WIN_SCORE:   # forced win, done
                break
              
            #alpha beta prunes more when the best move is first, so move that move to the front
            moves.remove(move)
            moves.insert(0, move)
          
        return best_move

  
    def search_root(self, board, reserves, moves, depth, player, opponent):
        """Try each of our moves, score it with minimax, and return (best move, its score)."""
        alpha = float('-inf')
        beta = float('inf')
        best_move = moves[0]
        best_score = float('-inf')

        for move in moves:
            # Plays it on a copy to not mess up the real board
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, player, move)

            # After our move it is the opponent's turn: a min level
            score = self.minimax(next_board, next_reserves, depth - 1, alpha, beta, False, player, opponent)

            if score > best_score:
                best_score = score
                best_move = move
            alpha = max(alpha, best_score)

        return best_move, best_score


    def order_moves(self, board, moves, mover):
        """Sort moves so the most promising come first: alpha-beta then prunes more. Doesn't change the minimax value, just how fast we find it."""
        owners, sizes = top_view(board)
        owners = owners.tolist()

        def priority(move):
            r, c = move.dest
            score = move.size                      # bigger pieces first (they can't be gobbled back as easily)
            if owners[r][c] != EMPTY and owners[r][c] != mover:
                score += 10                        # gobbling an opponent piece first
            return score

        moves.sort(key=priority, reverse=True)
        return moves    


    def minimax(self, board, reserves, depth, alpha, beta, our_turn, player, opponent):
        """Return the minimax value of this position, always from our point of view.
        board, reserves - the position right after the last move.
        depth           - how many more moves to look ahead.
        alpha           - the best score we (the maximizer) can already guarantee.
        beta            - the best score the opponent (the minimizer) can already guarantee.
        our_turn      - True if it is our turn to move, False if it is the opponent's.
        """
        # Stops if we're out of time
        if time.perf_counter() > self.deadline:
            raise SearchTimeout()

        # Checks if the last mover's opponent can win first (uncovering rule), then checks if the last move wins 
        last_mover = opponent if our_turn else player
        winner = check_winner(board, last_mover)
        if winner == player:
            return WIN_SCORE + depth       # + depth: a win found sooner (more depth left) scores higher
        if winner == opponent:
            return -WIN_SCORE - depth      # a loss found sooner scores lower

        # Reached the bottom of the search, so score the board with our heuristic
        if depth == 0:
            return self.evaluate(board, player, opponent, reserves, our_turn)

        # Otherwise look one move deeper
        mover = player if our_turn else opponent
        moves = get_valid_moves(board, reserves, mover)
        moves = self.order_moves(board, moves, mover)
        if not moves:
            # A player with no legal move loses (uncommon)
            return -WIN_SCORE if our_turn else WIN_SCORE
        
        # Transposition table: if we searched this exact position before (at a smaller depth, or reached by another move order), first try the best move we've found
        key = (board.tobytes(), reserves.tobytes(), mover)
        remembered = self.best_moves.get(key)
        if remembered is not None and remembered in moves:
            moves.remove(remembered)
            moves.insert(0, remembered)
        best_move = moves[0]

        if our_turn:
            # Pick the move with the HIGHEST score
            best = float('-inf')
            for move in moves:
                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves, mover, move)
                score = self.minimax(next_board, next_reserves, depth - 1, alpha, beta, False, player, opponent)
                if score > best:
                    best = score
                    best_move = move
                alpha = max(alpha, best)
                if alpha >= beta:
                    break # beta cut-off: will never reach this position
            self.best_moves[key] = best_move
            return best
        else:
            # Opponent's turn, minimizes, so they pick the LOWEST scoring move for us
            best = float('inf')
            for move in moves:
                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves, mover, move)
                score = self.minimax(next_board, next_reserves, depth - 1, alpha, beta, True, player, opponent)
                if score < best:
                    best = score
                    best_move = move
                beta = min(beta, best)
                if alpha >= beta:
                    break # alpha cut-off: better option elsewhere
            self.best_moves[key] = best_move
            return best
