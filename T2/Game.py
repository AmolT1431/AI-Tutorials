import math

def print_board(board):
    for row in board:
        print("|".join(row))
    print()

def check_winner(board):
    lines = (
        board +
        [list(col) for col in zip(*board)] +
        [[board[i][i] for i in range(3)]] +
        [[board[i][2 - i] for i in range(3)]]
    )
    for line in lines:
        if line.count(line[0]) == 3 and line[0] != " ":
            return line[0]
    if all(cell != " " for row in board for cell in row):
        return "Draw"
    return None

def minimax(board, is_maximizing, ai, human):
    winner = check_winner(board)
    if winner == ai:
        return 1
    elif winner == human:
        return -1
    elif winner == "Draw":
        return 0

    if is_maximizing:
        best_score = -math.inf
        for i in range(3):
            for j in range(3):
                if board[i][j] == " ":
                    board[i][j] = ai
                    score = minimax(board, False, ai, human)
                    board[i][j] = " "
                    best_score = max(best_score, score)
        return best_score
    else:
        best_score = math.inf
        for i in range(3):
            for j in range(3):
                if board[i][j] == " ":
                    board[i][j] = human
                    score = minimax(board, True, ai, human)
                    board[i][j] = " "
                    best_score = min(best_score, score)
        return best_score

def best_move(board, ai, human):
    best_score = -math.inf
    move = None
    for i in range(3):
        for j in range(3):
            if board[i][j] == " ":
                board[i][j] = ai
                score = minimax(board, False, ai, human)
                board[i][j] = " "
                if score > best_score:
                    best_score = score
                    move = (i, j)
    return move

def play_game():
    board = [[" " for _ in range(3)] for _ in range(3)]
    human = input("Do you want to be X (AI goes second) or O (AI goes first)? ").upper()
    while human not in ['X', 'O']:
        human = input("Please choose 'X' or 'O': ").upper()

    ai = "O" if human == "X" else "X"
    current_turn = "X"  # X always starts first in Tic-Tac-Toe

    print_board(board)

    while True:
        if current_turn == human:
            try:
                i, j = map(int, input("Enter your move as 'row col' (0-2 0-2): ").split())
                if i not in range(3) or j not in range(3):
                    print("Invalid indices, please enter values from 0 to 2.")
                    continue
                if board[i][j] != " ":
                    print("That spot is already taken! Try again.")
                    continue
                board[i][j] = human
            except Exception:
                print("Invalid input format. Enter two numbers separated by space.")
                continue
        else:
            print(f"AI ({ai}) is making a move...")
            move = best_move(board, ai, human)
            if move:
                board[move[0]][move[1]] = ai
            else:
                # No moves left
                pass

        print_board(board)

        winner = check_winner(board)
        if winner:
            if winner == "Draw":
                print("It's a draw!")
            else:
                print(f"{winner} wins!")
            break

        # Switch turn
        current_turn = ai if current_turn == human else human

# Run the game
play_game()
