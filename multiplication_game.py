#!/usr/bin/env python3
"""
Multiplication Quiz Game - Practice your times tables from 1x1 to 12x12!
"""

import random

def get_answer():
    """Get answer from user, handling various inputs."""
    while True:
        try:
            return int(input("Your answer: "))
        except ValueError:
            print("Please enter a number.")

def get_correct_answer():
    """Get the correct answer from user."""
    while True:
        try:
            return int(input("Correct answer: "))
        except ValueError:
            print("Please enter a number.")

def main():
    print("=" * 50)
    print("MULTIPLICATION QUIZ GAME")
    print("Practice your times tables from 1x1 to 12x12!")
    print("=" * 50)
    print()

    # Ask for number of questions
    while True:
        num_questions = input("How many questions do you want? (5-50): ")
        try:
            num_questions = int(num_questions)
            if 5 <= num_questions <= 50:
                break
            print("Please enter a number between 5 and 50.")
        except ValueError:
            print("Please enter a valid number.")

    score = 0
    correct_answers = []
    wrong_answers = []

    for i in range(num_questions):
        # Generate random multiplication problem (1-12)
        num1 = random.randint(1, 12)
        num2 = random.randint(1, 12)
        correct = num1 * num2

        print(f"\nQuestion {i + 1}/{num_questions}: What is {num1} x {num2} = ?")

        # Get user's answer
        user_answer = get_answer()

        if user_answer == correct:
            score += 1
            correct_answers.append((num1, num2, correct))
            print(f"Correct! {num1} x {num2} = {correct}")
        else:
            print(f"Wrong! {num1} x {num2} = {correct}")
            print(f"The correct answer was {correct}.")
            wrong_answers.append((num1, num2, correct, user_answer))

    # Display results
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Total questions: {num_questions}")
    print(f"Correct answers: {score}")
    print(f"Wrong answers: {num_questions - score}")
    print(f"Accuracy: {score/num_questions:.1%}")
    print("=" * 50)

    # Show incorrect answers
    if wrong_answers:
        print("\nReview these incorrect answers:")
        print("-" * 50)
        for num1, num2, correct, user_answer in wrong_answers:
            print(f"  {num1} x {num2} = {correct} (you said {user_answer})")
        print("-" * 50)

    print("\nKeep practicing!")

if __name__ == "__main__":
    main()
