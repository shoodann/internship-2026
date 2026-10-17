"""Define deterministic reasoning tasks separately from experiment runners so the evaluation set can grow without changing execution logic."""

TASKS = [
    {"id": "workshop-001", "prompt": "A workshop completed 3/8 of an order in the morning. In the afternoon it completed 45 more items, after which 3/4 of the entire order was complete. How many items are in the full order?", "answer": "120"},
    {"id": "discount-001", "prompt": "A jacket is discounted by 25 percent. Then 6 dollars shipping is added, making the total 42 dollars. What was the original jacket price?", "answer": "48"},
    {"id": "crt-001", "prompt": "Find the smallest positive integer n that is divisible by 9, leaves remainder 2 when divided by 5, and leaves remainder 3 when divided by 7.", "answer": "297"},
    {"id": "rate-001", "prompt": "Pipe A fills a tank in 6 hours and pipe B fills it in 4 hours. Starting empty, how many hours do they need together to fill the tank? Give the answer as a decimal.", "answer": "2.4"},
    {"id": "fraction-001", "prompt": "A tank is 2/5 full. After adding 42 liters it is 3/4 full. What is the tank's total capacity in liters?", "answer": "120"},
    {"id": "production-001", "prompt": "A machine produces 18 parts every 12 minutes. During a 3 hour 20 minute shift it stops for 20 minutes of maintenance. How many parts does it produce?", "answer": "270"},
    {"id": "probability-001", "prompt": "A box contains 3 red and 5 blue balls. Two balls are drawn without replacement. What is the probability that both are red? Give a reduced fraction.", "answer": "3/28"},
    {"id": "algebra-001", "prompt": "Four years ago, Ada was twice Ben's age. In eight years, their ages will sum to 48. How old is Ada now?", "answer": "20"},
]
