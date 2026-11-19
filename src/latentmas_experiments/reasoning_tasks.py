"""Define deterministic reasoning tasks separately from experiment runners.

The hard suite uses newly written problems inspired by MATH and BIG-Bench Hard
task families. They are not copied benchmark items, which reduces direct answer
contamination while preserving multi-step algebra, probability, number theory,
geometry, and arithmetic structure.
"""

TASKS = [
    {"id": "workshop-001", "prompt": "A workshop completed 3/8 of an order in the morning. In the afternoon it completed 45 more items, after which 3/4 of the entire order was complete. How many items are in the full order?", "answer": "120"},
    {"id": "discount-001", "prompt": "A jacket is discounted by 25 percent. Then 6 dollars shipping is added, making the total 42 dollars. What was the original jacket price?", "answer": "48"},
    {"id": "crt-001", "prompt": "Find the smallest positive integer n that is divisible by 9, leaves remainder 2 when divided by 5, and leaves remainder 3 when divided by 7.", "answer": "297"},
    {"id": "rate-001", "prompt": "Pipe A fills a tank in 6 hours and pipe B fills it in 4 hours. Starting empty, how many hours do they need together to fill the tank? Give the answer as a decimal.", "answer": "2.4"},
    {"id": "fraction-001", "prompt": "A tank is 2/5 full. After adding 42 liters it is 3/4 full. What is the tank's total capacity in liters?", "answer": "120"},
    {"id": "production-001", "prompt": "A machine produces 18 parts every 12 minutes. During a 3 hour 20 minute shift it stops for 20 minutes of maintenance. How many parts does it produce?", "answer": "270"},
    {"id": "probability-001", "prompt": "A box contains 3 red and 5 blue balls. Two balls are drawn without replacement. What is the probability that both are red? Give a reduced fraction.", "answer": "3/28"},
    {"id": "algebra-001", "prompt": "Four years ago, Ada was twice Ben's age. In eight years, their ages will sum to 48. How old is Ada now?", "answer": "20"},
    {"id": "hard-crt-001", "category": "number_theory", "difficulty": "hard", "prompt": "Find the smallest positive integer n such that n leaves remainder 4 when divided by 7, remainder 5 when divided by 9, and remainder 6 when divided by 11.", "answer": "347"},
    {"id": "hard-rectangle-001", "category": "algebra_geometry", "difficulty": "hard", "prompt": "A rectangle has perimeter 94 and diagonal length 37. What is its area?", "answer": "420"},
    {"id": "hard-probability-001", "category": "probability", "difficulty": "hard", "prompt": "An urn contains 5 red, 4 blue, and 3 green balls. Three balls are drawn uniformly without replacement. Given that at least one drawn ball is red, what is the probability that exactly two drawn balls are red? Give a reduced fraction.", "answer": "14/37"},
    {"id": "hard-counting-001", "category": "combinatorics", "difficulty": "hard", "prompt": "How many six-digit integers greater than 300000 can be formed from the digits 0 through 7 without repeating a digit and are divisible by 5?", "answer": "3240"},
    {"id": "hard-geometry-001", "category": "geometry", "difficulty": "hard", "prompt": "A triangle has side lengths 13, 14, and 15. Let O be its circumcenter and I its incenter. Find the exact value of OI squared as a reduced fraction.", "answer": "65/64"},
    {"id": "hard-recurrence-001", "category": "sequences", "difficulty": "hard", "prompt": "A sequence is defined by a_1 = 2, a_2 = 5, and a_n = 3a_(n-1) - 2a_(n-2) + 4 for n at least 3. Find a_10.", "answer": "3543"},
    {"id": "hard-rate-001", "category": "rates", "difficulty": "hard", "prompt": "Pipe A fills an empty tank in 4 hours, pipe B fills it in 6 hours, and a leak drains a full tank in 12 hours. Both pipes and the leak operate for 45 minutes. Then pipe B is turned off while pipe A and the leak continue. How many hours after the process began will the tank become full? Give the answer as a decimal.", "answer": "5.25"},
    {"id": "hard-polynomial-001", "category": "algebra", "difficulty": "hard", "prompt": "Let r, s, and t be the three roots of x^3 - 6x^2 + 9x - 1 = 0. Find r^4 + s^4 + t^4.", "answer": "186"},
    {"id": "hard-modular-001", "category": "number_theory", "difficulty": "hard", "prompt": "Find the remainder when 7^222 is divided by 1000.", "answer": "49"},
    {"id": "hard-divisors-001", "category": "number_theory", "difficulty": "hard", "prompt": "Find the smallest positive integer that is divisible by 12 and has exactly 18 positive divisors.", "answer": "180"},
]


HARD_TASK_IDS = [
    "hard-crt-001",
    "hard-rectangle-001",
    "hard-probability-001",
    "hard-counting-001",
    "hard-geometry-001",
    "hard-recurrence-001",
    "hard-rate-001",
    "hard-polynomial-001",
    "hard-modular-001",
    "hard-divisors-001",
]
