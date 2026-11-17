"""30 prompts per model, picked from each publisher's stated strengths. Reconstructed first prompt of each list = the earlier ad-hoc prompt."""
FALCON = [
    "Why does the sky turn red at sunset?",
    "What is the capital of France?", "How many legs does a spider have?", "Who wrote Romeo and Juliet?",
    "What is the largest planet in our solar system?", "What gas do plants take in from the air?",
    "What is the boiling point of water in Celsius?", "Name the four seasons.", "What language is spoken in Brazil?",
    "Write one sentence about the moon.", "Give me two tips for a good night's sleep.",
    "Reply with only the word yes.", "List three fruits, separated by commas.",
    "Write a haiku about rain.", "Answer in exactly five words: what is a dog?",
    "Say hello in French.", "Write a greeting in all capital letters.",
    "Rewrite more politely: Give me the report now.", "Make this shorter: The meeting that we had yesterday was very long and boring.",
    "Fix the grammar: She go to school yesterday.", "Rewrite in the past tense: I eat an apple.",
    "Translate to plural: one cat.", "What is 12 plus 15?", "What is 9 times 7?",
    "If I have 3 apples and eat 1, how many are left?", "Which is bigger, 0.5 or 0.25?",
    "What comes next: 2, 4, 6, 8?", "Is a whale a fish or a mammal?",
    "Give a one-sentence definition of gravity.", "Who are you?",
]
MONAD = [  # templated prompt (incl. ~23 template tokens) must be <=28 tokens, so questions are very short
    "Who are you?",
    "Capital of France?", "Capital of Japan?", "Who wrote Hamlet?", "Largest planet?", "Symbol for gold?",
    "What is gravity?", "What is DNA?", "Who painted Guernica?", "Longest river?",
    "What is 7 plus 8?", "What is 9 times 6?", "Half of 50?", "100 minus 37?", "Next: 2, 4, 6, ?",
    "Opposite of hot?", "Plural of mouse?", "Past tense of go?", "Synonym for big?", "Fix: she go home.",
    "Shorten: a very big house.", "Rewrite politely: Give it.", "Extract the year: Built in 1932.",
    "Name three colors.", "Name a mammal.", "Is a whale a fish?", "Define sun.", "Hello in French?",
    "Write a haiku.", "Write one line about rain.",
]
