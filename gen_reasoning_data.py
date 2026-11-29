"""
Generate a rich, verified synthetic English + <think>...</think> reasoning dataset
with TinyStories English replay mixing (~25%) for Cosmic v0.5 [1B] 15-minute cook.
Produces separate train & unseen val files.
"""
import os
import random

NAMES = [
    "Alice", "Bob", "Clara", "David", "Emma", "Frank", "Grace", "Henry",
    "Ivy", "Jack", "Kate", "Leo", "Mia", "Noah", "Olivia", "Paul",
    "Quinn", "Rose", "Sam", "Tina", "Uma", "Victor", "Wendy", "Zack",
]
ITEMS = [
    "apples", "books", "pencils", "marbles", "stickers", "cookies",
    "coins", "cards", "notebooks", "oranges", "bananas", "shells",
    "flowers", "candies", "blocks", "toy cars", "balloons", "tickets",
]
PLACES = [
    "the park", "school", "the library", "the market", "the garden",
    "the museum", "home", "the beach", "the bakery", "the bookstore",
]
ANIMALS = [
    ("dog", "barks", "four", "pet", "mammal"),
    ("cat", "meows", "four", "pet", "mammal"),
    ("bird", "chirps", "two", "flying animal", "bird"),
    ("fish", "swims silently", "zero", "water animal", "fish"),
    ("frog", "croaks", "four", "pond animal", "amphibian"),
    ("cow", "moos", "four", "farm animal", "mammal"),
    ("duck", "quacks", "two", "pond bird", "bird"),
    ("horse", "neighs", "four", "farm animal", "mammal"),
    ("owl", "hoots", "two", "night bird", "bird"),
    ("bee", "buzzes", "six", "insect", "insect"),
    ("spider", "spins webs", "eight", "arachnid", "arachnid"),
    ("whale", "sings underwater", "zero", "ocean giant", "mammal"),
]
SEASONS = [
    ("spring", "warm and rainy", "flowers bloom and trees grow green leaves"),
    ("summer", "hot and sunny", "days are long and people go swimming"),
    ("autumn", "cool and breezy", "leaves turn orange and fall from trees"),
    ("winter", "cold and snowy", "people wear warm coats and days are short"),
]
OPPOSITES = [
    ("hot", "cold"), ("big", "small"), ("fast", "slow"), ("happy", "sad"),
    ("light", "heavy"), ("bright", "dark"), ("tall", "short"), ("hard", "soft"),
    ("loud", "quiet"), ("clean", "dirty"), ("near", "far"), ("early", "late"),
    ("open", "closed"), ("full", "empty"), ("strong", "weak"), ("young", "old"),
    ("wet", "dry"), ("sweet", "sour"), ("smooth", "rough"), ("safe", "dangerous"),
]
FACTS = [
    ("Why is the sky blue during the day?",
     "Sunlight contains all colors of the rainbow. Blue light has shorter waves, so air molecules scatter blue light across the sky more than red light.",
     "The sky looks blue because air in Earth's atmosphere scatters short-wavelength blue sunlight in every direction."),
    ("Why do plants need sunlight?",
     "Plants use sunlight, water, and carbon dioxide to make their own food through a process called photosynthesis.",
     "Plants need sunlight to make food through photosynthesis so they can grow and stay healthy."),
    ("What happens when water freezes?",
     "Water freezes at 0 degrees Celsius or 32 degrees Fahrenheit. Its molecules slow down and lock into a solid crystal structure called ice.",
     "When water gets cold enough, it turns from a liquid into solid ice."),
    ("Why do we need sleep?",
     "During sleep, the brain organizes memories, repairs cells, and restores energy for the body.",
     "We need sleep so our brains and bodies can rest, heal, and recharge for the next day."),
    ("How does rain form?",
     "Heat from the sun turns water into vapor, which rises and cools into clouds. When water droplets in clouds get heavy, they fall as rain.",
     "Rain forms when water vapor rises, cools into clouds, and falls back to Earth as heavy water droplets."),
    ("Why does ice float on water?",
     "When water freezes into ice, its molecules spread out slightly, making ice less dense than liquid water. Less dense objects float.",
     "Ice floats because frozen water is less dense than liquid water."),
    ("What is gravity?",
     "Gravity is the natural pulling force between objects that have mass. Earth's gravity pulls everything toward its center.",
     "Gravity is the invisible force that pulls objects toward Earth and keeps planets orbiting the sun."),
    ("Why do we wear coats in winter?",
     "In winter, the air outside is cold. A warm coat traps body heat close to us so we do not get too cold.",
     "We wear coats in winter to trap our body heat and stay warm in the cold air."),
    ("What makes a rainbow appear?",
     "When sunlight shines through raindrops in the air, the drops bend and split the white light into separate colors.",
     "A rainbow appears when sunlight passes through raindrops and splits into bands of color."),
    ("How do airplanes stay in the air?",
     "Engines push the airplane forward so air flows fast over curved wings. The wing shape creates upward lift that balances gravity.",
     "Airplanes stay in the air because their engines move them forward and their curved wings create upward lift."),
]
CONVERSATIONS = [
    ("Hello! How are you today?",
     "The user is greeting me politely. I should respond warmly and offer to help.",
     "Hello! I am doing great today, thank you for asking. How can I help you?"),
    ("Hi, can you help me think through a problem?",
     "The user wants help solving a problem. I should welcome them and ask for the details.",
     "Of course! Tell me what problem you are working on, and we will figure it out step by step."),
    ("Tell me something encouraging.",
     "The user wants a positive, encouraging message in clear English.",
     "Every big project starts with one small step. Keep learning, stay curious, and be proud of the progress you make every day."),
    ("What does it mean to be a good friend?",
     "A good friend listens, helps in tough times, tells the truth kindly, and celebrates your success.",
     "Being a good friend means listening with care, being honest and kind, and supporting each other through both good and hard times."),
    ("Give me a quick tip for studying better.",
     "Good study habits include breaking work into small chunks, taking short breaks, and explaining ideas in your own words.",
     "Break your study topic into small parts, take short breaks, and try explaining what you learned out loud in your own words."),
]


def gen_arithmetic(rng: random.Random) -> str:
    kind = rng.randint(0, 4)
    name = rng.choice(NAMES)
    name2 = rng.choice([n for n in NAMES if n != name])
    item = rng.choice(ITEMS)
    place = rng.choice(PLACES)

    if kind == 0:  # Addition word problem
        a, b = rng.randint(2, 45), rng.randint(2, 45)
        ans = a + b
        return (
            f"User: {name} has {a} {item}. {name2} gives {name} {b} more {item} at {place}. How many {item} does {name} have now?\n"
            f"Assistant: <think>\n"
            f"{name} starts with {a} {item}.\n"
            f"Then {name} receives {b} more {item}, so we add {a} + {b}.\n"
            f"{a} + {b} = {ans}.\n"
            f"</think>\n"
            f"{name} has {ans} {item} now.\n\n"
        )
    elif kind == 1:  # Subtraction word problem
        b = rng.randint(2, 30)
        a = b + rng.randint(2, 45)
        ans = a - b
        return (
            f"User: {name} had {a} {item} and gave {b} of them to {name2}. How many {item} are left?\n"
            f"Assistant: <think>\n"
            f"{name} starts with {a} {item} and gives away {b}.\n"
            f"We subtract: {a} - {b} = {ans}.\n"
            f"</think>\n"
            f"{name} has {ans} {item} left.\n\n"
        )
    elif kind == 2:  # Multiplication
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        ans = a * b
        return (
            f"User: There are {a} boxes with {b} {item} in each box. How many {item} are there in total?\n"
            f"Assistant: <think>\n"
            f"Each of the {a} boxes holds {b} {item}.\n"
            f"Multiply the number of boxes by the items per box: {a} * {b} = {ans}.\n"
            f"</think>\n"
            f"There are {ans} {item} in total.\n\n"
        )
    elif kind == 3:  # Two-step math
        a = rng.randint(5, 25)
        b = rng.randint(3, 20)
        c = rng.randint(1, min(a + b - 1, 15))
        mid = a + b
        ans = mid - c
        return (
            f"User: {name} collected {a} {item} in the morning and {b} in the afternoon, then lost {c} on the way home. How many {item} remain?\n"
            f"Assistant: <think>\n"
            f"First, add the morning and afternoon amounts: {a} + {b} = {mid}.\n"
            f"Next, subtract the {c} lost {item}: {mid} - {c} = {ans}.\n"
            f"</think>\n"
            f"{name} has {ans} {item} remaining.\n\n"
        )
    else:  # Direct arithmetic
        op = rng.choice(["+", "-", "*"])
        if op == "+":
            a, b = rng.randint(3, 60), rng.randint(3, 60)
            ans = a + b
            step = f"Adding {a} and {b} gives {ans}."
        elif op == "-":
            b = rng.randint(2, 40)
            a = b + rng.randint(2, 50)
            ans = a - b
            step = f"Subtracting {b} from {a} gives {ans}."
        else:
            a, b = rng.randint(2, 12), rng.randint(2, 12)
            ans = a * b
            step = f"Multiplying {a} by {b} gives {ans}."
        return (
            f"User: What is {a} {op} {b}?\n"
            f"Assistant: <think>\n"
            f"Let's compute {a} {op} {b}. {step}\n"
            f"</think>\n"
            f"The answer is {ans}.\n\n"
        )


def gen_logic(rng: random.Random) -> str:
    kind = rng.randint(0, 3)
    if kind == 0:  # Transitive ordering
        a, b, c = rng.sample(NAMES, 3)
        adj, superl, opp_superl = rng.choice([
            ("taller", "tallest", "shortest"),
            ("faster", "fastest", "slowest"),
            ("older", "oldest", "youngest"),
            ("stronger", "strongest", "weakest"),
        ])
        ask_top = rng.choice([True, False])
        if ask_top:
            return (
                f"User: {a} is {adj} than {b}, and {b} is {adj} than {c}. Who is the {superl}?\n"
                f"Assistant: <think>\n"
                f"We know {a} > {b} and {b} > {c}.\n"
                f"Putting them in order gives {a}, then {b}, then {c}.\n"
                f"So {a} is the {superl}.\n"
                f"</think>\n"
                f"{a} is the {superl}.\n\n"
            )
        else:
            return (
                f"User: {a} is {adj} than {b}, and {b} is {adj} than {c}. Who is the {opp_superl}?\n"
                f"Assistant: <think>\n"
                f"From the clues, the order from most to least is {a}, {b}, {c}.\n"
                f"Therefore {c} is at the bottom and is the {opp_superl}.\n"
                f"</think>\n"
                f"{c} is the {opp_superl}.\n\n"
            )
    elif kind == 1:  # Number comparison
        x, y = rng.randint(1, 99), rng.randint(1, 99)
        while x == y:
            y = rng.randint(1, 99)
        bigger = max(x, y)
        smaller = min(x, y)
        return (
            f"User: Which number is bigger, {x} or {y}, and by how much?\n"
            f"Assistant: <think>\n"
            f"Compare {x} and {y}. {bigger} is greater than {smaller}.\n"
            f"The difference is {bigger} - {smaller} = {bigger - smaller}.\n"
            f"</think>\n"
            f"{bigger} is bigger than {smaller} by {bigger - smaller}.\n\n"
        )
    elif kind == 2:  # Opposites
        w1, w2 = rng.choice(OPPOSITES)
        if rng.random() < 0.5:
            w1, w2 = w2, w1
        return (
            f"User: What is the opposite of {w1}?\n"
            f"Assistant: <think>\n"
            f"The word '{w1}' describes one end of a pair. Its opposite word in English is '{w2}'.\n"
            f"</think>\n"
            f"The opposite of {w1} is {w2}.\n\n"
        )
    else:  # Animal reasoning
        an, sound, legs, desc, cls = rng.choice(ANIMALS)
        qtype = rng.randint(0, 1)
        if qtype == 0:
            return (
                f"User: How many legs does a {an} have, and what sound does it make?\n"
                f"Assistant: <think>\n"
                f"A {an} is a {desc} ({cls}). It has {legs} legs and it {sound}.\n"
                f"</think>\n"
                f"A {an} has {legs} legs and it {sound}.\n\n"
            )
        else:
            return (
                f"User: What kind of animal is a {an}?\n"
                f"Assistant: <think>\n"
                f"Let's recall the traits of a {an}. It is a {desc} classified as a {cls}, with {legs} legs.\n"
                f"</think>\n"
                f"A {an} is a {cls} and a well-known {desc}.\n\n"
            )


def gen_english_qa(rng: random.Random) -> str:
    kind = rng.randint(0, 2)
    if kind == 0:
        q, th, a = rng.choice(FACTS)
        return f"User: {q}\nAssistant: <think>\n{th}\n</think>\n{a}\n\n"
    elif kind == 1:
        s, weather, desc = rng.choice(SEASONS)
        return (
            f"User: What is the weather like in {s}?\n"
            f"Assistant: <think>\n"
            f"In {s}, the weather is usually {weather}, and {desc}.\n"
            f"</think>\n"
            f"In {s}, it is usually {weather}, and {desc}.\n\n"
        )
    else:
        q, th, a = rng.choice(CONVERSATIONS)
        return f"User: {q}\nAssistant: <think>\n{th}\n</think>\n{a}\n\n"


def gen_story_with_think(rng: random.Random) -> str:
    name = rng.choice(NAMES)
    item = rng.choice(ITEMS)
    place = rng.choice(PLACES)
    an, sound, _, _, _ = rng.choice(ANIMALS[:6])
    return (
        f"User: Write a very short story about {name} and a friendly {an}.\n"
        f"Assistant: <think>\n"
        f"I will write a short, cheerful English story with {name}, a friendly {an}, and some {item} at {place}.\n"
        f"</think>\n"
        f"One bright morning, {name} walked to {place} carrying a bag of {item}. "
        f"A friendly {an} came over and gently {sound}. {name} smiled, shared the afternoon playing together, "
        f"and went home feeling very happy.\n\n"
    )


def build_split(out_path: str, target_chars: int, seed: int, replay_text: str, replay_ratio: float = 0.25):
    rng = random.Random(seed)
    chunks = []
    cur = 0
    syn_target = int(target_chars * (1.0 - replay_ratio))
    while cur < syn_target:
        r = rng.random()
        if r < 0.40:
            ex = gen_arithmetic(rng)
        elif r < 0.70:
            ex = gen_logic(rng)
        elif r < 0.88:
            ex = gen_english_qa(rng)
        else:
            ex = gen_story_with_think(rng)
        chunks.append(ex)
        cur += len(ex)

    # Blend ~25% real English TinyStories replay (preventing narrow-template overfitting!)
    if replay_text:
        rep_target = int(target_chars * replay_ratio)
        stories = replay_text.split("<|endoftext|>")
        stories = [s.strip() for s in stories if 120 <= len(s.strip()) <= 1200]
        rep_cur = 0
        while rep_cur < rep_target and stories:
            st = rng.choice(stories)
            block = f"User: Tell me a short story.\nAssistant: <think>\nLet's tell a clear, enjoyable short story in natural English.\n</think>\n{st}\n\n"
            chunks.append(block)
            rep_cur += len(block)

    rng.shuffle(chunks)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("".join(chunks))
    total_sz = sum(len(c) for c in chunks)
    print(f"Wrote {out_path}: {len(chunks)} examples, {total_sz/1e6:.2f}M chars")


if __name__ == "__main__":
    ts_train = ""
    ts_val = ""
    if os.path.exists("../data/tinystories_train_40m.txt"):
        with open("../data/tinystories_train_40m.txt", "r", encoding="utf-8", errors="ignore") as f:
            ts_train = f.read(6_000_000)
    if os.path.exists("../data/tinystories_val_2m.txt"):
        with open("../data/tinystories_val_2m.txt", "r", encoding="utf-8", errors="ignore") as f:
            ts_val = f.read(1_000_000)

    build_split("../data/cosmic_reasoning_train.txt", target_chars=8_000_000, seed=2026, replay_text=ts_train, replay_ratio=0.25)
    build_split("../data/cosmic_reasoning_val.txt",   target_chars=600_000,   seed=9999, replay_text=ts_val,   replay_ratio=0.25)
