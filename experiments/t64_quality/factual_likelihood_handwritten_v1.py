"""Hand-authored (CC0, this repository) simple English-language, geography and history MC items for factual_likelihood_v1.

Each entry: (question, correct answer, [distractors]). Language items are generated from curated lists.
"""
import random

PLURALS = [("mouse", "mice", ["mouses", "mices", "mouse"]), ("child", "children", ["childs", "childrens", "childes"]),
           ("foot", "feet", ["foots", "feets", "footes"]), ("tooth", "teeth", ["tooths", "teeths", "toothes"]),
           ("goose", "geese", ["gooses", "geeses", "goosen"]), ("man", "men", ["mans", "mens", "manes"]),
           ("woman", "women", ["womans", "womens", "womanes"]), ("leaf", "leaves", ["leafs", "leafes", "leavs"]),
           ("knife", "knives", ["knifes", "knifs", "knifves"]), ("wolf", "wolves", ["wolfs", "wolfes", "wolvs"]),
           ("city", "cities", ["citys", "cityes", "citis"]), ("box", "boxes", ["boxs", "boxen", "boxies"]),
           ("sheep", "sheep", ["sheeps", "sheepes", "shapes"]), ("fish", "fish", ["fishs", "fishes'", "fishen"]),
           ("baby", "babies", ["babys", "babyes", "babis"]), ("potato", "potatoes", ["potatos", "potatoe", "potatoz"]),
           ("life", "lives", ["lifes", "lifves", "livs"]), ("bus", "buses", ["buss", "busen", "busies"]),
           ("deer", "deer", ["deers", "deeres", "deern"]), ("tomato", "tomatoes", ["tomatos", "tomatoe", "tomatoz"])]
PAST = [("go", "went", ["goed", "gone", "goes"]), ("eat", "ate", ["eated", "eaten", "eats"]), ("see", "saw", ["seed", "seen", "sees"]),
        ("take", "took", ["taked", "taken", "takes"]), ("run", "ran", ["runned", "run", "runs"]), ("buy", "bought", ["buyed", "boughten", "buys"]),
        ("swim", "swam", ["swimmed", "swum", "swims"]), ("write", "wrote", ["writed", "written", "writes"]), ("give", "gave", ["gived", "given", "gives"]),
        ("sing", "sang", ["singed", "sung", "sings"]), ("break", "broke", ["breaked", "broken", "breaks"]), ("catch", "caught", ["catched", "cought", "catches"]),
        ("teach", "taught", ["teached", "tought", "teaches"]), ("think", "thought", ["thinked", "thaught", "thinks"]), ("bring", "brought", ["bringed", "braught", "brings"]),
        ("sleep", "slept", ["sleeped", "slepted", "sleeps"]), ("find", "found", ["finded", "fund", "finds"]), ("drive", "drove", ["drived", "driven", "drives"]),
        ("begin", "began", ["beginned", "begun", "begins"]), ("draw", "drew", ["drawed", "drawn", "draws"])]
ANTONYMS = [("hot", "cold"), ("big", "small"), ("fast", "slow"), ("happy", "sad"), ("up", "down"), ("day", "night"), ("open", "closed"),
            ("empty", "full"), ("early", "late"), ("hard", "soft"), ("light", "dark"), ("old", "young"), ("rich", "poor"), ("wet", "dry"),
            ("clean", "dirty"), ("strong", "weak"), ("tall", "short"), ("true", "false"), ("brave", "cowardly"), ("generous", "stingy"),
            ("ancient", "modern"), ("victory", "defeat"), ("expand", "shrink"), ("arrive", "depart"), ("rough", "smooth")]
SYNONYMS = [("big", "large"), ("small", "tiny"), ("happy", "glad"), ("begin", "start"), ("quick", "fast"), ("smart", "clever"), ("angry", "mad"),
            ("end", "finish"), ("rich", "wealthy"), ("scared", "afraid"), ("buy", "purchase"), ("difficult", "hard"), ("silent", "quiet"),
            ("tired", "weary"), ("brave", "courageous"), ("huge", "enormous"), ("pretty", "beautiful"), ("assist", "help"), ("shout", "yell"), ("choose", "select")]
SPELL = [("receive", ["recieve", "receeve", "receve"]), ("believe", ["beleive", "belive", "beleeve"]), ("necessary", ["neccessary", "necesary", "neccesary"]),
         ("separate", ["seperate", "separete", "seperete"]), ("definitely", ["definately", "definitly", "defanitely"]), ("friend", ["freind", "frend", "firend"]),
         ("island", ["iland", "islnad", "ilsand"]), ("because", ["becuase", "becouse", "becasue"]), ("beautiful", ["beutiful", "beatiful", "beautifull"]),
         ("calendar", ["calender", "calandar", "calendur"]), ("embarrass", ["embarass", "embaress", "embarras"]), ("occurred", ["occured", "ocurred", "occurd"]),
         ("tomorrow", ["tommorow", "tomorow", "tommorrow"]), ("library", ["libary", "liberry", "libraryy"]), ("Wednesday", ["Wensday", "Wednsday", "Wedensday"])]


def language_items(seed=1996):
    rng = random.Random(seed)
    out = []
    for w, c, d in PLURALS:
        out.append((f"What is the plural of '{w}'?", c, d))
    for w, c, d in PAST:
        out.append((f"What is the past tense of the verb '{w}'?", c, d))
    for i, (a, b) in enumerate(ANTONYMS):
        pool = [y for x, y in ANTONYMS if y != b and x != a]
        out.append((f"What is the opposite of '{a}'?", b, rng.sample(pool, 3)))
    for a, b in SYNONYMS:
        pool = [y for x, y in SYNONYMS if y != b and x != a]
        out.append((f"Which word means about the same as '{a}'?", b, rng.sample(pool, 3)))
    for c, d in SPELL:
        out.append(("Which of these is spelled correctly?", c, d))
    return out


GEOGRAPHY = [
    ("What is the capital of France?", "Paris", ["Lyon", "Marseille", "Nice"]),
    ("What is the capital of Japan?", "Tokyo", ["Osaka", "Kyoto", "Nagoya"]),
    ("What is the capital of Italy?", "Rome", ["Milan", "Venice", "Naples"]),
    ("What is the capital of Canada?", "Ottawa", ["Toronto", "Vancouver", "Montreal"]),
    ("What is the capital of Australia?", "Canberra", ["Sydney", "Melbourne", "Perth"]),
    ("What is the capital of Egypt?", "Cairo", ["Alexandria", "Luxor", "Giza"]),
    ("What is the capital of Spain?", "Madrid", ["Barcelona", "Seville", "Valencia"]),
    ("What is the capital of Brazil?", "Brasilia", ["Rio de Janeiro", "Sao Paulo", "Salvador"]),
    ("What is the capital of Germany?", "Berlin", ["Munich", "Hamburg", "Frankfurt"]),
    ("What is the capital of Kenya?", "Nairobi", ["Mombasa", "Kisumu", "Nakuru"]),
    ("What is the capital of Russia?", "Moscow", ["Saint Petersburg", "Kazan", "Novosibirsk"]),
    ("What is the capital of Argentina?", "Buenos Aires", ["Cordoba", "Rosario", "Mendoza"]),
    ("Which is the largest ocean on Earth?", "the Pacific Ocean", ["the Atlantic Ocean", "the Indian Ocean", "the Arctic Ocean"]),
    ("Which is the smallest continent by land area?", "Australia", ["Europe", "Antarctica", "South America"]),
    ("Which continent is the Sahara Desert in?", "Africa", ["Asia", "South America", "Australia"]),
    ("Which river flows through Egypt?", "the Nile", ["the Amazon", "the Danube", "the Rhine"]),
    ("Which is the tallest mountain above sea level?", "Mount Everest", ["Mount Kilimanjaro", "Mont Blanc", "Mount Fuji"]),
    ("Which country has the largest population?", "India", ["Canada", "Brazil", "Australia"]),
    ("Which line of latitude divides the Earth into northern and southern hemispheres?", "the equator", ["the prime meridian", "the Tropic of Cancer", "the Arctic Circle"]),
    ("On which continent is Brazil?", "South America", ["Africa", "Europe", "Asia"]),
    ("Which sea lies between Europe and Africa?", "the Mediterranean Sea", ["the Baltic Sea", "the Red Sea", "the Caribbean Sea"]),
    ("Which is the longest river in South America?", "the Amazon", ["the Nile", "the Thames", "the Mississippi"]),
    ("Which country is shaped like a boot?", "Italy", ["Spain", "Greece", "Portugal"]),
    ("What is the name of the largest desert in Asia?", "the Gobi Desert", ["the Sahara", "the Mojave", "the Kalahari"]),
    ("Which U.S. state is made up of islands in the Pacific Ocean?", "Hawaii", ["Alaska", "Florida", "Maine"]),
    ("Which country is both a country and a continent?", "Australia", ["Greenland", "Iceland", "India"]),
    ("The Great Barrier Reef is located off the coast of which country?", "Australia", ["Mexico", "Japan", "Brazil"]),
    ("Which mountain range separates Europe from Asia in Russia?", "the Ural Mountains", ["the Alps", "the Andes", "the Rockies"]),
    ("Which country is home to the city of Cairo?", "Egypt", ["Morocco", "Turkey", "Iraq"]),
    ("What is the name of the large island south of India?", "Sri Lanka", ["Cuba", "Iceland", "Madagascar"]),
]
HISTORY = [
    ("Who was the first President of the United States?", "George Washington", ["Abraham Lincoln", "Thomas Jefferson", "John Adams"]),
    ("Which ancient civilization built the pyramids at Giza?", "the ancient Egyptians", ["the ancient Greeks", "the Romans", "the Vikings"]),
    ("In which year did the Titanic sink?", "1912", ["1815", "1945", "1999"]),
    ("Who wrote the Declaration of Independence?", "Thomas Jefferson", ["George Washington", "Benjamin Franklin", "Andrew Jackson"]),
    ("Which empire was ruled by Julius Caesar?", "the Roman Empire", ["the Ottoman Empire", "the British Empire", "the Persian Empire"]),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong", ["Buzz Aldrin", "Yuri Gagarin", "John Glenn"]),
    ("Which war was fought between the North and South in the United States?", "the American Civil War", ["the Revolutionary War", "World War I", "the Korean War"]),
    ("In which year did World War II end?", "1945", ["1918", "1939", "1963"]),
    ("Which explorer sailed across the Atlantic Ocean in 1492?", "Christopher Columbus", ["Marco Polo", "Ferdinand Magellan", "James Cook"]),
    ("Which wall fell in 1989, helping to end the division of Germany?", "the Berlin Wall", ["the Great Wall", "Hadrian's Wall", "the Western Wall"]),
    ("Who was the leader of Nazi Germany during World War II?", "Adolf Hitler", ["Otto von Bismarck", "Kaiser Wilhelm", "Joseph Stalin"]),
    ("Which ancient people built the Colosseum?", "the Romans", ["the Egyptians", "the Mayans", "the Persians"]),
    ("Which queen ruled Britain for 63 years in the 1800s and early 1900s?", "Queen Victoria", ["Queen Elizabeth I", "Queen Anne", "Queen Mary"]),
    ("Who led the Indian independence movement using nonviolent protest?", "Mahatma Gandhi", ["Winston Churchill", "Genghis Khan", "Napoleon"]),
    ("What was the name of the ship that carried the Pilgrims to America in 1620?", "the Mayflower", ["the Santa Maria", "the Titanic", "the Endeavour"]),
    ("Which country gave the Statue of Liberty to the United States?", "France", ["England", "Spain", "Germany"]),
    ("Who was the American president during the Civil War?", "Abraham Lincoln", ["Theodore Roosevelt", "Ulysses Grant", "James Madison"]),
    ("Which civilization developed in ancient Mesopotamia and invented cuneiform writing?", "the Sumerians", ["the Vikings", "the Aztecs", "the Romans"]),
    ("Which Chinese structure was built to protect against northern invaders?", "the Great Wall", ["the Forbidden City", "the Terracotta Army", "the Summer Palace"]),
    ("Which period of European history saw a revival of art and learning beginning in Italy?", "the Renaissance", ["the Ice Age", "the Bronze Age", "the Dark Ages"]),
    ("Who invented the printing press with movable type in Europe around 1440?", "Johannes Gutenberg", ["Isaac Newton", "Leonardo da Vinci", "Galileo"]),
    ("Which country did the Wright brothers come from?", "the United States", ["France", "Germany", "Canada"]),
    ("Who was the British Prime Minister for most of World War II?", "Winston Churchill", ["Neville Chamberlain", "Margaret Thatcher", "Tony Blair"]),
    ("Which ancient city-state was known for its warriors and strict training?", "Sparta", ["Athens", "Troy", "Carthage"]),
    ("Which French emperor was defeated at the Battle of Waterloo?", "Napoleon Bonaparte", ["Louis XIV", "Charlemagne", "Charles de Gaulle"]),
]
