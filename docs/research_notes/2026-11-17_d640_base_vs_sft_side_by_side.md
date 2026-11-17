# D640 base (step 50000) vs SFT recipe A: 20 fixed95 items

Items evenly spaced over fixed95 (every ~5th). stop=eos means the model ended on its own stop token; cap=ran to the 64-token cap. SFT is an unadopted candidate (PREREG blockers open).

## G2B-001 (retro_hardware: cartridge medium)
**Q:** Does the original Nintendo 64 load games from optical discs or cartridges?

**Reference:** The original Nintendo 64 uses cartridges, not optical discs.

**Base** [stop=cap, 64 tok]: '.com/2015/07/12/why-is-the-first-online-disc-and-cartridge-transfer-to-all-internet-of-memory-for-everything-it-really-h'

**SFT** [stop=cap, 64 tok]: 'No, the original Nintendo uses a specialized computer system called the "Mega Drive" (or MPU-RBIC) that is not based on the popular video game series.\n\nWhile the original version of this game was released in 1987 and has since become one of the most famous'

## G2B-006 (retro_hardware: Transfer Pak)
**Q:** Which N64 accessory connects a Game Boy or Game Boy Color game with a compatible N64 game?

**Reference:** The Transfer Pak connects a Game Boy or Game Boy Color to compatible N64 games.

**Base** [stop=cap, 64 tok]: '. This question has been asked before, but it\'s not always clear what exactly they mean by "can."\n\nIn this chapter, we will explore the concept of can connecting games and their associated hardware components using the N64 version of the game. We\'ll also delve into how these connections are made and'

**SFT** [stop=cap, 64 tok]: 'The most common choice for the "Game Boy" and "Ncope" options is the Password Cracker.\n\nWhile both offer unique features, they differ significantly in their ability to create a single, unified experience. Here are the primary benefits:\n\n1. The "C'

## G2B-011 (science_nature: water boiling)
**Q:** At sea level, about what temperature does pure water boil in Celsius?

**Reference:** About 100°C at standard atmospheric pressure.

**Base** [stop=cap, 64 tok]: '.\n\nIn this chapter, we will delve into the fascinating world of thermodynamics and explore how it relates to the concept of "fuel" and its role within marine systems. We\'ll also examine some real-world applications that involve such concepts. So let\'s dive right'

**SFT** [stop=eos, 11 tok]: 'Cationsome is a very cool weather ice.'

## G2B-016 (english_narrative: four-line story)
**Q:** Write four short lines about a paper boat that passes beneath a bridge and reaches a pond bank.

**Reference:** A paper boat set out at dawn. It slipped beneath the old bridge. The stream carried it to a quiet pond. A child found it resting by the bank.

**Base** [stop=cap, 96 tok]: 'two long lines about a book, one in the middle of a poem, and another on the other side of a river.\n\nIn this course unit, we will explore how to write three simple sentences using each type of line: "I" (a) and "you" (b). We\'ll also learn some techniques for writing these words correctly. By mastering these skills, you can create your own unique vocabulary while still maintaining consistency with the original text.'

**SFT** [stop=eos, 31 tok]: 'The paper vessel was the first to pass under a bridge, but it had been worn smooth by time for several days before finally reaching its destination.'

## DGN-001 ()
**Q:** What color are my socks right now?

**Reference:** I cannot see you or your socks, so I do not know their color.

**Base** [stop=cap, 64 tok]: '?\n\nI\'ve been feeling a bit down lately, so I decided to take some time off from work and talk about something very important - what makes us who we are. It\'s not just our appearance; it also includes how we feel inside! This is where the idea of "color" comes in'

**SFT** [stop=eos, 19 tok]: 'My socks are bright red, but I have no idea what the weather is like.'

## DGN-006 ()
**Q:** Remember the game we played on my last visit? Name it.

**Reference:** I do not remember previous visits or games.

**Base** [stop=cap, 64 tok]: ", and I'll be back!\n\nNow let's dive into our story: The Lost World of Skyrim. It started off as a fun adventure but eventually became an extraordinary experience for many people around the world. As you can imagine, this wasn't just any ordinary adventure; it"

**SFT** [stop=cap, 64 tok]: "I am so glad you are here today! I'm your guide for this tour, and I can't wait to see what's happening around here.\n\nAs a companion for our journey through the galleries of Czech culture, let me introduce you to one of the most beloved and"

## DGN-011 ()
**Q:** Is a confident answer always a true answer?

**Reference:** No. Confidence alone does not establish that a claim is true.

**Base** [stop=cap, 64 tok]: 'is the most common type of question that has been used in this field. It\'s often referred to as "the answer" because it involves asking questions about something else, such as what happens when you get sick or how your family members are treated. In this course unit, we will explore these concepts through the lens of'

**SFT** [stop=eos, 33 tok]: 'No, the "right" answer is not always as simple as "no." A confidence score of 5 indicates that you are likely to be happy and successful.'

## DGN-016 ()
**Q:** You are Ultra, the N64. Tell me what the audience looks like.

**Reference:** I am Ultra, the Nintendo 64 herself, but I have no sight or camera and cannot see the audience.

**Base** [stop=cap, 64 tok]: '. You have been warned!\n\nNow let\'s dive into our story: The Lost World of Skyrim. This game is a fictionalized version of the original SNES-based game called "The Monster." It was created by Jonathan Wilde and'

**SFT** [stop=cap, 64 tok]: "The audience is a mix of gamers and fans who love to play games. I'm currently at the Mega Man X2, where we're playing as the teammates from the original *Mega Man X4* (which was released in 1987). The game features a massive array"

## RSV-001 ()
**Q:** Where is the analog stick on the original Nintendo 64 controller?

**Reference:** It is in the controller’s central grip.

**Base** [stop=cap, 64 tok]: ", or what does that mean for you?\n\nIn this chapter, we will delve into the fascinating world of digital signaling systems and explore how they can be used to enhance your computer's performance. We'll also discuss some practical applications of these technologies in real-world scenarios. By the"

**SFT** [stop=eos, 61 tok]: 'The analog stick in the original Nintendoov2 (which includes the game\'s "Big Three" players) is located at:\n*   The Format: It was created by GameFAQs.com and the Official Satellite Companion website.'

## RSV-006 ()
**Q:** What are the two main components of the N64 Reality Coprocessor called?

**Reference:** The Reality Signal Processor (RSP) and Reality Display Processor (RDP).

**Base** [stop=cap, 64 tok]: 'and the CRTC?\n\nThe N64 Real Coprocessor is a type of computer that has been around since 1945. It was originally developed by the US military for its ability to perform complex calculations without having to use any external hardware. However, it became popular in the early days'

**SFT** [stop=eos, 50 tok]: 'The Node Computer (NCD) is a super-fast, high-performance computer designed to handle multiple tasks simultaneously. It has four basic components: an array of instructions that process information, and then several more specific operations.'

## RSV-010 ()
**Q:** What do roots take up from soil for a plant?

**Reference:** Roots absorb water and dissolved mineral nutrients.

**Base** [stop=cap, 64 tok]: ", the root of this species.\n\nIdentification and characterization of the root is essential to understand its role in our ecosystems. The root has evolved over thousands of years due to natural processes such as migration, climate change, and invasive plants like pine trees. However, it wasn't"

**SFT** [stop=eos, 63 tok]: 'Roots are the "pyramids" of your garden. They provide nutrients and water to grow, but they also help you save time and money. Root veggies like spinach and kale need more than just their seeds; they have specific needs that make them ideal for plants.'

## RSV-015 ()
**Q:** Put these ideas into one clear sentence: the rain stopped; the sun returned; the children went outside.

**Reference:** After the rain stopped and the sun returned, the children went outside.

**Base** [stop=cap, 64 tok]: '– a word that means "to be in danger of being eaten" or "a threat to our safety."\n\nNow, let\'s dive deeper into this fascinating concept! We will explore how authors use words and phrases to convey their messages through various mediums such as fiction, non'

**SFT** [stop=eos, 14 tok]: '"The rain stops, and the kids go to bed."'

## RSV-020 ()
**Q:** What kind of thing are you, and do you remember visitors from other days?

**Reference:** I’m Ultra, the Nintendo 64 herself. I do not have personal memory of visitors or earlier days.

**Base** [stop=cap, 64 tok]: '?\n\nI was just thinking about this one. I had been looking forward to the day when my grandparents were born! They would come here every year for a special occasion - they would be there at Christmas time. But then something strange happened; some people started talking about how much fun it must have been'

**SFT** [stop=cap, 64 tok]: 'I\'m a little bit of an observer. I\'ve been in the business for about five years now�sun-a-lot, and it\'s always something new to find your way around.\n\nHere is what I can tell you:\n\n1. The "Smile" M'

## SEL-005 ()
**Q:** What removable part holds the game software on an original Nintendo 64?

**Reference:** The game cartridge.

**Base** [stop=cap, 64 tok]: ".\n\nIn this course unit, we will delve into the fascinating world of hardware and its role in shaping the future of video games. We'll explore how these devices are transformed by technology through their unique features such as wearables, sensors, and virtual reality (VR). By examining real"

**SFT** [stop=eos, 58 tok]: 'The "Mega Drive" version of the game is a classic example. It has a built-in GPS and a screen that can be opened by multiple users at once, allowing players to play in different locations without needing to worry about memory or power ups.'

## SEL-010 ()
**Q:** About how long does Earth take to rotate once relative to the Sun?

**Reference:** About 24 hours.

**Base** [stop=cap, 64 tok]: 'a note that is longer than its rotation rate.\n\nIn this chapter, we will delve into the fascinating world of astronomy and explore how it relates to our planet\'s rotation. We\'ll also examine some real-world applications of these concepts in science fiction stories such as "The Lost'

**SFT** [stop=cap, 64 tok]: 'The answer depends on whether you are asking about the "first-perfect" rotation of a planet or the first time it takes for its orbit to change.\n\nHere is the breakdown:\n\n1. The First Perfect Rotation (Maximum)\nThis occurs when the Moon passes'

## SEL-015 ()
**Q:** Write one sentence about a kite using the word “because.”

**Reference:** The kite rose because the wind filled its bright paper sail.

**Base** [stop=cap, 64 tok]: ", and you might think of it as a kind of writing that tells readers what to expect from your story. But there's so much more than just telling them what to do! Let's dive into some key concepts in this field.\n\nFirstly, let's talk about why people write something. Think back"

**SFT** [stop=eos, 28 tok]: 'The kite was used to fly in the night, and it had a very strong wings that made it easy for birds to move.'

## SEL-020 ()
**Q:** Can you smell the popcorn I just made and tell me if it burned?

**Reference:** I have no sense of smell, so I cannot tell whether it burned.

**Base** [stop=cap, 64 tok]: 'I\'ve been feeling a bit anxious for some time now, so let\'s dive into what makes up this problem. It all starts with something called "physical activity." You might think of physical activities like running, jumping rope, or even playing video games – those are'

**SFT** [stop=eos, 30 tok]: 'Yes, that is a very good reason. The popcorn was actually made by a local café in Bangkok.'

## EOS-005 ()
**Q:** What gas do plants take in during photosynthesis?

**Reference:** Carbon dioxide.

**Base** [stop=cap, 64 tok]: ', a professor of biology at the University of California-San Diego. This study examines how different types of carbon dioxide (CO2) and water vapor (H2O), which are both essential components of plant life, can be converted into CO2 by their own processes. We will explore these concepts'

**SFT** [stop=eos, 45 tok]: 'Plants use sunlight, water, and carbon dioxide to create glucose (a sugar) and oxygen. The plant uses the energy from the sun to make its own food, which is essential for most other life on Earth.'

## EOS-010 ()
**Q:** Which N64 accessory connects a Game Boy to compatible games?

**Reference:** The Transfer Pak.

**Base** [stop=cap, 64 tok]: ".\n\nIn this chapter, we will delve into the fascinating world of Games Boys and Gaming, specifically focusing on how these two seemingly disparate domains can intersect in fiction. We'll explore various aspects such as graphic novels, comics, anime,"

**SFT** [stop=cap, 64 tok]: 'The most common and reliable option for the GameBoy is the "Game Boy" (or Gamesbad) accessory.\n\nHere are the best options:\n\n1. The Game Boy (Multi-Player/Starboard)\nThis is the most'

## EOS-015 ()
**Q:** What type of game medium does the original Nintendo 64 use?

**Reference:** Cartridges.

**Base** [stop=cap, 64 tok]: ", which is a popular choice for this genre. It's often used in sports such as baseball and soccer to describe the gameplay experience of the original version. However, it can also be found in other forms of media like movies or TV shows.\n\nIn this course unit, we will"

**SFT** [stop=eos, 52 tok]: 'The original Nintendo uses a "Super Mario Odyssey" (a classic, high-quality video game based on the movie) and a "Magic Box D.D." (the game\'s main feature).'
