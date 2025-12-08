"""This module contains argument bots. 
These agents should be able to handle a wide variety of topics and opponents.
They will be evaluated using methods in `evaluate.py`.
We've included a few to get your started."""

import logging
from rich.logging import RichHandler
from pathlib import Path
import random
import glob
from dialogue import Dialogue
from agents import Agent, ConstantAgent, LLMAgent
from kialo import Kialo

# Use the same logger as agents.py, since argubots are agents;
# we split this file 
# You can change the logging level there.
log = logging.getLogger("agents")    

#############################
## Define some basic argubots
#############################

# Airhead (aka Absentia or Acephalic) always says the same thing.

airhead = ConstantAgent("Airhead", "I know right???")

# Alice is a basic prompted LLM.  You are trying to improve on Alice.
# Don't change the prompt -- instead, make a new argubot with a new prompt.

alice = LLMAgent("Alice",
                 system="You are an intelligent bot who wants to broaden your user's mind. "
                        "Ask a conversation starter question.  Then, WHATEVER "
                        "position the user initially takes, push back on it. "
                        "Try to help the user see the other side of the issue. "
                        "Answer in 1-2 sentences. Be thoughtful and polite.")

############################################################
## Other argubot classes and instances -- add your own here! 
############################################################

class KialoAgent(Agent):
    """ KialoAgent subclasses the Agent class. It responds with a relevant claim from
    a Kialo database.  No LLM is used."""
    
    def __init__(self, name: str, kialo: Kialo):
        self.name = name
        self.kialo = kialo
                
    def response(self, d: Dialogue) -> str:

        if len(d) == 0:   
            # First turn.  Just start with a random claim from the Kialo database.
            claim = self.kialo.random_chain()[0]
        else:
            previous_turn = d[-1]['content']  # previous turn from user
            # Pick one of the top-3 most similar claims in the Kialo database,
            # restricting to the ones that list "con" arguments (counterarguments).
            neighbors = self.kialo.closest_claims(previous_turn, n=3, kind='has_cons')
            assert neighbors, "No claims to choose from; is Kialo data structure empty?"
            neighbor = random.choice(neighbors)
            log.info(f"[black on bright_green]Chose similar claim from Kialo:\n{neighbor}[/black on bright_green]")
            
            # Choose one of its "con" arguments as our response.
            claim = random.choice(self.kialo.cons[neighbor])
        
        return claim    
    
# Akiko doesn't use an LLM, but looks up an argument in a database.
  
akiko = KialoAgent("Akiko", Kialo(glob.glob("data/*.txt")))   # get the Kialo database from text files


###########################################
# Define your own additional argubots here!
###########################################

class AkikiAgent(KialoAgent):
    """ AkikiAgent is like KialoAgent, but tries to stay on topic better
    by looking at more of the dialogue history."""
    
    def response(self, d: Dialogue) -> str:
        if len(d) == 0:   
            # First turn.  Just start with a random claim from the Kialo database.
            claim = self.kialo.random_chain()[0]
        else:
            kind = 'has_cons'
            # calling closest_claims has the side effect of building
            # the BM25 index inside the Kialo object if it doesn't exist.
            self.kialo.closest_claims("", n=1, kind=kind)

            # edge case: no such claims
            if not self.kialo.claims.get(kind):
                 return self.kialo.random_chain()[0]

            # Get the previous turns (non-Akiki)
            user_turns = [turn['content'] for turn in d if turn['speaker'] != self.name]
            
            # Calculate weighted scores for all claims based on user's dialogue history.
            total_scores = [0.0] * len(self.kialo.claims[kind])
            weight = 1.0
            
            # we weight with exponential decay reverse chronologically
            for turn_content in reversed(user_turns):
                tokenized_query = self.kialo.tokenizer(turn_content)
                # get_scores is a method on the bm25 object, which is now built.
                scores = self.kialo.bm25[kind].get_scores(tokenized_query)
                
                for i, score in enumerate(scores):
                    total_scores[i] += weight * score
                weight *= 0.75

            # Find the best claim based on the aggregated scores.
            if not total_scores or max(total_scores) == 0:
                # Fallback if no relevant claims are found
                neighbor = self.kialo.random_chain()[0]
            else:
                best_claim_index = total_scores.index(max(total_scores))
                neighbor = self.kialo.claims[kind][best_claim_index]
            
            log.info(f"[black on bright_green]Chose similar claim from Kialo:\n{neighbor}[/black on bright_green]")
            
            # Choose one of its "con" arguments as our response.
            claim = random.choice(self.kialo.cons[neighbor])
        
        return claim    

# instantiate
akiki = AkikiAgent("Akiki", Kialo(glob.glob("data/*.txt")))
