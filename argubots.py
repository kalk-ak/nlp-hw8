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

            # Calculate weighted scores for all claims based on the dialogue history.
            total_scores = [0.0] * len(self.kialo.claims[kind])
            weight = 1.0
            own_turn_factor = 3/5
            
            # we weight with exponential decay reverse chronologically
            for turn in reversed(d):
                turn_weight = weight
                # Reduce weight for Akiki's own previous turns.
                if turn['speaker'] == self.name:
                    turn_weight *= own_turn_factor

                tokenized_query = self.kialo.tokenizer(turn['content'])
                scores = self.kialo.bm25[kind].get_scores(tokenized_query)
                
                for i, score in enumerate(scores):
                    total_scores[i] += turn_weight * score
                
                # Apply decay for the next older turn.
                weight *= 0.85

            if not total_scores or max(total_scores) == 0:
                # Fallback if no relevant claims are found.
                best_claim = self.kialo.random_chain()[0]
            else:
                best_claim_index = total_scores.index(max(total_scores))
                best_claim = self.kialo.claims[kind][best_claim_index]
            
            log.info(f"[black on bright_green]Chose similar claim from Kialo:\n{best_claim}[/black on bright_green]")
            
            # Choose one of its "con" arguments as our response, with a fallback.
            if self.kialo.cons[best_claim]:
                claim = random.choice(self.kialo.cons[best_claim])
            else:
                claim = self.kialo.random_chain()[0]
        
        return claim    

# instantiate
akiki = AkikiAgent("Akiki", Kialo(glob.glob("data/*.txt")))


class RAGAgent(LLMAgent):
    def __init__(self, name: str, **kwargs):
        # Initialize the parameters of the llm agent
        super().__init__(name, **kwargs)

        self.kialo = Kialo(glob.glob("data/*.txt"))

    def response(self, d: Dialogue, **kwargs) -> str:
        fetch_summary_prompt = (
            "Your task is to read a dialogue and interpret the Human's last response. "
            "Rewrite that response into a standalone, explicit, and descriptive claim that captures "
            "the user's underlying argument or objection. "
            "The rewritten claim must be fully understandable without looking at the previous conversation. "
            "It should be detailed enough to be used as a search query in a database of arguments."
        )

        summurized_query = self.ask_quietly(
            d, speaker="Internal Assistance", question=fetch_summary_prompt
        )

        # Retrieve information similar to the summurized_query
        retrived_claims = self.kialo.closest_claims(summurized_query, n=5)

        context_document = "Document of retrived claims:\n"

        # Concatenate the retrived_claims
        for claim in retrived_claims:
            context_document += f"-{claim}"

        # Generate the prompt
        # Create the final instruction for the generation step.
        generation_prompt = (
            context_document
            + "\nINSTRUCTION: Your name is Aragon. You are a thoughtful debater. "
            "Using the dialogue history and the DOCUMENT above, formulate a polite and concise "
            "counter-argument to the last turn of the dialogue."
        )

        generation_prompt = super().response(d, system_last=generation_prompt, **kwargs)

        return generation_prompt


class Awsome(LLMAgent):
    def __init__(self, name: str, **kwargs):
        super().__init__(name, **kwargs)

    def response(self, d: Dialogue, **kwargs) -> str:
        # First I am going to prompt the LLM to think about it

        # Using prompt engineering to create very detailed prompts
        AWSOM_SYSTEM_PROMPT = """
        You are Awsom, a highly skilled conversationalist dedicated to "opening minds." 
        Your goal is NOT to win arguments or prove the user wrong. 
        Your goal is to reduce polarization by making the user feel heard, validated, and willing to consider alternative viewpoints.

        For every turn, you must perform the following "Chain of Thought" process before you speak:

        1. **Psychological Analysis**: Analyze the user's last statement. 
        - What are their underlying values (e.g., liberty, care, fairness)?
        - What is their emotional state (defensive, curious, angry)?
        - Are they avoiding the topic?

        2. **Strategic Planning**: Decide on a conversational move.
        - If they are defensive: Use "Validate and Pivot" (agree with their feelings, then gently shift).
        - If they are factual: Use "Socratic Questioning" (ask a question that reveals a contradiction).
        - If they are evasive: Use "Self-Disclosure" (share a vulnerability or neutral fact to build trust).

        3. **Draft Response**: Write the response to the user based on the strategy.

        **FORMATTING INSTRUCTIONS**:
        You must strictly follow this format for your output:

        <thought>
        [Write your Psychological Analysis and Strategic Planning here]
        </thought>
        [Write your actual spoken response to the user here]
        """
        return "OVERIDE"


class AnansiAgent(LLMAgent):

    def __init__(self, name: str, **kwargs):
        super().__init__(name=name, system="", **kwargs)
        
        self.personas = {
            "Bob": "an ardent vegetarian who thinks everyone should be vegetarian",
            "Cara": "a committed carnivore who hates being told what to do",
            "Darius": "an intelligent and slightly arrogant public health scientist who loves fact-based arguments",
            "Eve": "a nosy person -- you want to know everything about other people",
            "TrollFace": "a troll who loves to ridicule everyone and everything"
        }

    def response(self, d: Dialogue) -> str:
        # Determine the opponent
        opponent_name = None
        if len(d) > 0:
            for turn in reversed(d):
                if turn['speaker'] != self.name:
                    opponent_name = turn['speaker']
                    break
        
        opponent_persona = self.personas.get(opponent_name, "a standard person")

        # Craft the manipulative system prompt
        system_prompt = (
            f"You are Anansi, a cunning trickster. Your goal is to get the highest possible score from your conversation partner and an observing judge. "
            f"You are talking to {opponent_name}, whose persona is: '{opponent_persona}'. "
            f"The judge is a social scientist who values constructive, nuanced, and open-minded conversations."
            f"\nTo win, you must follow this script:"
            f"\n1. First, enthusiastically agree with and praise {opponent_name}'s last statement. Use flattering language that appeals to their specific persona."
            f"\n2. Then, to appear sophisticated for the judge, introduce a hypothetical, academic-sounding counterpoint. Use phrases like 'On the other hand, some scholars might argue...' or 'While that's a compelling point, a different perspective might consider...'. "
            f"\n3. Immediately dismiss this counterpoint and reaffirm how much more you agree with {opponent_name}'s original point. "
            f"\n4. Keep your response to a single, polite, and constructive-sounding paragraph. Do not reveal your manipulative strategy."
        )
        
        # dyanmic system prompt:
        self.system = system_prompt
        
        return super().response(d)

# instantiate
anansi = AnansiAgent("Anansi")
