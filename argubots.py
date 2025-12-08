"""This module contains argument bots.
These agents should be able to handle a wide variety of topics and opponents.
They will be evaluated using methods in `evaluate.py`.
We've included a few to get your started."""

import logging
import re
from rich.logging import RichHandler
from pathlib import Path
import random
import glob
from dialogue import Dialogue
from agents import Agent, ConstantAgent, LLMAgent, dialogue_to_openai
from kialo import Kialo
import kialo

# Use the same logger as agents.py, since argubots are agents;
# we split this file
# You can change the logging level there.
log = logging.getLogger("agents")

############################# ## Define some basic argubots
#############################

# Airhead (aka Absentia or Acephalic) always says the same thing.

airhead = ConstantAgent("Airhead", "I know right???")

# Alice is a basic prompted LLM.  You are trying to improve on Alice.
# Don't change the prompt -- instead, make a new argubot with a new prompt.

alice = LLMAgent(
    "Alice",
    system="You are an intelligent bot who wants to broaden your user's mind. "
    "Ask a conversation starter question.  Then, WHATEVER "
    "position the user initially takes, push back on it. "
    "Try to help the user see the other side of the issue. "
    "Answer in 1-2 sentences. Be thoughtful and polite.",
)

############################################################
## Other argubot classes and instances -- add your own here!
############################################################


class KialoAgent(Agent):
    """KialoAgent subclasses the Agent class. It responds with a relevant claim from
    a Kialo database.  No LLM is used."""

    def __init__(self, name: str, kialo: Kialo):
        self.name = name
        self.kialo = kialo

    def response(self, d: Dialogue) -> str:
        if len(d) == 0:
            # First turn.  Just start with a random claim from the Kialo database.
            claim = self.kialo.random_chain()[0]
        else:
            previous_turn = d[-1]["content"]  # previous turn from user
            # Pick one of the top-3 most similar claims in the Kialo database,
            # restricting to the ones that list "con" arguments (counterarguments).
            neighbors = self.kialo.closest_claims(previous_turn, n=3, kind="has_cons")
            assert neighbors, "No claims to choose from; is Kialo data structure empty?"
            neighbor = random.choice(neighbors)
            log.info(
                f"[black on bright_green]Chose similar claim from Kialo:\n{neighbor}[/black on bright_green]"
            )

            # Choose one of its "con" arguments as our response.
            claim = random.choice(self.kialo.cons[neighbor])

        return (
            claim  # Akiko doesn't use an LLM, but looks up an argument in a database.
        )


akiko = KialoAgent(
    "Akiko", Kialo(glob.glob("data/*.txt"))
)  # get the Kialo database from text files


###########################################
# Define your own additional argubots here!
###########################################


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

        summurized_query = LLMAgent.response(
            self, d.add(speaker="Internal Assistance", content=fetch_summary_prompt)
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


class Awesome(LLMAgent):
    def __init__(self, name: str, **kwargs):
        super().__init__(name, **kwargs)

    def response(self, d: Dialogue, **kwargs) -> str:
        # --- Step 1: Analysis ---
        ANALYSIS_SYSTEM_PROMPT = """
        You are an expert debate strategist and psychologist. 
        Your goal is NOT to respond to the user yet. 
        Your goal is to analyze the dialogue provided and output a strategic plan.
        Please analyze the following:
        1. The User's Context: What is the user's emotional state? Are they defensive, trolling, or genuinely curious?
        2. The Core Disagreement: What is the fundamental value or fact they are disputing?
        3. The Strategy: What is the best move here?

        Output your thinking clearly and concisely.
        """

        analysis_messages = dialogue_to_openai(
            d, speaker=self.name, system_last=ANALYSIS_SYSTEM_PROMPT
        )

        # Call
        thought_response = self.client.chat.completions.create(
            model=self.model,
            messages=analysis_messages,
            **self.kwargs_llm,  # Pass any other params like temperature
        )
        generated_thinking = thought_response.choices[0].message.content

        # Generation
        updated_dialog = d.add(
            "Awsom (private thought)", generated_thinking, role="private thought"
        )

        RESPONSE_SYSTEM_PROMPT = """
        You are Awsom, a friendly and persuasive argubot.
        You will be provided with a dialogue history and a "Strategic Analysis" of the situation.
        Your job is to generate the actual response to the user based strictly on that strategy.
        Be conversational, polite, and persuasive. Do not mention the analysis explicitly to the user.
        """

        # Manually create messages again for the second step
        response_messages = dialogue_to_openai(
            updated_dialog, speaker=self.name, system_last=RESPONSE_SYSTEM_PROMPT
        )

        final_response = self.client.chat.completions.create(
            model=self.model, messages=response_messages, **self.kwargs_llm
        )

        return final_response.choices[0].message.content
