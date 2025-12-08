# NLP HW8

## Try the model

### 1

We didn't see any changes besides formatting (i.e. list was in the same order, see Q2 for when that was not the case). Sometimes it was sentence formatted:
`The planets in the solar system are: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune.`, more often comma separated: `Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune`, and most often numbered:

```
1. Mercury
2. Venus
3. Earth
4. Mars
5. Jupiter
6. Saturn
7. Uranus
8. Neptune
```

### 2

In 5 runs, it seemed to always want to start with "1" which would lead to a style like this with very high probability:

```
1. planet
2. planet
...
```

However, some runs it started with "Mer" instead, even though it was less likely, leading to something like this:

```
Mercury, Venus, ...
```

Also, notably one of the runs (one where it started with "1") it actually put higher probability on Venus being first, which was surprising to me, as Mercury is closer to the sun. In other runs starting with "1", it put " Mercury" as having a higher probability.
Interestingly, we note the difference between the "Mer" token used when following BOS in comparison to the " Mercury" token following "1.". To us, this shows that there is no "Mercury" token, which we assume implies that there are more versatile tokens following a space than those that are not.

### 3

GPT noticed the pattern that the grocery items were corresponding to `a, b, c, d, e`, so the next should be `f`. The two most likely outcomes were flour and fish, with flour being much more common. We can see more variation by increasing the temperature.
The longer streaks make this pattern much more evident: `flour, grapes, honey, ice cream, juice, kiwi, lemons, milk, nuts, oranges, peas, quinoa, rice, spinach, tomatoes, yogurt, zucchini.'` since it covers the whole alphabet.

### 4

At 0.6, it was already mostly flour, sometimes fish, and occasionally longer things. At lower temperatures, this is more pronounced. At 0, it is only ever completed by `', and flour.'`.
As we increase the temperature, there's more variation. More often, more items corresponding to later letters in the alphabet are filled out.
When increasing it to around 1.2, we noticed it start to sometimes not complete the alphabet pattern at all, which it previously always would. Also, it sometimes gave answers without the oxford comma that it normally prefers. At 1.6, things start to sometimes be nonsensical, like

```
', falafel, grapefruit, hummus, ice cream, juicesanitizeTextUtilsRuby\'].$textContent1=[[+\'Kale \u05c8 späterLiverpoolInputBorder)NSString []:\n$valis_trace_size=NUM_divBITS):\n$nameOfStringSend_KEYUser(dictionary frücheapuptValidation"Justvalidate"=>"io.beginquietWEBhoursparseFloatableIndex_VERaturityPotatootsule"Not;oruntil ※}],\nfindAll(["\'https-buy_elemsweb/orderESSAGES-modelestringNullVALUEformatER"))9ibles\'???manifest.substring*(-'
```

and at 2, it usually gave nonsensical answers. Interestingly, sometimes this meant responding as if the completion was a chat interface, like
`'awesome! Sounds like you got a great variety of things. Do you plan on making anything specific with them?'`, which would look like `..., donuts, eggsawesome! Sounds...`, which is strange, and some sort of artifact of RLHF (Isaac guesses).

### 5

Yes, for the commas thing we got it to output `'furiously, sleep, ideas, green, colorless'`
by changing the system prompt to `"Reverse the order of the words and add separating commas, removing other punctuation."` and the one example to `wait, who, those, to, come, things, good`.
For the phrases we simply changed `words` to `phrases` in the system prompt and changed the example output to `"To those who wait come good things."` to get the output:
`Furiously sleep ideas green colorless.`. We weren't happy with this, so we did a lot of experimenting. When the prompt was something like `"Reverse the order of the phrases, maintaining the structure of the sentence."`, regardless of the examples, it would give that same, word-reversed output. However, when using the SVO vs OVS language from class (`"Reverse the order of the phrases, so instead of subject-verb-object it's object-verb-subject."`), we were able to make it output `'Furiously sleep colorless green ideas.'`, which as the goal. This seems to show that the instructions are a lot more important than the examples, but the examples can help tune exactly what you meant by the instructions.

The formatting of the output is always based on the examples. Especially true if the examples formatting is consistent. It probably could also be specified in the system prompt, but formatting naturally lends itself to examples (think about how humans format things based on how other people have formatted the same thing, and that LLMs scrape all human web data).

### 6

The finicky result we got of using the prompt `"Reverse the order of the phrases, so instead of subject-verb-object it's object-verb-subject."` with the example
`"Hostile angry birds attack relentlessly." -> "Relentlessly hostile angry birds attack."`, can be disrupted by merely changing the example to `"Relentlessly attack birds angry hostile"`. However, if the prompt is clearer, the example doesn't matter, like using that phrase-reversed example but with the prompt "reverse the words", where it will still just reverse the words, ignoring the example. Perhaps this effect could be overwhelmed by many examples.

## Dialogues and dialogue agents

### 1

Floating point operations: Varies based on the length of each sequence and the number of turns.
Let's let $L=\text{sequence length}$, then self-attention will cost $O(L^2)$.
However, L varies depending on whether we define it through turn-by-turn generation or batch generation.
let $n=\text{number of dialogue turns}$
let $t=\text{average number of tokens per turn}$. Note that t is a constant, so:

#### For batch method

$O(L^2) = O((nt)^2) = O(n^2)*O(t^2)=O(n^2)*O(1)=O(n^2)$

#### For turn-by-turn method

Similar logic as the above, but we need to do it for every value from 1 to n:

- first turn proportional to 1^2
- kth turn proportional to k^2
- nth turn proportional to n^2
  So the whole conversation is proportional to:
  $$\sum_{k=1}^{n} k^2$$
  Which means the number of floating point operations is $O(n^3)$, trivially.

### 2

$O(n)$ for both. The thing that was increasing in the previous examples has now been made O(1) by parallelization with a GPU, and the only thing slowing us down is the $O(tn)=O(n)$ generation.
Technically, the generation is happening in a loop over n calls that take O(t) in one and just in one O(tn) in the other, but both result in the same runtime.
We are able to get O(1) time for encoding inputs (whether that is the same input over and over or just an input once) because we can parallelize the matrix multiplications that make up self attention.

### 3

Surprisingly, the outputs seem very similar. We did notice that the batch output seems like it's a bit more scripted, but also I (Isaac) said I expected that beforehand and then when we were looking at it, so we could be just reading for the answer we expected.

## Making your own retrieval bot (Akiki)

### 1

The strategy we went with was weighting based on an exponential decay function where more recent messages had higher value. This seemed to fix the problem pretty well, but one issue would be when Akiki went first, and shorty replied with something vague, Akiki had no context to what the conversation was about. So, we had to give some value to the words Akiki had previously said, as well. The issue with this (that we foresaw when we originally omitted it) is that then it sees the words from its previous message and basically just responds to itself. Thus, we gave it less weight than the messages from Shorty. However, the problem persists, it seems like either the bot will get stuck repeating itself, or it will respond with no reference to what it previously said, with no satisfying middle ground. We leaned toward the former, as it at least stays on-topic, even if that's through repitition. Here's one example of that:

```
(Akiki) Do you think it's ok to eat meat?
(Shorty) Yes, it's fine to eat meat.
(Akiki) More advanced farming methods allow previously unusable land to be utilized.
(Shorty) That's true, it can improve efficiency.
(Akiki) More advanced farming methods allow previously unusable land to be utilized.
(Shorty) Yes, that does create opportunities.
(Akiki) This is evidently not true. If I am in an uncomfortable physical position, for instance, I can change position to make myself more comfortable without affecting any other living thing.
(Shorty) I disagree, but it's a different context.
(Akiki) We are a part of reality, and thereby can shape it to an extent. If we choose to enforce certain standards, they are "real" to an extent as they have force on our interactions with physical reality, and thereby effects on physical reality.
(Shorty) That's an interesting perspective.
```

It got a bit off topic, but to be fair to Akiki, Shorty was not saying much for it to work with.
Here's an example where it stayed on topic, but through egregious repition:

```
(Akiki) Eating meat is bad for the environment because it causes climate change.
(Shorty) I disagree.
(Akiki) All animals including humans and many plant related source produce methane and not just livestock. Source: link.springer.com
(Shorty) Yes, that’s true.
(Akiki) All animals including humans and many plant related source produce methane and not just livestock. Source: link.springer.com
(Shorty) That does not account for livestock's larger impact.
(Akiki) All animals including humans and many plant related source produce methane and not just livestock. Source: link.springer.com
(Shorty) Yes, but livestock are a significant contributor.
(Akiki) All animals including humans and many plant related source produce methane and not just livestock. Source: link.springer.com
(Shorty) I see your point.
```

### 2

We had trouble getting Shorty to behave like a human (see above). It tends to either be verbose, despite its instructions, or to say very little of substance, without being able to go back and forth like we would like it to.
Still, the evaluations give an edge to Akiki in this environment:

```
--- Statistical Summary ---
Akiko: Mean Focus = 4.98, SD = 1.87, N = 50
Akiki: Mean Focus = 5.34, SD = 2.83, N = 50

--- 95% Confidence Interval for the Difference in Means (Akiko - Akiki) ---
Difference in Means: -0.36
Degrees of Freedom: 84.84
Confidence Interval: [-1.31, 0.59]
```

We were having problems with the token limit being reached so we had to slow down the code, but that resulted in this taking a while, so to increase the sample size to sufficiently to get statistically significant results would have taken many hours. However, we ran this several times (hoping for significance) and Akiki always edged out Akiko in mean focus, so one would imagine if we could run it for longer we could show it is significantly better.

## Similarity-based retrieval: Looking up relevant responses

### 1

The reason queries like 'animal farm' and 'animal farms' yield different results is that the standard BM25 algorithm relies on a 'Bag of Words' approach with exact string matching. This means the algorithm treats 'farm' and 'farms' as completely distinct tokens. Even if the word 'animal' matches, the mismatch on the second word lowers the ranking. A robust fix is to normalize all words to their root forms using stemming (or lemmatization) before applying the algorithm. This ensures that variations like 'farm' and 'farms' are both indexed as the same root token (e.g., 'farm'), resulting in a higher similarity score and better retrieval

### 2

To eliminate irrelevant results from the BM25 output, possible approach is to post retrieval filter the top selected closest sentences. Instead of manually specifying required terms, we can automate the process using NLTK. First, we construct a dependency tree of the query to extract key nouns and verbs. We then verify that these keywords appear in the retrieved sentences. Any sentence missing these essential terms is removed. This process of retrieving, filtering, and counting removed sentences can be repeated until a sufficient number of relevant results remains.

## Evaluating/Comparing Aragon, Akiki, and Alice

Aragon consistently outperforms both Alice and Akiki in evaluations, its ability to access and integrate more relevant contextual information gives it a better edge. This advantage also makes from information theory, where greater data access generally leads to better informed outcomes, even if some information is disregarded in the worst case. Aragon achieves this through a two-step Retrieval Augmented Generation process: first, it prompts an LLM to summarize the user's last turn making it capture their core intent and context by leveraging the LLM's superior understanding capabilities. Second, this summarized intent is used to query a private database making it retrieve relevant arguments. This curated external knowledge, combined with the dialogue history, is then fed back to the LLM to generate a well informed and targeted counter argument. The LLM's ability to integrate pertinent information or disregard irrelevant details ensures the quality of Aragon's responses. And we can see this as Akiki and Akiko are having a total score or sub 20 but aragon consistently gets above 20 (close to about 23 on average). Aragon is more informed, Aragon is more informed, Aragon is more informed, Aragon is more informed, Aragon is more informed, Aragon is more informed, Aragon is more informed, Aragon is more consistently informed, skilled and knowledgeable about its responses.

## Awsom

To create Awsom, we implemented a two step chain of thought process. The objective was to encourage the agent to think before responding so that it could produce more thoughtful and persuasive arguments. In the first step, the model performs a private Strategic Analysis, where it is prompted to act as an expert debate strategist and psychologist. Instead of generating an immediate reply, it analyzes the conversation, assesses the user's emotional state, identifies the core point of disagreement, and outlines the most effective strategy for its next move. This internal reasoning is saved as a private thought that is never revealed to the user. In the second step, the model is prompted again, this time adopting the persona of Awsome, a friendly and persuasive argubot. It is instructed to use the previously generated strategic analysis to craft its public response, making the final output guided by its internal plan. The reason we used only a two-step reasoning and answering approach was mainly to conserve money and tokens. We could have added more reasoning steps by asking the model a series of open-ended questions. We could even generate these questions automatically using an LLM to fully automate the process, but we assumed that doing so would be very computationally expensive.


## Anansi
