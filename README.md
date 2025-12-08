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

## Similarity-based retrieval: Looking up relevant responses

### 1

The reason queries like 'animal farm' and 'animal farms' yield different results is that the standard BM25 algorithm relies on a 'Bag of Words' approach with exact string matching. This means the algorithm treats 'farm' and 'farms' as completely distinct tokens. Even if the word 'animal' matches, the mismatch on the second word lowers the ranking. A robust fix is to normalize all words to their root forms using stemming (or lemmatization) before applying the algorithm. This ensures that variations like 'farm' and 'farms' are both indexed as the same root token (e.g., 'farm'), resulting in a higher similarity score and better retrieval

### 2

To eliminate irrelevant results from the BM25 output, possible approach is to post retrieval filter the top selected closest sentences. Instead of manually specifying required terms, we can automate the process using NLTK. First, we construct a dependency tree of the query to extract key nouns and verbs. We then verify that these keywords appear in the retrieved sentences. Any sentence missing these essential terms is removed. This process of retrieving, filtering, and counting removed sentences can be repeated until a sufficient number of relevant results remains.
