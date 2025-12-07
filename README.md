# NLP HW8
### 1
I didn't see any changes besides formatting (i.e. list was in the same order, see Q2 for when that was not the case). Sometimes it was sentence formatted:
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
Also, notably one of the runs (one where it started with "1") it actually put higher probability on Venus being first, which was surprising to me, as Mercury is closer to the sun. In other runs starting with "1", it put " Merurcy" as having a higher probability.
Interestingly, we note the difference between the "Mer" token used when following BOS in comparison to the " Mercury" token following "1.". To me, this shows that there is no "Mercury" token, which I assume implies that there are more versatile tokens following a space than those that are not.