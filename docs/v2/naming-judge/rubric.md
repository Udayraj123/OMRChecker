# Naming rubric (version 2)

Grade one name at a time, from its context and usage lines only. Give each criterion 0, 1 or 2.

| Criterion | Weight | 0 | 1 | 2 |
|---|---|---|---|---|
| meaning | 40 | Does not say what it holds or does | Says the general area; the body is needed for the rest | Says it without reading the body |
| distinctness | 25 | Easily confused with a neighbour or another concept | Needs a moment to tell apart | Cannot be mistaken in this scope |
| vocabulary | 20 | Invents a word where the repo has one, or reuses one for a new meaning | Understandable but not the usual word | Uses the repo's word |
| shape | 15 | Wrong word type or length for its kind and scope | Slightly long, short or awkward | Fits |

Score = sum of `weight * level / 2`. A name passes at 60 or more, and never with `meaning` 0.

## Judgement rules

- Grade what a reader of this file understands. A type annotation, the enclosing class and
  sibling names all count, so `match: SignalMatch | None` needs no longer name.
- A name that follows a family already in the code (same prefix or pattern), or mirrors a config
  key, schema field or external API, gets 2 for `vocabulary`.
- A long name that is accurate loses at most one level of `shape`, and nothing else.
- TypeScript names are camelCase; one that mirrors a Python or generated name keeps that spelling.
Interfaces, type aliases and enums count as classes.

Lengths below are guidance. A fitting shorter or longer name can still get 2 for `shape`.

## Shape by kind

| Kind | Expected |
|---|---|
| class | 2-3 CamelCase words, a noun |
| function, method | 2-4 words, verb first; properties and `to_*` serializers are nouns |
| parameter | 1-2 words; one word only when the function name makes it clear |
| attribute, field | 2-3 descriptive words, such as `mark_state`, not `side` |
| constant | 2 or more words; include the unit when there is one |

Conventional short names (`i`, `x`, `y`, `cv`, `id`) are fine in their conventional meaning.
A name fixed by an external interface or schema passes.

## Project words

These are the repo's words. Using one in this meaning earns 2 for `vocabulary`; using another word
for the same thing, or one of these for something else, loses marks. A listed word alone does not
make a name clear enough to pass.

| Word | Meaning here |
|---|---|
| template | The sheet layout read from `template.json` |
| config | Tuning and output settings read from `config.json` |
| field | One question or column on the sheet, read as a unit |
| field block | A group of fields laid out together |
| bubble | One markable spot in a field |
| mean | The average gray level inside a bubble |
| threshold | The gray level that separates marked from unmarked |
| jump | A gap between neighbouring sorted bubble means |
| marked | Judged as filled in |
| detection | Reading raw values from the image |
| interpretation | Turning detected values into answers |
| evaluation | Scoring answers against an answer key |
| response | The answers read from one sheet |
| aggregates | Statistics collected across fields or files |
| zone | A region of the image that a preprocessor looks in |
| scan box | The rectangle sampled for one bubble |
| preprocessor | A step that corrects the image before detection |
| pass | One stage that runs over every field |
