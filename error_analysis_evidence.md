# Conditional sentiment error analysis

Scope: 145 mistakes on the internal SemEval 2014 held-out split with the gold aspect supplied. These are **not** end-to-end pipeline errors. One primary, human-reviewed pattern was assigned per mistake based on the sentence and target aspect. Categories are descriptive, not proven causes.

| Primary pattern | Cases | Share |
|---|---:|---:|
| Distant Or Implicit Evidence | 32 | 22.1% |
| Aspect Attribution | 30 | 20.7% |
| Negation Scope | 20 | 13.8% |
| Conflict Boundary | 18 | 12.4% |
| Neutral Vs Evaluative | 17 | 11.7% |
| Annotation Ambiguity | 15 | 10.3% |
| Contrast Comparison | 8 | 5.5% |
| Lexical Idiom | 5 | 3.4% |

Domain counts: laptop 62; restaurant 83.

## Representative cases

### Distant Or Implicit Evidence (32)

The sentiment cue is indirect or separated from the aspect.

- Case 4, laptop, aspect **XP**: gold **positive**, predicted **neutral**. XP is endorsed only in a distant hypothetical alternative.
- Case 8, laptop, aspect **Toshiba online help**: gold **positive**, predicted **neutral**. Finding helpful suggestions supplies the positive evidence without praise words.
- Case 10, laptop, aspect **Apple support**: gold **positive**, predicted **neutral**. Wonderful experiences with technicians support Apple support across a long clause.

### Aspect Attribution (30)

Opinion is attached to a different or competing aspect.

- Case 1, laptop, aspect **multi-touch gestures**: gold **positive**, predicted **negative**. Unnecessary refers to an external mouse; gestures are useful.
- Case 6, laptop, aspect **memory**: gold **negative**, predicted **positive**. Impressed describes battery and performance; small memory carries the negative label.
- Case 9, laptop, aspect **Windows 7**: gold **neutral**, predicted **negative**. The wireless system fails; Windows 7 is only the referenced platform.

### Negation Scope (20)

Negation or its scope changes the apparent polarity.

- Case 18, laptop, aspect **gigs**: gold **negative**, predicted **positive**. Not to mention is a discourse phrase; the negative cue is shit gigs.
- Case 26, laptop, aspect **keyboard**: gold **negative**, predicted **neutral**. No number pad and bummer make the keyboard negative.
- Case 29, laptop, aspect **software**: gold **negative**, predicted **neutral**. No guarantee limits whether new software fixes the problem.

### Conflict Boundary (18)

The conflict label competes with a single-polarity reading.

- Case 5, laptop, aspect **look and feel standpoint**: gold **positive**, predicted **conflict**. But introduces another favorable quality, not opposing sentiment about this aspect.
- Case 7, laptop, aspect **Mac OS**: gold **positive**, predicted **conflict**. Hard is anticipated, then overturned by easily learned.
- Case 27, laptop, aspect **feature**: gold **conflict**, predicted **positive**. Sure and but frame a qualified feature assessment labeled conflict.

### Neutral Vs Evaluative (17)

Description and evaluation are hard to separate.

- Case 2, laptop, aspect **external mouse**: gold **neutral**, predicted **negative**. An unnecessary mouse can sound negative although the gold label is neutral.
- Case 11, laptop, aspect **system**: gold **neutral**, predicted **negative**. Fixed is descriptive here but can suggest a prior defect.
- Case 13, laptop, aspect **batteries**: gold **neutral**, predicted **negative**. The battery is mentioned as possibly discarded, with no clear opinion about it.

### Annotation Ambiguity (15)

The supplied gold polarity admits another reasonable reading.

- Case 15, laptop, aspect **BOOT MGR**: gold **neutral**, predicted **negative**. The BOOT MGR sentence is fragmentary, so the intended opinion is unclear.
- Case 30, laptop, aspect **HDD cover**: gold **neutral**, predicted **negative**. Walls needing to be broken could plausibly make the HDD cover negative.
- Case 32, laptop, aspect **videocard**: gold **negative**, predicted **neutral**. The videocard sentence is incomplete and its polarity cannot be read confidently.

### Contrast Comparison (8)

Comparison or contrast determines the aspect judgment.

- Case 69, restaurant, aspect **roll**: gold **negative**, predicted **neutral**. The roll has both an extra charge and a size benefit.
- Case 74, restaurant, aspect **dosa**: gold **negative**, predicted **conflict**. Cheap eat is qualified by not for dosa.
- Case 75, restaurant, aspect **eat**: gold **positive**, predicted **conflict**. Cheap eat is favorable overall, while dosa is a negative exception.

### Lexical Idiom (5)

Unusual vocabulary, spelling, or an idiom affects the reading.

- Case 3, laptop, aspect **force quit**: gold **positive**, predicted **negative**. Easy to force quit is praise despite freezes and quit.
- Case 25, laptop, aspect **carry**: gold **positive**, predicted **negative**. Light enough to carry through airports is favorable portability.
- Case 56, laptop, aspect **software**: gold **negative**, predicted **positive**. Defective is an unambiguous negative adjective in a very short review.

## Limits

The automatic cue buckets are retained for audit, but do not diagnose the model. Several sentences contain overlapping features; we chose one primary interpretation. Some gold labels are debatable, so the annotation-ambiguity category records uncertainty without altering the official labels. Repeated aspects from the same sentence are distinct aspect-level errors. The percentages are of the 145 errors, not error rates over all test instances.
