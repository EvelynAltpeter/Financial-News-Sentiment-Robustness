# Financial news sentiment robustness

How much do financial sentiment scores move when the same news is paraphrased? This experiment compares VADER and ProsusAI FinBERT on historical headlines, neutral paraphrases and engagement-oriented paraphrases. A separate control changes capitalization and punctuation. “Neutral” and “engagement” describe editorial instructions. Neither perceived neutrality nor reader response was measured.

Read [findings](FINDINGS.md), [methods and sources](METHODS.md), or open [the notebook](results.ipynb). The [primary results](results/human/) include aggregate CSVs and vector PDF and 300 dpi PNG figures. See the separate [formatting control](results/control/) and its [pilot](results/pilot/).

## Offline adjudication update

The main sample contains 106 pairs approved through AI-assisted human adjudication. The [joint sensitivity](results/joint/) uses 94 passing both screens. The [original automated analysis](results/paraphrase/) retains 101. See [screening disagreements](results/agreement.csv) and [matched effects](results/matched.png).

After installing dependencies, place the supplied verdict CSV at `private/headline_human_verdicts.csv` alongside the archived private review worksheet, selected rewrites, sample and control and paraphrase scores. Run `python adjudicate.py` from the root. It makes no requests, writes the private ID join to `private/joined_review.csv` and exports only aggregate results. Run `python -m pytest -q` to verify. The notebook reads public aggregates without credentials. Exact row-level replication requires the private files. A new generation cannot be substituted for reviewed text.

## Local reproduction

Use Python 3.12 from the repository root. Allow several GB for dependencies and public artifacts. In PyCharm open this folder as a project, select the virtual environment interpreter and set the working directory to the repository root. On Windows use `.venv\Scripts\activate` in cmd instead of the source command.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Linux CPU option used in this run
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q

```

The notebook works with the committed aggregates alone. Run `jupyter lab results.ipynb`. No model or network is needed for ordinary tests.

## Historical generation protocol

Skip this section for adjudication. These steps require a separate fresh working copy. They include external requests and would replace local inputs. The original run began with `python fetch.py` and `python prepare.py`.

Use only a confirmed free Groq account with no paid fallback. Set GROQ_API_KEY in your shell or a private PyCharm environment configuration. Never save it in project files. The client cannot verify billing settings. Each uncached request sends only sampled titles and opaque IDs to Groq. Repeated runs reuse exact request caches. A fresh API run may differ even at temperature zero.

```bash
python rewrite.py pilot
python audit.py pilot
# Inspect private/pilot_checked.csv before continuing
python score.py pilot
python analysis.py pilot
python validate.py pilot
python rewrite.py control --pilot-reviewed
python score.py control
python analysis.py control
python validate.py control
python review.py control

# Initial small paraphrase pilot and two refinements on the same eight titles
python paraphrase.py trial
python paraphrase.py refined
python paraphrase.py pilot3
# Compare private/*_edits.csv with original titles before proceeding
python paraphrase.py paraphrase --pilot-reviewed
python consistency.py --last-pass
python score.py paraphrase
python analysis.py paraphrase
python validate.py paraphrase
python review.py paraphrase
python matched.py
```

The formatting pilot command uses the final control protocol. Earlier experimental prompts are retained as INITIAL and SECOND in rewrite.py. Repeat the same generation command after a rate-limit stop. No provider or model fallback is implemented. Each successful request is stored under private/ with its response. The audit checkpoint is rebuilt from the cache. The paraphrase protocol requires separate generation, automated judging, repairs and rechecking. A quota stop may require resuming on another day. Do not score a partial review. For partial runs, inspect the audit row count before analysis. Validation requires the configured full sample.

With the original private cache in place, run `python replay.py` to verify generation and screening offline. The check rebuilds derived files in a temporary directory, blocks Groq calls and compares tables to the originals.

The reviewer-owned file is **private/paraphrase_review.csv**. Record pass, fail or uncertain in the verdict columns. Running consistency.py rebuilds private/paraphrase_checked.csv and leaves the review copy untouched. Archive the review copy before starting a different experiment. It contains both rewrites, ID, source metadata, flags, inclusion status and a pending human-review field. Keep annotations private. Scores and probabilities are in private/paraphrase_scores.csv. Neither model weights, headline text, source rows nor generated headlines are distributed. Preserve the private directory securely to reproduce the exact generated text. Git tracks aggregate results, figures and content-keyed AI screening notes.


For the archived automated analysis, effects.csv gives changes relative to original and engagement minus neutral. matched.csv compares the two experiments on exactly the same retained IDs. screening.csv counts flags at each stage. first_pass.csv omits pairs requiring repair. In sensitivity.csv the all scenario deliberately includes rejected outputs and should only be used to assess sensitivity. control and pilot refer to formatting throughout. The private main_* checkpoints are historical formatting outputs from before the design change.
