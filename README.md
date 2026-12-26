# Paper alliances or real ones?

Do Israeli politicians who form a joint list come to write Facebook posts more like their partners' posts?
This repository holds the implementation and the result tables. The posts come from the
public ILElectionData collection (Schler et al., 2020), which is not included here and is never written to.

## Install

Needs [uv](https://docs.astral.sh/uv/). Versions are pinned in `uv.lock`.

    uv sync

The dataset is read from the folder `dataset` beside this repository. To use another place, set
`JOINT_LISTS_DATASET` to its path. `JOINT_LISTS_CACHE` moves the untracked embedding cache (default `cache/`).

The collection ships its files zipped. The code reads them unzipped, in this layout:

    cd dataset
    unzip -q posts/AllPosts201811_202003.csv.zip -d posts/AllPosts201811_202003.csv
    (cd comments && for z in *.zip; do unzip -q -o "$z"; done)

`uv run joint-lists posts` then reports 13,570 posts on 26 pages.

Systems: Linux and Windows on x86-64, and macOS 14 or later on Apple silicon. `torch` has no build for a Mac with an
Intel processor. No graphics card is needed; without one the language models run on the processor.

On Windows, run the commands of this file in Git Bash, which comes with Git for Windows, and first
`export PYTHONUTF8=1`. Give a path as `C:/path/to/dataset`.

The study ran on Linux. Every locked package has a build at the same version for Windows and macOS, but the code was
not run on those two systems.

## Run

| Stage | Command | What it does |
|---|---|---|
| Posts | `uv run joint-lists posts` | Loads the raw posts and reports how many there are. |
| Pairs | `uv run joint-lists pairs` | Prepares the posts and builds the pairs. Writes `results/counts.csv` (posts left after each step, near-verbatim removal included) and `results/pairs.csv` (every pair, its cells, whether it is testable and whether its two lists share a side, before near-verbatim removal). Scores nothing. |
| Recount | `uv run joint-lists recount` | Builds the same pair table on the posts that will be scored: near-verbatim copies removed and branding masked. Writes `results/pairs_masked.csv` and `results/pair_changes.csv` (every pair whose cells, sample size or testability differ from `pairs.csv`). Scores nothing. |
| Embed | `uv run joint-lists embed` | Embeds every prepared, masked post with AlephBERT, and keeps the vectors in the cache, so later stages find them there. Does the same for the posts of each check after the main run, with DictaBERT where the check says so. Downloads each model (500 MB) at first use. Uses the graphics card if there is one with room. Scores nothing. |
| First experiment | `uv run joint-lists first-experiment --workers 8` | On the development spans only, with pairs of politicians who never ally: how large a change the reading rule sees (the detection limit) and how often it calls a clear change for nothing (the false-alarm rate). Writes `results/first_experiment_limits.csv` (per sample size and number of comparison and neighbour pairs, for both spans together and for each), `first_experiment_planted.csv` (the share of trials flagged at each planted size), `first_experiment_scores.csv` (each pair's mean score per window and level) and `first_experiment_shuffled.csv` (the shuffled-label level). |
| Main run | `uv run joint-lists main-run --workers 8` | Scores every pair inside its windows and writes the tables below, over those that are there. Needs the first experiment's tables, for the detection limit. |
| Checks after the main run | `uv run joint-lists one-change "unmasked text" --workers 8` | The main run again with one setting changed, for each name under `[one_change]` in `settings.toml`: the five robustness checks (`unmasked text`, `30-day windows`, `week around the formation date left out`, `folds blocked by week`, `cross-posts kept`) and `DictaBERT`. A seventh, `hashtag markers removed`, was added after the results were known; it stands in `src/joint_lists/settings.py` (`ADDED_LATER`), because `settings.toml` was fixed before the main run. Each needs the main run's tables, and writes its own tables over those that are there. The 1,000 shuffles are left out, because they take most of the time and no part in the verdict. What each check means is in `src/joint_lists/one_change.py` and where it points. |
| Commenter overlap | `uv run joint-lists commenter-overlap` | After the main run, for the allied pairs of the two joint lists of January 2020 and their comparison pairs: the share of either page's commenters who comment on both, before and after, with and without hyperactive accounts. Takes under a minute. What counts as an account, a window and a hyperactive account is in `src/joint_lists/commenter_overlap.py`. |
| Error analysis | `uv run joint-lists error-analysis --workers 4` | After the main run: makes the main run's fits of the testable allied pairs again, stops without writing anything unless every score equals the main run's exactly, and writes the two tables for reading the errors. |

The main run's tables, each in `results/`, written as soon as it is complete. An error during the scoring or the shuffling
loses that whole step. Edit nothing in the repository while it runs.

| File | Rows |
|---|---|
| `main_run_cross_posts.csv` | Every pair and case, testable or not: the pair table, with the cross-post share before and after. |
| `main_run_scores.csv.gz` | Pair, window, dates, size, level and sample: accuracy and area under the ROC curve. Joins the pair table on pair, window, start, end and size. |
| `main_run_changes.csv` | Case, testable pair of any kind, and level: separability before and after, the change and its spread. |
| `main_run_shuffled_level.csv` | Pair, window, dates and size: the mean shuffled-label level, and whether it departs from 50%. |
| `main_run_shuffled_changes.csv.gz` | Allied pair, shuffle and classifier: the change after shuffling the before and after labels. |
| `main_run_left_out.csv` | Allied pair, politician left out and level: the comparison band without that politician. `verdict_changes` speaks of the comparison band's direction only, not of the verdict: the neighbour band is not made without a politician, and a change has to lie outside both. |
| `main_run_reading.csv` | Testable allied pair and level: the change, both bands and their widths, where the change lies among the shuffled ones, the verdict, and the detection limit for its case or the nearest one tried. The verdict, the detection limit and the false-alarm rate belong to the two classifiers together and are repeated on every level's row: read them from the `baseline` and `proposed` rows. |

Each check after the main run writes its own tables, `results/one_change_<check>_<table>`, and overwrites none. In every
row `check` names it, `setting` the one setting that differs, and `main_run_value` and `check_value` its two values.

| File | Rows |
|---|---|
| `one_change_<check>_pairs.csv` | Every pair and case, testable or not, counted anew. |
| `one_change_<check>_scores.csv.gz` | As in the main run; for folds blocked by week also the number of folds. |
| `one_change_<check>_changes.csv` | As in the main run. |
| `one_change_<check>_shuffled_level.csv` | As in the main run. With folds blocked by week the level can lie below 50% without a leak. |
| `one_change_<check>_reading.csv` | As in the main run, without the detection limit, which was measured with the main run's settings. `shuffles` and `share_shuffled_below` are empty. |
| `one_change_beside_main_run.csv` | All checks together: every allied pair that the main run or the check can test, with testability, size, numbers of reference pairs, change on both classifiers and verdict in both runs. `differences` says why a pair is not testable or has another size or other reference pairs. |

The commenter-overlap tables, also in `results/`. Counts of accounts and comments are rounded to the nearest ten and shares
to a tenth of a point, so that no count tells of a single person.

| File | Rows |
|---|---|
| `commenter_overlap_pairs.csv` | Case, pair and version (all accounts, or without hyperactive): in each window the comments and commenters of both pages, the commenters they share, the overlap and the largest overlap that the numbers of commenters allow; and the change. |
| `commenter_overlap_reading.csv` | Allied pair and version: the overlap before and after, the change, and where it lies against the middle 80% of its comparison pairs' changes. Pairs that the main run could not test are marked and have no band. A description, with no verdict. |
| `commenter_overlap_accounts.csv` | The whole collection and each list's windows, over all pages: comments, those without an identifier, accounts, and the hyperactive ones with the number of comments that makes them so. |

The error analysis's tables, for a spreadsheet program. What counts as misclassified, the order and the averaging of weights
are defined at the head of `src/joint_lists/error_analysis.py`.

| File | Rows |
|---|---|
| `error_analysis_posts.csv` | Joint list, allied pair and misclassified after-window post: politician, date and time, the samples it was drawn in, the share of them in which each classifier assigned it to the other politician, the masked text, and a column `tag`, left empty. `number` is the order to read each joint list in. |
| `error_analysis_tags.csv` | The first 20 misclassified posts of each joint list, with a tag: shared event, shared campaign message, leftover branding, short and generic, or none of the four. The tags were assigned by an AI tool. |
| `error_analysis_features.csv` | Allied pair, window, politician and rank: the baseline's most heavily weighted n-grams, with the mean weight, in how many posts of each politician they occur, and example words. `␣` is the start or end of a word. |

Tests: `uv run pytest`. Tests on the real posts are skipped, with a message, when the dataset is absent, and tests of the
language model when it has not been downloaded.

## The report's tables

| In the report | Read from `results/` | Written by |
|---|---|---|
| Table 1: testable allied pairs and their reference pairs | `pairs_masked.csv`, `main_run_reading.csv`, `main_run_changes.csv` | Recount, Main run |
| The detection limit and the false-alarm rate | `first_experiment_limits.csv`, `first_experiment_planted.csv` | First experiment |
| Table 2 and Figure 2: the main run | `main_run_reading.csv`, `main_run_changes.csv`, `main_run_cross_posts.csv` | Main run |
| Table 3: the checks | `one_change_beside_main_run.csv` | Checks after the main run |
| Table 4: tags of misclassified posts | `error_analysis_tags.csv` | Error analysis |
| Table 5: commenter overlap | `commenter_overlap_reading.csv`, `commenter_overlap_pairs.csv` | Commenter overlap |

## Running the study again

Every stage reads its inputs and writes its tables over those in `results/`. The order is: `embed`, `first-experiment`,
`main-run`, then the checks, `commenter-overlap` and `error-analysis` in any order. Every draw derives from the seed in
`settings.toml`. To see what a run changed, keep a second, untouched clone and compare the two:

    uv run python compare_runs.py /path/to/untouched/clone/results

It compares every table value by value.

| Stage | Command | Time on 20 cores and one graphics card |
|---|---|---|
| First experiment | `first-experiment --workers 8` | 14 minutes |
| Main run | `main-run --workers 10` | 43 minutes |
| Each of the seven checks | `one-change "<name>" --workers 8` | 6 to 9 minutes |
| Commenter overlap | `commenter-overlap` | under a minute |
| Error analysis | `error-analysis --workers 4` | a minute |

The language model's vectors can differ in their last digits from one computation to the next and from one machine to
another, so a few single scores of the proposed approach can differ, and on another system so can single scores of the
baseline. The error analysis stops if one score is not that of the main run's tables, so run it after a main run made
on the same machine.

## Contents

- `settings.toml`: the settings of the study, with the source of each value. A few fixed values are constants in the code
  instead: the length of the character
  n-grams by which near-verbatim copies are found (`GRAM`, 5, in `cross_posts.py`), the tokens a language model reads of a
  text (`MAX_TOKENS`, 512, in `embedder.py`), and how much the error analysis lists (`FEATURES`, `EXAMPLES` and `TO_READ`
  in `error_analysis.py`).
- `src/joint_lists/`: the implementation. `cli.py` has one command per stage.
- `data/`: data files the code reads. `sides.csv` gives each list's side in each election; its sources are in
  `checks/pm_recommendations.md`. `branding.csv` holds the names and slogans that are masked, with the rule by which a
  term enters; `branding_differences.md` says what a second, independent list changed.
- `results/`: the result tables of the study.
- `compare_runs.py`: compares the tables of a stage made again with those here.
- `checks/`: `noise_check.py` is the pilot that the baseline's settings come from, with its saved output; it takes the
  folder that contains `dataset/` as its first argument. `pm_recommendations.md` holds the sources of the side table.

Commenters appear only as totals. No commenter is named, quoted or labelled.
