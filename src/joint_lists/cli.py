"""One command per stage: `uv run joint-lists <stage>`."""
import argparse
import time

import pandas as pd

from .commenter_overlap import commenter_overlap, pairs_of_the_main_run
from .embedder import language_model
from .error_analysis import run_error_analysis
from .first_experiment import mock_plan, run_first_experiment
from .main_run import main_run
from .one_change import one_change
from .outputs import write_table
from .trials import BOTH
from .paths import cache_dir, dataset_dir
from .plan import STUDY_PLAN
from .preparation import prepare, prepare_as_set
from .raw_comments import load_comments
from .raw_posts import load_raw_posts
from .recount import changes
from .settings import Settings, load_settings

def posts(args: argparse.Namespace) -> None:
    """Load the raw posts and report how many there are."""
    table = load_raw_posts()
    print(f"dataset: {dataset_dir()}")
    print(f"{len(table):,} posts on {table.page.nunique()} pages, {table.post_id.nunique():,} unique post IDs")


def pairs(args: argparse.Namespace) -> None:
    """Write the count table of all steps, and the pair table before near-verbatim removal and masking. Nothing is scored."""
    raw, settings = load_raw_posts(), load_settings().study
    counts = prepare(raw, min_words=settings.min_words, cross_post_threshold=settings.cross_post_threshold, branding=None).counts
    table = _pairs_before_masking(raw, settings)
    print(counts.to_string(index=False))
    print()
    print(table.groupby(["joint_list", "case", "kind"], sort=False).testable.agg(pairs="size", testable="sum").to_string())
    for name, content in (("counts", counts), ("pairs", table)):
        print(f"wrote {write_table(content, name)}")


def _pairs_before_masking(raw: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """The pair table on the posts that the first four steps leave: near-verbatim copies still in, and unmasked."""
    prepared = prepare(raw, min_words=settings.min_words, cross_post_threshold=None, branding=None)
    return STUDY_PLAN.pair_table(prepared.posts, settings)


def recount(args: argparse.Namespace) -> None:
    """Rebuild the pair table on masked posts without near-verbatim copies, and list what that changed. Nothing is scored."""
    raw, settings = load_raw_posts(), load_settings().study
    earlier = _pairs_before_masking(raw, settings)
    now = STUDY_PLAN.pair_table(prepare_as_set(raw, settings).posts, settings)
    changed = changes(earlier, now)
    lost = changed[(changed.kind == "allied") & changed.testable & ~changed.testable_now]
    print(changed[changed.kind == "allied"].drop(columns=["kind", "joint_list"]).to_string(index=False))
    print(f"\nallied pairs no longer testable: {', '.join(lost.case) or 'none'}")
    for name, content in (("pairs_masked", now), ("pair_changes", changed)):
        print(f"wrote {write_table(content, name)}")


def embed(args: argparse.Namespace) -> None:
    """Embed every prepared post that the cache does not hold yet, for the main run and for each check after it, downloading a language model at first use. Nothing is scored."""
    file, raw, done = load_settings(), load_raw_posts(), set()
    for name, settings in {"main run": file.study, **file.one_change}.items():
        texts_differ_by = settings.mask_branding, settings.remove_cross_posts, settings.language_model, settings.hashtag_marker
        if texts_differ_by in done:
            continue
        done.add(texts_differ_by)
        texts, start = list(prepare_as_set(raw, settings).posts.text), time.perf_counter()
        vectors = language_model(settings.language_model)(texts)
        print(f"{name}: {len(vectors):,} posts, {vectors.shape[1]} numbers each, in {time.perf_counter() - start:.0f} s", flush=True)
    print(f"cache: {cache_dir()}")


def first_experiment(args: argparse.Namespace) -> None:
    """Measure the detection limit and the false-alarm rate on the development spans, with pairs that never ally."""
    file, start = load_settings(), time.perf_counter()
    posts = prepare_as_set(load_raw_posts(), file.study).posts
    done = run_first_experiment(posts, mock_plan(posts, file), file, language_model(file.study.language_model), workers=args.workers)
    shown = done.limits.drop(columns=["trials", "supplied_by", "same_side_pairs"])
    for title, table in (("Shuffled level", done.shuffled), ("Detection limits and false alarms", shown[shown["span"] == BOTH])):
        print(f"{title}\n{table.to_string(index=False)}\n")
    for name, table in (("scores", done.scores), ("limits", done.limits), ("shuffled", done.shuffled),
                        ("planted", done.shares[done.shares["span"] == BOTH])):
        print(f"wrote {write_table(table, f'first_experiment_{name}')}")
    print(f"{time.perf_counter() - start:.0f} s")


def main_stage(args: argparse.Namespace) -> None:
    """The main run: every pair scored inside its windows. Needs the first experiment's tables. See main_run.py."""
    main_run(args.workers)


def one_change_stage(args: argparse.Namespace) -> None:
    """A check after the main run: the main run again with the one setting changed that settings.toml names. Needs the main run's tables. See one_change.py."""
    one_change(args.check, args.workers)


def error_stage(args: argparse.Namespace) -> None:
    """List the misclassified after-window posts and the baseline's heaviest features. Needs the main run's tables. See error_analysis.py."""
    run_error_analysis(args.workers)


def commenters(args: argparse.Namespace) -> None:
    """Commenter overlap before and after, for the two lists of January 2020, with and without hyperactive accounts. Totals only."""
    file = load_settings()
    found = commenter_overlap(load_comments(), pairs_of_the_main_run(), hyperactive_share=file.commenter_overlap.hyperactive_share,
                              band=file.study.band, percentile_method=file.study.percentile_method)
    print(found.accounts.to_string(index=False))
    print(f"\n{found.reading.drop(columns=['joint_list', 're_alliance', 'pair']).to_string(index=False)}\n")
    for name, table in (("pairs", found.pairs), ("reading", found.reading), ("accounts", found.accounts)):
        print(f"wrote {write_table(table, f'commenter_overlap_{name}')}")


STAGES = {"posts": posts, "pairs": pairs, "recount": recount, "embed": embed, "first-experiment": first_experiment,
          "main-run": main_stage, "commenter-overlap": commenters,
          "error-analysis": error_stage, "one-change": one_change_stage}


def main() -> None:
    parser = argparse.ArgumentParser(prog="joint-lists", description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, run in STAGES.items():
        stage = stages.add_parser(name, help=run.__doc__)
        stage.set_defaults(run=run)
        if run is one_change_stage:
            stage.add_argument("check", help="its name in settings.toml, for example \"unmasked text\"")
        if run in (first_experiment, main_stage, error_stage, one_change_stage):
            stage.add_argument("--workers", type=int, default=1, help="processes that score; the tables are the same for any number")
    args = parser.parse_args()
    args.run(args)
