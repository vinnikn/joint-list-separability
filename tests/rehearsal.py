"""The whole main-run command on invented posts under invented names, in a temporary repository with its own code.

The code is a copy in which every politician of the study plan has an invented name. The posts have ids like those of
real posts. Everything else is the command as it is, started as a user starts it.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from joint_lists.paths import REPO
from joint_lists.raw_posts import POSTS_FILE
from small_repository import make_repository
from synthetic import vocabulary, write_posts

REAL_PAGES = (  # every page of the dataset
    "Amir Peretz", "Aryeh Deri", "Avi Gabbay", "Avigdor Liberman", "Ayelet Shaked", "Ayman Odeh", "Benjamin Netanyahu",
    "Benny Gantz", "Bezazel Smotrich", "Ehud Barak", "Gabi Ashkenazi", "Itamar Ben-Gvir", "Itzik Shmuli",
    "Merav Michaeli", "Miri Regev", "Moshe Bogie Ya'alon", "Moshe Feiglin", "Moshe kahalon", "Naftali Bennett",
    "Nitzan Horowitz", "Orly Levy-Abkasis", "Rafi Peretz", "Stav Shaffir", "Tamar Zandberg", "Tzipi Livni", "Yair Lapid")
INVENTED = {page: f"Politician {number:02}" for number, page in enumerate(sorted(REAL_PAGES), 1)}

# In place of AlephBERT: a text is the mean of its words' vectors. Appended to the copy of embedder.py.
STAND_IN = '''

def language_model(model):
    known = {}

    def vector(word):
        if word not in known:
            known[word] = np.random.default_rng(list(word.encode())).normal(size=64)
        return known[word]

    def embed(texts):
        return np.array([np.mean([vector(word) for word in text.split()], axis=0) for text in texts])
    embed.model = model
    return embed
'''


def make_rehearsal(root: Path, posts: pd.DataFrame, stand_in: bool = True, broken: str = "") -> Path:
    """The repository in root/repository, and the posts as a dataset in root/dataset.

    `broken` is appended to the copy of study.py.
    """
    repository = root / "repository"
    repository.mkdir()
    shutil.copytree(REPO / "src", repository / "src", ignore=shutil.ignore_patterns("__pycache__"))
    plan = repository / "src/joint_lists/plan.py"
    text = plan.read_text(encoding="utf-8")
    for page, name in INVENTED.items():
        text = text.replace(f'"{page}"', f'"{name}"')
    plan.write_text(text, encoding="utf-8")
    if stand_in:
        with (repository / "src/joint_lists/embedder.py").open("a", encoding="utf-8") as file:
            file.write(STAND_IN)
    with (repository / "src/joint_lists/study.py").open("a", encoding="utf-8") as file:
        file.write(broken)
    loaded = python(root, "-c", "import joint_lists; print(joint_lists.__file__)").stdout
    assert loaded.startswith(str(repository)), f"the rehearsal would run other code than its own: {loaded}"
    make_repository(repository)
    file = root / "dataset" / POSTS_FILE
    file.parent.mkdir(parents=True)
    pd.DataFrame({"Post_ID": [str(10**11 + i) for i in range(len(posts))], "PageName": posts.page.map(INVENTED),
                  "Date": posts.time.dt.strftime("%b %d, %Y @ %H:%M:%S.%f").str[:-3], "Data": posts.text.replace("", "No Text"),
                  "Contain": posts.media}).to_csv(file, index=False)
    return repository


def python(root: Path, *args: str) -> subprocess.CompletedProcess:
    """Python on the repository's own code and the invented dataset."""
    environment = os.environ | {"PYTHONPATH": str(root / "repository/src"), "JOINT_LISTS_DATASET": str(root / "dataset"),
                                "JOINT_LISTS_CACHE": str(root / "cache")}
    return subprocess.run([sys.executable, *args], cwd=root / "repository", env=environment, capture_output=True, text=True)


def command(root: Path, *args: str) -> subprocess.CompletedProcess:
    return python(root, "-c", "from joint_lists.cli import main; main()", *args)


def written(pages: list[str], dates: list[tuple[str, str, int]], words: int = 300) -> pd.DataFrame:
    """Posts by each of the pages, named as in the study plan, in each of the stretches (first day, day after the last,
    number of posts). The pages share many words; the first two also share a post, and one post has no text."""
    everyone = vocabulary(0, words)
    posts = pd.concat([write_posts(page, everyone + vocabulary(number, words // 3), start, end, n, length=(5, 25))
                       for number, page in enumerate(pages, 1) for start, end, n in dates], ignore_index=True)
    first, second = (np.flatnonzero(posts.page == page)[-1] for page in pages[:2])
    posts.loc[second, "text"] = posts.text[first]
    posts.loc[np.flatnonzero(posts.page == pages[0])[0], "text"] = ""
    return posts
