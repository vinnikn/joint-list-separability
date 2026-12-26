"""The embedder of the proposed approach: its cache, on a stand-in for the language model, and the model itself."""
import gc
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pytest

from joint_lists import embedder
from joint_lists.embedder import cached, language_model, snapshot
from joint_lists.settings import LanguageModel, load_settings

TEXTS = ["שלום לכולם", "ערב טוב", "בוקר טוב לכם", "שלום לכולם"]


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("JOINT_LISTS_CACHE", str(tmp_path / "cache"))


class Unsteady:
    """A stand-in whose vector for a text is another one each time it is asked, and which remembers what it was asked."""

    def __init__(self):
        self.asked = []

    def __call__(self, texts):
        self.asked += texts
        return np.random.default_rng().normal(size=(len(texts), 8)).astype(np.float32)


def test_a_text_is_embedded_once_and_has_exactly_the_same_vector_ever_after():
    first, second = Unsteady(), Unsteady()
    vectors = cached(first, "model", "revision")(TEXTS)
    assert vectors.shape == (4, 8) and vectors.dtype == float
    np.testing.assert_array_equal(vectors[0], vectors[3])
    assert sorted(first.asked) == sorted(set(TEXTS))

    again = cached(second, "model", "revision")(["חדש", *reversed(TEXTS)])
    np.testing.assert_array_equal(again[1:], vectors[::-1])
    assert second.asked == ["חדש"]


@pytest.mark.parametrize("identity", [("other model", "revision"), ("model", "other revision"), ("model", "revision", "more")])
def test_another_model_revision_or_setting_has_vectors_of_its_own(identity):
    vectors = cached(Unsteady(), "model", "revision")(TEXTS)
    other = Unsteady()
    assert not np.any(cached(other, *identity)(TEXTS) == vectors)
    assert len(other.asked) == 3


def test_no_texts_give_no_rows():
    assert len(cached(Unsteady(), "model", "revision")([])) == 0


def test_an_interrupted_run_keeps_what_it_embedded():
    class Interrupted(Unsteady):
        def __call__(self, texts):
            if self.asked:
                raise KeyboardInterrupt
            return super().__call__(texts)

    texts = [f"פוסט מספר {i}" for i in range(100)]
    first, second = Interrupted(), Unsteady()
    with pytest.raises(KeyboardInterrupt):
        cached(first, "model", "revision")(texts)
    cached(second, "model", "revision")(texts)
    assert first.asked and sorted(first.asked + second.asked) == sorted(texts)


def embed_many(_):
    return cached(Unsteady(), "model", "revision")([f"פוסט מספר {i}" for i in range(400)])


def test_processes_that_embed_the_same_texts_at_once_get_the_same_vectors():
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        first, *others = pool.map(embed_many, range(4))
    for other in others:
        np.testing.assert_array_equal(first, other)


# From here on the tests need the language model itself. They are skipped when it has not been downloaded.

ALEPHBERT = load_settings().study.language_model
needs_model = pytest.mark.language_model


@pytest.fixture(scope="module")
def alephbert():
    """The folder with AlephBERT's files."""
    folder = snapshot(ALEPHBERT.name, ALEPHBERT.revision, download=False)
    if folder is None:
        pytest.skip(f"{ALEPHBERT.name} is not in the local Hugging Face cache; `uv run joint-lists embed` downloads it")
    return folder


SHORT, LONG = "שלום לכולם וערב טוב", " ".join(["הממשלה תביא את התקציב לאישור הכנסת"] * 40)


@needs_model
def test_a_post_is_the_mean_of_its_last_layer_token_vectors(alephbert):
    """Against the model run on the one text, which has no padding, on the processor."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    with torch.inference_mode():
        expected = AutoModel.from_pretrained(alephbert)(
            **AutoTokenizer.from_pretrained(alephbert)(SHORT, return_tensors="pt")).last_hidden_state[0].mean(0)
    np.testing.assert_allclose(language_model(ALEPHBERT)([SHORT])[0], expected, atol=1e-4)


@needs_model
def test_a_vector_does_not_depend_on_the_other_texts_of_the_batch(alephbert, tmp_path, monkeypatch):
    together = language_model(ALEPHBERT)([LONG, SHORT])
    monkeypatch.setenv("JOINT_LISTS_CACHE", str(tmp_path / "another cache"))
    alone = language_model(ALEPHBERT)([SHORT])
    np.testing.assert_allclose(together[1], alone[0], atol=1e-4)
    assert np.abs(together[1] - together[0]).max() > 0.1


@needs_model
def test_only_the_start_of_a_text_too_long_for_the_model_counts(alephbert):
    long = " ".join(["שלום"] * 600)
    vectors = language_model(ALEPHBERT)([long, long + " הממשלה", "הממשלה " + long])
    np.testing.assert_allclose(vectors[0], vectors[1], atol=1e-4)
    assert np.abs(vectors[0] - vectors[2]).max() > 0.01


@needs_model
def test_a_card_without_room_gives_way_to_the_processor(alephbert, tmp_path, monkeypatch, capsys):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("no graphics card")
    vectors = language_model(ALEPHBERT)([SHORT, LONG])
    monkeypatch.setenv("JOINT_LISTS_CACHE", str(tmp_path / "another cache"))
    monkeypatch.setattr(embedder, "CARD_MEMORY", 50 * 2**20)
    gc.collect()
    torch.cuda.empty_cache()  # what the models before this one held would be used again, past the limit
    np.testing.assert_allclose(language_model(ALEPHBERT)([SHORT, LONG]), vectors, atol=1e-4)
    assert "on the processor" in capsys.readouterr().out


def test_a_revision_that_can_move_is_refused():
    with pytest.raises(ValueError, match="commit"):
        language_model(LanguageModel("onlplab/alephbert-base", "main"))
