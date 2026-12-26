"""The branding mask, checked on the prepared posts that come out. The names, parties and slogans are invented."""
import csv

import pandas as pd
import pytest

from joint_lists.masking import BRANDING_FILE, Term, load_branding
from joint_lists.preparation import prepare
from synthetic import vocabulary, write_posts

BRANDING = (
    Term("דנה אלמוג", "politician"), Term("אלמוג", "politician"), Term("סמוביץ'", "politician"),
    Term("כהנוב", "politician", marked_only=True), Term("Dana Almog", "politician"), Term("دانا", "politician"),
    Term("ירוק צהוב", "party"), Term("Green Yellow", "party"), Term('חנ"ן', "party"), Term("התקווה", "party"),
    Term("כולם", "party", marked_only=True),
    Term("קודם כל אנשים", "slogan"), Term("רק ירוק צהוב", "slogan"),
    Term("כפר אלמוג", "kept"),
)
REST = "ועוד חמש מילים רגילות לגמרי כאן"


def masked(text: str, branding=BRANDING) -> str:
    """The text as preparation gives it back, with more words after it so that it is never too short to keep."""
    posts = pd.DataFrame({"post_id": ["1"], "page": "Dana", "time": pd.Timestamp("2019-01-01"),
                          "text": [f"{text} {REST}"], "media": "Photo"})
    return prepare(posts, min_words=5, cross_post_threshold=0.8, branding=branding).posts.text.item().removesuffix(REST).strip()


def test_each_category_has_one_placeholder_and_the_longest_name_wins():
    assert masked("דנה אלמוג נגד אלמוג") == "[politician] נגד [politician]"
    assert masked("מצביעים ירוק צהוב היום") == "מצביעים [party] היום"
    assert masked("אמרנו קודם כל, אנשים!") == "אמרנו [slogan]!"
    assert masked("רק ירוק צהוב") == "[slogan]"


@pytest.mark.parametrize("prefix", ["ו", "ה", "ב", "כ", "ל", "מ", "ש", "וה", "ול", "ומ", "של", "שב", "מה", "כש", "וכש",
                                    "לכש", "כשה", "ושב", "ומה", "ב-", "ל־"])
def test_a_prefixed_name_is_masked_as_surely_as_the_bare_one(prefix):
    for name, placeholder in (("אלמוג", "[politician]"), ("ירוק צהוב", "[party]"), ('חנ"ן', "[party]"),
                              ("דנה אלמוג", "[politician]")):
        assert masked(f"היום {prefix}{name} אמרו") == f"היום {placeholder} אמרו"


def test_arabic_prefixes():
    assert masked("اليوم دانا ودانا لدانا وبدانا") == "اليوم [politician] [politician] [politician] [politician]"


def test_a_name_that_starts_with_the_article_loses_it_after_a_prefix_that_absorbs_it():
    assert masked("התקווה, בתקווה, ולתקווה, מהתקווה, שבתקווה") == "[party], [party], [party], [party], [party]"
    assert masked("ב'תקווה' וגם ה'תקווה'") == "[party] וגם [party]"
    assert masked("תקווה ומתקווה ושתקווה") == "תקווה ומתקווה ושתקווה"


@pytest.mark.parametrize("spelling", ["ירוק-צהוב", "ירוק־צהוב", "ירוק – צהוב", "ירוק_צהוב", "ירוקצהוב", "ירוק\u200f צהוב",
                                      "יָרוֹק צָהוֹב", "GREEN yellow", "Green-Yellow", "חנ״ן", "חנ''ן", "חנ”ן",
                                      '"ירוק צהוב"', 'ב"ירוק צהוב"', "ל-״ירוק צהוב״",
                                      "ב'ירוק צהוב'", "ל*ירוק צהוב*"])
def test_spelling_variants(spelling):
    assert masked(f"היום {spelling} כאן") == "היום [party] כאן"


@pytest.mark.parametrize("spelling", ["סמוביץ'", "סמוביץ׳", "סמוביץ’", "סמוביץ", "לסמוביץ'"])
def test_a_geresh_may_be_written_in_any_way_or_left_out(spelling):
    assert masked(f"היום {spelling} כאן") == "היום [politician] כאן"


def test_words_that_only_contain_or_resemble_a_name_are_left():
    for text in ("אלמוגים בים", "חנן הגיע", "ירוק וגם צהוב", "danaalmogs"):
        assert masked(text) == text


def test_a_name_that_is_masked_only_where_it_is_marked_as_a_name():
    assert masked("כולם באו עם כהנוב") == "כולם באו עם כהנוב"
    assert masked('במפלגת כולם וגם "כולם"') == "במפלגת [party] וגם [party]"
    assert masked('השר כהנוב וח"כ כהנוב') == 'השר [politician] וח"כ [politician]'
    assert masked('הוא אמר "כהנוב"') == 'הוא אמר "כהנוב"'


def test_a_longer_name_of_something_else_is_kept():
    assert masked("גרים בכפר אלמוג עם אלמוג") == "גרים בכפר אלמוג עם [politician]"


def test_hashtags_links_and_mentions_are_masked_whole_with_no_list():
    assert masked("#ירוק_צהוב #vote2019 #אלמוג-עכשיו!") == "[hashtag] [hashtag] [hashtag]!"
    assert masked("vote2019# היום, פרק 12#") == "[hashtag] היום, פרק 12#"  # as written from right to left
    assert masked("אצל\u2066@DanaAlmog\u2069") == "אצל\u2066[mention]\u2069"
    assert masked("#\u200fירוק") == "[hashtag]"
    assert masked("@dana.almog כתבה") == "[mention] כתבה"
    assert masked("www.green-yellow.co.il וגם bit.ly/2xYz וגם dana@almog.org.il") == "[link] וגם [link] וגם [link]"
    assert masked("לפרטים https://example.org/אלמוג כאן") == "לפרטים כאן"  # the first step removes it


def test_masking_changes_only_the_text():
    posts = pd.concat([write_posts(page, [*vocabulary(1), "אלמוג", "#אלמוג"], "2019-01-01", "2019-02-01", 40, length=(3, 8))
                       for page in ("Dana", "Omer")], ignore_index=True)
    # Alike only once masked, so neither may be taken for a copy of the other.
    alike = pd.DataFrame({"post_id": ["x", "y"], "page": ["Dana", "Omer"], "time": pd.Timestamp("2019-01-05"), "media": "Photo",
                          "text": ["#אחת #שתיים #שלוש #ארבע #חמש", "#שש #שבע #שמונה #תשע #עשר"]})
    posts = pd.concat([posts, alike, alike.assign(post_id=["v", "w"], text="אלמוג " + REST)], ignore_index=True)
    plain, hidden = (prepare(posts, min_words=5, cross_post_threshold=0.8, branding=branding) for branding in (None, BRANDING))
    pd.testing.assert_frame_equal(plain.counts, hidden.counts)
    pd.testing.assert_frame_equal(plain.cross_posts, hidden.cross_posts)
    pd.testing.assert_frame_equal(plain.posts.drop(columns="text"), hidden.posts.drop(columns="text"))
    assert hidden.posts.set_index("post_id").text["x"] == " ".join(["[hashtag]"] * 5)
    assert not hidden.posts.text.str.contains("אלמוג").any()


LISTS = """כחול לבן, חוסן לישראל, תל"ם, יש עתיד, המחנה הדמוקרטי, ישראל דמוקרטית, מרצ, התנועה הירוקה, ימינה, הימין החדש,
איחוד מפלגות הימין, הבית היהודי, האיחוד הלאומי, העבודה-גשר-מרצ, העבודה, גשר"""
PARTNERS = """בני גנץ, יעלון, לפיד, אהוד ברק, זנדברג, הורוביץ, סתיו שפיר, שקד, בנט, סמוטריץ', רפי פרץ, עמיר פרץ, אורלי לוי-אבקסיס,
שמולי, מרב מיכאלי"""


def test_the_branding_list_covers_the_five_joint_lists_and_the_politicians_of_the_allied_pairs():
    terms = load_branding()
    assert set(masked(LISTS, terms).split(", ")) == {"[party]"}
    assert set(masked(PARTNERS, terms).split(", ")) == {"[politician]"}
    assert masked("כולנו יחד בבני ברק, מול משרד העבודה", terms) == "כולנו יחד בבני ברק, מול משרד העבודה"
    assert masked("מפלגת כולנו והשרה רגב", terms) == "מפלגת [party] והשרה [politician]"


def test_every_row_of_the_branding_list_says_how_it_qualifies():
    with BRANDING_FILE.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(line for line in file if not line.startswith("#")))
    for row in rows:
        allowed = {"politician": {"name", "nickname"}, "party": {"name", "nickname"}, "slogan": {"slogan"}, "kept": {"not branding"}}
        assert row["qualification"] in allowed[row["category"]] and row["masked"] in ("always", "marked"), row
        assert row["of"] and (row["category"] != "slogan" or row["source"].startswith("https://")), row
