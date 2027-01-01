"""Claim checking: the number check, citation numbers, and reading the full passage."""

from citewright.retrieve import Passage
from citewright.verify import Claim, Verdict, check_claim, missing_numbers

PASSAGES = [Passage("1", "EDSR", "Results", 5, "EDSR reaches 34.65 dB on Set5 with 43M weights", 1)]


def test_missing_numbers():
    assert missing_numbers("It reaches 34.65 dB on Set5", PASSAGES[0].text) == []
    assert missing_numbers("It reaches 35.10 dB on Set14", PASSAGES[0].text) == ["35.10"]
    assert missing_numbers("It has 1,000 layers", "a network of 1000 layers") == []


def test_invented_number_is_caught_without_the_llm(fake_llm):
    llm = fake_llm({})  # it has no replies, so any LLM call would fail the test
    checked = check_claim(Claim(text="EDSR reaches 40.0 dB", citations=[1]), PASSAGES, llm)
    assert not checked.supported and llm.asked == []


def test_claim_citing_a_passage_that_does_not_exist(fake_llm):
    checked = check_claim(Claim(text="EDSR is good", citations=[7]), PASSAGES, fake_llm({}))
    assert not checked.supported and checked.citations == []


def test_verifier_reads_the_whole_passage(fake_llm):
    # The fact sits after 2,000 characters; version 1's critic saw only the first 200.
    long = Passage("1", "T", "S", 1, "x " * 1000 + "the final fact", 1)
    llm = fake_llm({"Verdict": Verdict(reason="stated", supported=True)})
    assert check_claim(Claim(text="The final fact", citations=[1]), [long], llm).supported
    assert "the final fact" in llm.asked[0][1]


def test_markers_and_section_numbers_are_not_evidence(fake_llm):
    # "1" is only in the [1] marker, and "3.2" only in the heading. No LLM reply is set, so the
    # number check must refuse both on its own.
    passage = Passage("1", "EDSR", "3.2. Network", 1, "EDSR stacks residual blocks", 1)
    for text in ("EDSR has 1 residual block", "EDSR gains 3.2 dB"):
        assert not check_claim(Claim(text=text, citations=[1]), [passage], fake_llm({})).supported


def test_numbers_in_a_title_or_table_query_are_evidence(fake_llm):
    llm = fake_llm({"Verdict": Verdict(reason="stated", supported=True)})
    table = Passage("papers table", "Papers table", "SELECT name WHERE year > 2020", 0, "VRT", 1)
    assert check_claim(Claim(text="VRT is newer than 2020", citations=[1]), [table], llm).supported
