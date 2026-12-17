from aprag.corpus import build_chunks, load_paragraphs, parse_articles, strip_amendment_notes


def test_all_articles_parsed_including_2026_amendments():
    numbers = [a.number for a in parse_articles(load_paragraphs())]
    assert numbers[0] == "1"
    assert numbers[-1] == "Anexo"
    for added in ("25-A", "25-B", "27-A", "27-B"):
        assert added in numbers
    assert len(numbers) == 50  # 45 articles + 4 added in 2026 + the annex
    assert len(numbers) == len(set(numbers))


def test_article_text_and_structure():
    arts = {a.number: a for a in parse_articles(load_paragraphs())}
    assert "quatro horas" in arts["21"].text
    assert "Assistência Material" in arts["27"].section
    assert "20.000" in arts["Anexo"].text and "50.000" in arts["Anexo"].text
    # The signature block and the preamble are not part of any article.
    assert all("Diretor-Presidente" not in a.text for a in arts.values())
    assert "RESOLVE:" not in arts["1"].text


def test_chunks_are_unique_bounded_and_carry_the_article_header():
    chunks = build_chunks()
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert max(len(c.text) for c in chunks) < 1000
    for c in chunks:
        label = "Anexo" if c.article == "Anexo" else f"Art. {c.article}"
        assert c.text.startswith(f"Resolução ANAC nº 400/2016, {label}")


def test_long_articles_repeat_the_caput_in_every_part():
    parts = [c for c in build_chunks() if c.article == "27"]
    assert len(parts) > 1
    assert all("assistências materiais" in p.text for p in parts)


def test_amendment_notes_are_stripped_only_from_the_embedded_text():
    line = "II - alimentação adequada (Redação dada pela Resolução nº 813, de 23.09.2026)"
    assert strip_amendment_notes(line) == "II - alimentação adequada"
    assert strip_amendment_notes("I - (Revogado pela Resolução nº 813, de 23.09.2026)") == "I - (revogado)"
    chunk = next(c for c in build_chunks() if c.chunk_id == "art-27#1")
    assert "Redação dada" in chunk.text
    assert "Redação dada" not in chunk.embed_text
