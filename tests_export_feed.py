import export_feed


def test_entries_shape():
    es = export_feed.entries()
    assert es and all({"id", "title", "domain", "status", "metric"} <= set(e) for e in es)
    assert len({e["id"] for e in es}) == len(es)
