from app.utils.hashing import sha256_text, sha256_bytes, new_id
from app.services.ingestion.chunker import chunk_pages
from app.services.ingestion.extractor import Page
from app.services.cache.cache_service import CacheService
from app.config import Settings
from app.services.cost.cost_service import CostService
from app.agents.router_agent import is_complex_query


def test_sha256_text_deterministic():
    assert sha256_text("hello") == sha256_text("hello")
    assert sha256_text("hello") != sha256_text("world")


def test_sha256_bytes_deterministic():
    assert sha256_bytes(b"abc") == sha256_bytes(b"abc")


def test_new_id_unique():
    assert new_id("doc") != new_id("doc")
    assert new_id("doc").startswith("doc_")


def test_chunker_respects_paragraph_boundaries():
    pages = [Page(page_number=1, text="Para one.\n\nPara two.\n\nPara three.")]
    chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=50)
    assert len(chunks) == 1
    assert "Para one." in chunks[0].text
    assert "Para three." in chunks[0].text


def test_chunker_splits_when_over_budget():
    long_para = " ".join(["word"] * 50)
    pages = [Page(page_number=1, text=f"{long_para}\n\n{long_para}\n\n{long_para}")]
    chunks = chunk_pages(pages, chunk_size=60, chunk_overlap=10)
    assert len(chunks) > 1
    for c in chunks:
        assert c.page_number == 1


def test_chunker_preserves_page_numbers():
    pages = [
        Page(page_number=1, text="First page content here."),
        Page(page_number=2, text="Second page content here."),
    ]
    chunks = chunk_pages(pages, chunk_size=800, chunk_overlap=50)
    page_numbers = {c.page_number for c in chunks}
    assert 1 in page_numbers or 2 in page_numbers


def test_cache_set_get_roundtrip():
    cache = CacheService(default_ttl_s=60)
    cache.set("key1", {"a": 1})
    assert cache.get("key1") == {"a": 1}


def test_cache_miss_returns_none():
    cache = CacheService(default_ttl_s=60)
    assert cache.get("missing") is None


def test_cache_expiry():
    cache = CacheService(default_ttl_s=0)
    cache.set("key1", "value", ttl_s=0)
    import time
    time.sleep(0.01)
    assert cache.get("key1") is None


def test_cache_hit_rate_tracking():
    cache = CacheService(default_ttl_s=60)
    cache.set("k", "v")
    cache.get("k")       # hit
    cache.get("missing")  # miss
    assert 0 < cache.hit_rate < 1


def test_cost_estimate_scales_with_tokens():
    settings = Settings(groq_input_cost_per_million=1.0, groq_output_cost_per_million=2.0)
    service = CostService(settings)
    estimate = service.estimate(input_tokens=1_000_000, output_tokens=1_000_000)
    assert estimate.input_cost_usd == 1.0
    assert estimate.output_cost_usd == 2.0
    assert estimate.total_cost_usd == 3.0


def test_cost_estimate_zero_tokens():
    settings = Settings()
    service = CostService(settings)
    estimate = service.estimate(0, 0)
    assert estimate.total_cost_usd == 0.0


def test_cost_estimate_fast_tier_uses_fast_pricing_and_model():
    settings = Settings(
        groq_input_cost_per_million=1.0, groq_output_cost_per_million=2.0,
        groq_fast_input_cost_per_million=0.05, groq_fast_output_cost_per_million=0.08,
        groq_model="main-model", groq_fast_model="fast-model",
    )
    service = CostService(settings)
    est = service.estimate(1_000_000, 1_000_000, tier="fast")
    assert est.input_cost_usd == 0.05
    assert est.output_cost_usd == 0.08
    assert est.model == "fast-model"
    main = service.estimate(1_000_000, 1_000_000, tier="main")
    assert main.model == "main-model"


def test_router_simple_lookup_goes_fast():
    assert not is_complex_query("What causes post-harvest losses?")
    assert not is_complex_query("When was the policy introduced?")
    assert not is_complex_query("How many storage facilities are listed?")


def test_router_complex_synthesis_stays_on_main():
    assert is_complex_query("Why did cold storage adoption remain low?")
    assert is_complex_query("Compare the two approaches and their trade-offs.")
    assert is_complex_query("Summarize the key findings across all documents.")


def test_router_long_or_multi_question_is_complex():
    long_q = " ".join(["word"] * 14) + "?"
    assert is_complex_query(long_q)
    assert is_complex_query("What is X? And how does it relate to Y?")
