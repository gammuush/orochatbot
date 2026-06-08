import pytest
from app.preprocessing.normalizer import AfaanOromoNormalizer
from app.preprocessing.tokenizer import AfaanOromoTokenizer
from app.preprocessing.pipeline import PreprocessingPipeline


def test_normalizer():
    normalizer = AfaanOromoNormalizer(lowercase=True)
    
    # Test unicode normalization & double spacing
    raw_text = "Akkam   jirta?   Maaloo   dhuftee..."
    normalized = normalizer.normalize(raw_text)
    
    assert "  " not in normalized
    assert normalized.endswith("...")
    assert "akkam" in normalized


def test_digraph_awareness():
    tokenizer = AfaanOromoTokenizer()
    
    # Analyze word with digraph
    word_info = tokenizer.analyze_morphology("dhufe")
    assert word_info["has_digraph"] is True
    assert "dh" in word_info["digraphs_found"]


def test_morphology_suffixes():
    tokenizer = AfaanOromoTokenizer()
    
    # Suffix matching
    word_info = tokenizer.analyze_morphology("barattoota")
    assert word_info["suffix"] == "oota"
    assert word_info["stem"] == "baratt"


def test_preprocessing_pipeline():
    pipeline = PreprocessingPipeline()
    result = pipeline.preprocess_single("Akkam jirtu barattoota?")
    
    assert result["original"] == "Akkam jirtu barattoota?"
    assert len(result["tokens"]) > 0
    assert len(result["morphology"]) > 0
