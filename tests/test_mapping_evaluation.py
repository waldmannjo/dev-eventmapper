from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from scripts.validate_phase1 import split_validation_data, run_validation


def test_description_holdout_keeps_normalized_duplicates_together():
    data = pd.DataFrame({
        "Description": ["Delivered", "DELIVERED", "Hub received", "Picked up"],
        "AEB Event Code": ["IOD", "IOD", "HIN", "PUP"],
    })
    train, validation = split_validation_data(data, test_size=0.5)
    assert len(train) + len(validation) == len(data)
    assert not (set(train.Description.str.lower()) & set(validation.Description.str.lower()))


def test_carrier_holdout_removes_description_overlap_from_training_only():
    data = pd.DataFrame({
        "Carrier": ["a", "a", "b", "b", "c", "c"],
        "Description": ["Delivered", "Hub received", "DELIVERED", "In transit", "Delivered", "Picked up"],
        "AEB Event Code": ["IOD", "HIN", "IOD", "ITR", "IOD", "PUP"],
    })
    train, validation = split_validation_data(data, group_column="Carrier", test_size=0.3)
    assert len(validation) == 2
    assert len(train) == 2
    assert not (set(train.Carrier) & set(validation.Carrier))
    assert not (set(train.Description.str.lower()) & set(validation.Description.str.lower()))


def test_missing_group_identity_is_rejected():
    data = pd.DataFrame({
        "Carrier": ["a", None], "Description": ["Delivered", "Picked up"], "AEB Event Code": ["IOD", "PUP"],
    })
    with pytest.raises(ValueError, match="group"):
        split_validation_data(data, group_column="Carrier")


def test_validation_passes_train_only_index_and_hides_truth_from_mapper():
    train = pd.DataFrame({"Description": ["Collected"], "AEB Event Code": ["PUP"]})
    validation = pd.DataFrame({
        "Carrier Event Code": ["001", "002"], "Description": ["Delivered", "At hub"],
        "AEB Event Code": ["IOD", "HIN"],
    })
    vectors = np.array([[1.0, 0.0]])
    raw_usage = {"input_tokens": 9, "output_tokens": 0, "model": "test-embedding"}
    mapped = pd.DataFrame({"final_code": ["IOD", "ARR"], "source": ["emb+ce", "llm-batch"], "needs_review": [False, True]})
    with patch("scripts.validate_phase1.embed_history_rows", return_value=(vectors, raw_usage)) as embed, \
         patch("scripts.validate_phase1.run_mapping_step4", return_value=(mapped, {})) as mapper:
        report, decisions = run_validation(Mock(), train, validation, model_name="test-model")
    assert embed.call_args.args[1] is train
    assert mapper.call_args.kwargs["history"][0] is train
    assert mapper.call_args.kwargs["history"][1] is vectors
    rows = mapper.call_args.args[1]
    assert rows.Statuscode.tolist() == ["001", "002"]
    assert "AEB Event Code" not in rows
    assert report["accuracy"] == 0.5
    assert report["review_rate"] == 0.5
    assert report["automatic_error_rate"] == 0
    assert report["history_embedding_usage"] == raw_usage
    assert decisions["expected_code"].tolist() == ["IOD", "HIN"]


def test_cached_embedding_client_sends_only_unknown_texts():
    from types import SimpleNamespace

    from backend.mapper import EMB_DIMENSIONS, EMB_MODEL
    from scripts.validate_phase1 import CachedEmbeddingClient

    api = Mock(api_key="k")
    api.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.0, 1.0])], usage=SimpleNamespace(prompt_tokens=7),
    )
    client = CachedEmbeddingClient(api, ["known"], [np.array([1.0, 0.0])])
    resp = client.embeddings.create(model=EMB_MODEL, input=["known", "new", "new"], dimensions=EMB_DIMENSIONS)
    assert api.embeddings.create.call_args.kwargs["input"] == ["new"]
    assert [list(e.embedding) for e in resp.data] == [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    assert resp.usage.prompt_tokens == 7
    assert (client.served, client.embedded, client.api_key) == (1, 1, "k")

    api.embeddings.create.reset_mock()
    resp = client.embeddings.create(model=EMB_MODEL, input=["known"], dimensions=EMB_DIMENSIONS)
    api.embeddings.create.assert_not_called()
    assert resp.usage.prompt_tokens == 0


def test_validation_passes_the_given_mapper_config():
    train = pd.DataFrame({"Description": ["Collected"], "AEB Event Code": ["PUP"]})
    validation = pd.DataFrame({"Description": ["Delivered"], "AEB Event Code": ["IOD"]})
    mapped = pd.DataFrame({"final_code": ["IOD"], "source": ["history-knn"], "needs_review": [False]})
    config = {"knn_threshold": 0.93, "max_llm_rows": 0}
    with patch("scripts.validate_phase1.embed_history_rows", return_value=(np.zeros((1, 2)), {})), \
         patch("scripts.validate_phase1.run_mapping_step4", return_value=(mapped, {})) as mapper:
        report, _ = run_validation(Mock(), train, validation, model_name="m", config=config)
    assert mapper.call_args.kwargs["config"] is config
    assert report["unreviewed_error_rate"] == 0
    assert report["per_source"]["history-knn"]["unreviewed_accuracy"] == 1.0
