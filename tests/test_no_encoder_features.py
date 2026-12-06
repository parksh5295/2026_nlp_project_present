"""Final design drops encoder features: fit and serve must share the same feature set."""
from csatgate.evidence import ENCODER_FEATURES, build_evidence
from csatgate.extract import heuristic_extract


def test_encoder_features_flag_is_off():
    assert ENCODER_FEATURES is False


def test_encoder_keys_absent_even_when_encoder_p_passed():
    text = "다음 중 옳은 것은?\n① 가 ② 나 ③ 다 ④ 라 ⑤ 마"
    b = build_evidence(text, heuristic_extract(text), encoder_p=0.9, knn=None)
    feats = b.to_features()
    assert not any(k.startswith("encoder") for k in feats)
    assert not any(k.startswith("src_") and "encoder" in k for k in feats)


def test_encoder_keys_absent_when_encoder_missing():
    text = "다음 중 옳은 것은?"
    b = build_evidence(text, heuristic_extract(text), encoder_p=None, knn=None)
    assert not any(k.startswith("encoder") for k in b.to_features())
