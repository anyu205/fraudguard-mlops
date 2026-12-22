from loadtest.payloads import make_payloads
from src.serving.schemas import TransactionRequest


def test_load_test_payloads_are_valid_and_reproducible() -> None:
    payloads = make_payloads(count=200)

    for payload in payloads:
        TransactionRequest.model_validate(payload)
    assert payloads == make_payloads(count=200)
