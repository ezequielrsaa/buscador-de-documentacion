import pytest


@pytest.mark.real_model
def test_real_model_download_is_opt_in() -> None:
    pytest.skip("Covered by an opt-in end-to-end command")
