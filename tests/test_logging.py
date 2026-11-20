import logging

from neurogen.common.logging_utils import get_logger


def test_writes_to_file_with_standard_format(tmp_path):
    log_file = tmp_path / "logs" / "run.log"
    logger = get_logger("neurogen.test", "INFO", log_file)
    logger.info("hello %s", "world")
    logging.getLogger("neurogen.other.module").warning("from library code")
    for h in logging.getLogger("neurogen").handlers:
        h.flush()
    text = log_file.read_text()
    assert "| INFO     | neurogen.test | hello world" in text
    assert "neurogen.other.module | from library code" in text


def test_no_duplicate_handlers(tmp_path):
    log_file = tmp_path / "run.log"
    for _ in range(3):
        get_logger("neurogen.test", "INFO", log_file)
    assert len(logging.getLogger("neurogen").handlers) == 2  # console + one file


def test_level_respected(tmp_path):
    log_file = tmp_path / "run.log"
    logger = get_logger("neurogen.test", "WARNING", log_file)
    logger.info("hidden")
    logger.warning("shown")
    for h in logging.getLogger("neurogen").handlers:
        h.flush()
    text = log_file.read_text()
    assert "hidden" not in text and "shown" in text
