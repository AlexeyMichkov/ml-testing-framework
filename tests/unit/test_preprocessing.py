import pytest
import sys
from pathlib import Path

# Добавляем корень проекта в sys.path для импорта ml_service
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from ml_service.preprocessing import clean_text, validate_input


class TestCleanText:
    def test_remove_extra_spaces(self):
        assert clean_text("  hello   world  ") == "hello world"

    def test_remove_special_chars(self):
        result = clean_text("hello@world#test")
        assert "@" not in result
        assert "#" not in result
        assert "hello" in result
        assert "world" in result
        assert "test" in result

    def test_punctuation_removed(self):
        result = clean_text("Hello, world!")
        assert "hello" in result
        assert "world" in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_only_spaces(self):
        assert clean_text("   ") == ""

    def test_emoji_preserved(self):
        result = clean_text("🤒🤕")
        assert "🤒" in result
        assert "🤕" in result


class TestValidateInput:
    def test_valid_input(self):
        assert validate_input("Как записаться?") is True

    def test_empty_string(self):
        assert validate_input("") is False

    def test_only_spaces(self):
        assert validate_input("   ") is False

    def test_too_long(self):
        assert validate_input("a" * 1001) is False

    def test_max_length(self):
        assert validate_input("a" * 1000) is True

    def test_emoji_valid(self):
        assert validate_input("🤒🤕") is True
