"""Unit tests for metadata validation and normalization."""

import pytest

from image_processing.exceptions import MetadataValidationError
from image_processing.metadata import (
    VALID_CATEGORIES,
    process_food_metadata,
    validate_category,
)


class TestCategoryValidation:
    """Tests for validating supported food categories (Fruits, Vegetables)."""

    def test_valid_categories_set(self):
        assert VALID_CATEGORIES == frozenset({"Fruits", "Vegetables"})

    @pytest.mark.parametrize("cat", ["Fruits", "Vegetables"])
    def test_valid_exact_categories(self, cat: str):
        validated = validate_category(cat)
        assert validated == cat

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("fruits", "Fruits"),
            ("VEGETABLES", "Vegetables"),
            ("  fruits  ", "Fruits"),
            ("vegetables", "Vegetables"),
        ],
    )
    def test_case_insensitive_categories(self, raw: str, expected: str):
        validated = validate_category(raw)
        assert validated == expected

    @pytest.mark.parametrize("unsupported", ["Meat", "Dairy", "meat", "dairy", "Seafood", "Beverages"])
    def test_unsupported_categories_raise(self, unsupported: str):
        with pytest.raises(MetadataValidationError, match="Unsupported food category"):
            validate_category(unsupported)

    def test_empty_category_raises(self):
        with pytest.raises(MetadataValidationError, match="non-empty string"):
            validate_category("")


class TestMetadataProcessing:
    """Tests for environmental and storage metadata processing."""

    def test_full_metadata_with_days(self):
        meta = process_food_metadata(
            category="fruits",
            temperature_celsius=4.5,
            storage_condition="Refrigerated",
            storage_duration_days=3.0,
        )

        assert meta["category"] == "Fruits"
        assert meta["temperature_celsius"] == 4.5
        assert meta["storage_condition"] == "Refrigerated"
        assert meta["storage_duration_days"] == 3.0
        assert meta["storage_duration_hours"] is None
        assert meta["metadata_supplied"] is True

    def test_full_metadata_with_hours(self):
        meta = process_food_metadata(
            category="vegetables",
            temperature_celsius=22.0,
            storage_condition="Room Temperature",
            storage_duration_hours=12.0,
        )

        assert meta["category"] == "Vegetables"
        assert meta["temperature_celsius"] == 22.0
        assert meta["storage_condition"] == "Room Temperature"
        assert meta["storage_duration_days"] is None
        assert meta["storage_duration_hours"] == 12.0
        assert meta["metadata_supplied"] is True

    def test_reject_both_duration_fields_simultaneously(self):
        with pytest.raises(MetadataValidationError, match="Cannot supply both"):
            process_food_metadata(
                category="Fruits",
                storage_duration_days=2.0,
                storage_duration_hours=48.0,
            )

    def test_empty_optional_metadata(self):
        meta = process_food_metadata(category="Vegetables")
        assert meta["category"] == "Vegetables"
        assert meta["temperature_celsius"] is None
        assert meta["storage_condition"] is None
        assert meta["storage_duration_days"] is None
        assert meta["storage_duration_hours"] is None
        assert meta["metadata_supplied"] is False

    def test_negative_temperature_valid_for_frozen(self):
        meta = process_food_metadata(
            category="Vegetables",
            temperature_celsius=-18.0,
            storage_condition="Frozen",
        )
        assert meta["temperature_celsius"] == -18.0

    def test_reject_unrealistic_temperature(self):
        with pytest.raises(MetadataValidationError, match="outside realistic terrestrial"):
            process_food_metadata(category="Fruits", temperature_celsius=95.0)

        with pytest.raises(MetadataValidationError, match="outside realistic terrestrial"):
            process_food_metadata(category="Fruits", temperature_celsius=-60.0)

    def test_reject_non_finite_temperature(self):
        with pytest.raises(MetadataValidationError, match="finite"):
            process_food_metadata(category="Fruits", temperature_celsius=float("nan"))

    def test_reject_negative_duration(self):
        with pytest.raises(MetadataValidationError, match="cannot be negative"):
            process_food_metadata(category="Vegetables", storage_duration_days=-1.0)

        with pytest.raises(MetadataValidationError, match="cannot be negative"):
            process_food_metadata(category="Vegetables", storage_duration_hours=-5.0)

    def test_reject_non_numeric_duration(self):
        with pytest.raises(MetadataValidationError, match="must be numeric"):
            process_food_metadata(category="Fruits", storage_duration_days="abc")  # type: ignore
