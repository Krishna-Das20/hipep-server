"""Hidden grading tests for the inventory task (not shown to the model)."""
import pytest
from inventory import Inventory


def test_add_count():
    inv = Inventory()
    inv.add("apple", 3); inv.add("apple", 2); inv.add("pear", 1)
    assert inv.count("apple") == 5 and inv.count("pear") == 1 and inv.count("kiwi") == 0


def test_remove_and_errors():
    inv = Inventory()
    inv.add("apple", 3)
    inv.remove("apple", 2)
    assert inv.count("apple") == 1
    with pytest.raises(ValueError):
        inv.remove("apple", 5)
    with pytest.raises(ValueError):
        inv.remove("kiwi", 1)
    with pytest.raises(ValueError):
        inv.add("apple", 0)
    with pytest.raises(ValueError):
        inv.add("apple", -1)


def test_remove_to_zero_drops_item():
    inv = Inventory()
    inv.add("apple", 2); inv.remove("apple", 2)
    assert inv.count("apple") == 0 and inv.total_items() == 0 and inv.most_stocked(5) == []


def test_total_and_most_stocked():
    inv = Inventory()
    for name, q in [("b", 5), ("a", 5), ("c", 9), ("d", 1)]:
        inv.add(name, q)
    assert inv.total_items() == 20
    assert inv.most_stocked(3) == [("c", 9), ("a", 5), ("b", 5)]
    assert inv.most_stocked(10) == [("c", 9), ("a", 5), ("b", 5), ("d", 1)]
    assert inv.most_stocked(0) == []
