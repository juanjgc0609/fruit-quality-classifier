import numpy as np

from src.config import QUALITY_CLASSES
from src.models.support import color_group, missing_classes, support_table


def test_green_variety_without_bad_examples_is_flagged():
    green = np.full((60, 60, 3), 255, np.uint8)
    green[10:50, 10:50] = (110, 170, 40)
    red = green.copy()
    red[10:50, 10:50] = (190, 30, 30)
    assert color_group(green) == "verde" and color_group(red) == "otro"
    n = 12
    table = support_table(["Apple"] * 5 * n, ["verde"] * 2 * n + ["otro"] * 3 * n,
                          ["Premium"] * n + ["Estándar"] * n + ["Premium"] * n + ["Estándar"] * n + ["Descarte"] * n,
                          range(5 * n))
    assert missing_classes(table, "Apple", "verde", QUALITY_CLASSES) == ["Descarte"]
    assert missing_classes(table, "Apple", "otro", QUALITY_CLASSES) == []
    assert missing_classes(None, "Apple", "verde", QUALITY_CLASSES) == []


def test_burst_counts_as_one_fruit():
    table = support_table(["Apple"] * 50, ["otro"] * 50, ["Premium"] * 50, [7] * 50)
    assert table["Apple|otro"]["Premium"] == 1
