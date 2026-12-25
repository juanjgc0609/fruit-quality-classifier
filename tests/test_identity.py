import pandas as pd

from src.data import preprocessing as prep
from src.data.identity import capture_family, identity_key, is_augmented, is_third_party
from src.data.io import imread, imwrite


def test_shots_of_one_fruit_share_identity():
    assert identity_key("banana_031_006.jpg") == identity_key("banana_031_000.jpg")
    assert identity_key("banana_031_006.jpg") != identity_key("banana_032_006.jpg")


def test_augmented_copies_share_identity_with_original():
    for name in ("guava_bad4_aug_7.jpg", "rotated_by_15_guava_bad4.jpg", "vertical_flip_guava_bad4.jpg"):
        assert is_augmented(name)
        assert identity_key(name) == identity_key("guava_bad4.jpg")


def test_public_images_are_not_own():
    name = "rotated_by_15_Screen Shot 2018-06-07 at 2.40.55 PM.png"
    assert is_third_party(name) and capture_family(name) == "publico_terceros"
    df = pd.DataFrame({"abs_path": [name, "foto_1.jpeg"], "source": ["propio", "propio"]})
    assert prep.relabel_third_party(df)["source"].tolist() == ["terceros", "propio"]


def test_augmented_never_evaluated():
    df = pd.DataFrame({"abs_path": ["a_aug_1.jpg", "a_aug_2.jpg", "b.jpg"],
                       "split": ["test", "train", "val"]})
    assert prep.drop_augmented_outside_train(df)["abs_path"].tolist() == ["a_aug_2.jpg", "b.jpg"]


def test_cap_keeps_groups_whole():
    df = pd.DataFrame({"fruit": "Banana", "quality": "Premium", "source": "propio",
                       "group_id": [g for g in range(10) for _ in range(5)]})
    out = prep.apply_cap(df, 20, None)
    assert len(out) == 20 and (out.groupby("group_id").size() == 5).all()


def test_non_ascii_paths(tmp_path):
    import numpy as np
    path = tmp_path / "Estándar año.png"
    imwrite(path, np.zeros((8, 8, 3), np.uint8))
    assert imread(path).shape == (8, 8, 3)


def test_fruits360_is_third_party_and_one_series():
    assert is_third_party("r1_48_100.jpg") and is_third_party("32_100.jpg")
    assert identity_key("r1_48_100.jpg") == identity_key("r1_38_100.jpg")
    assert identity_key("4545 (1).jpg") == identity_key("4545 (18).jpg")
    assert not is_third_party("banana_031_006.jpg")
