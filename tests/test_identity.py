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


def test_video_frames_are_one_fruit_per_folder():
    a, b = "Apple_Good/foto_1.jpg", "Apple_Good/foto_199.jpg"
    assert identity_key(a) == identity_key(b) != identity_key("Orange_Good/foto_1.jpg")


def test_numbered_derivatives_are_augmented_copies():
    base, copy = "banana_031.jpg", "banana_031_006.jpg"
    assert identity_key(base) == identity_key(copy) != identity_key("banana_031_006.jpeg")
    assert is_augmented(copy) and not is_augmented(base)
    capture = "Captura de pantalla 2026-06-03 113734"
    assert identity_key(capture + ".png") == identity_key(capture + "_003.png")
    assert is_augmented(capture + "_003.png") and not is_augmented(capture + ".png")


def test_photos_older_than_the_course_are_third_party():
    assert is_third_party("IMG_20230910_104306_1.jpg") and not is_third_party("IMG_20260603_104306.jpg")


def test_burst_links_poses_up_to_ten_seconds(tmp_path):
    import numpy as np
    from src.data.dedup import assign_groups
    rng, paths = np.random.default_rng(0), []
    for i in range(4):
        paths.append(tmp_path / f"{i}.png")
        imwrite(paths[-1], rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    g = assign_groups(paths, times=[0.0, 8.0, 16.0, 40.0], folders=["x"] * 4)
    assert g[0] == g[1] == g[2] != g[3]


def test_neighbors_of_other_partition_are_purged():
    df = pd.DataFrame({"source": "kaggle", "fruit": "Apple", "quality": "Premium",
                       "split": ["train", "test", "test", "val", "val"],
                       "captured_at": [0.0, 20.0, 100.0, 120.0, None]})
    out = prep.purge_neighbors(df)
    assert out["split"].tolist() == ["train", "test", "val"]
    assert out["captured_at"].iloc[1] == 100.0


def test_split_covers_each_fruit_and_keeps_copies_in_train():
    rows = [{"abs_path": f"{f}{q}{g}{'_aug_1' if g == 9 else ''}.jpg", "fruit": f, "quality": q,
             "source": "kaggle", "group_id": f"{f}{q}{g}"}
            for f in ("Apple", "Lime") for q in ("Premium", "Descarte") for g in range(10)]
    out = prep.grouped_split(pd.DataFrame(rows))
    assert (out.groupby(["fruit", "quality"])["split"].nunique() == 3).all()
    assert (out.loc[out["abs_path"].str.contains("_aug_"), "split"] == "train").all()


def test_limit_per_group_prefers_originals():
    df = pd.DataFrame({"abs_path": [f"a_aug_{i}.jpg" for i in range(30)] + ["a.jpg"], "group_id": 1})
    out = prep.limit_per_group(df, 5)
    assert len(out) == 5 and "a.jpg" in set(out["abs_path"])
