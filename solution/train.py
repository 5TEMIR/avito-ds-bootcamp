import argparse
import pickle
import time
from pathlib import Path

from catboost import CatBoostClassifier, Pool

from features import CAT_FEATURES, FEATURES, build_features, find_file, load_data

ITERATIONS = 363
RANDOM_SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="input")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    args = parser.parse_args()

    started = time.time()
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    device = {"task_type": "GPU", "devices": "0"} if args.device == "gpu" else {"task_type": "CPU"}

    train = load_data(find_file(args.data_dir, "train"))
    print("train", train.shape)
    train_feat, vectorizers = build_features(train)
    del train
    train_feat = train_feat[["search_id", "item_id", "target"] + FEATURES]

    active = train_feat.groupby("search_id", sort=False)["target"].transform("max") > 0
    train_feat = train_feat[active].reset_index(drop=True)
    train_feat = train_feat.sort_values("search_id", kind="stable").reset_index(drop=True)
    label = train_feat["target"].map({0: 0, 1: 1, 3: 2}).astype("int8")
    print("train rows with positives:", len(train_feat), "| active searches:", train_feat["search_id"].nunique())

    pool = Pool(train_feat[FEATURES], label=label, cat_features=CAT_FEATURES)
    model = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=ITERATIONS,
        depth=6,
        learning_rate=0.08,
        l2_leaf_reg=3.0,
        random_seed=RANDOM_SEED,
        verbose=100,
        allow_writing_files=False,
        **device,
    )
    model.fit(pool)
    model.save_model(str(model_dir / "model.cbm"))
    with open(model_dir / "vectorizers.pkl", "wb") as f:
        pickle.dump(vectorizers, f)
    print("saved", model_dir, f"in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
