import argparse
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from features import CAT_FEATURES, FEATURES, build_features, find_file, load_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="input")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--packer", default="input/pack_submission.py")
    args = parser.parse_args()

    started = time.time()
    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(model_dir / "vectorizers.pkl", "rb") as f:
        vectorizers = pickle.load(f)

    test = load_data(find_file(data_dir, "test"))
    print("test", test.shape)
    test_feat, _ = build_features(test, vectorizers)
    del test
    test_feat = test_feat.sort_values("search_id", kind="stable").reset_index(drop=True)

    model = CatBoostClassifier()
    model.load_model(str(model_dir / "model.cbm"))
    proba = model.predict_proba(Pool(test_feat[FEATURES], cat_features=CAT_FEATURES))
    score = proba[:, 1] + 3 * proba[:, 2]

    submission = output_dir / "submission.csv"
    pd.DataFrame({
        "search_id": test_feat["search_id"],
        "item_id": test_feat["item_id"],
        "score": score,
    }).to_csv(submission, index=False)
    assert np.isfinite(score).all() and len(score) == len(test_feat)
    print("saved", submission, len(score), "rows")

    packer = Path(args.packer)
    if not packer.exists():
        print("pack_submission.py не найден, упакуйте submission.csv вручную")
        return
    packed = output_dir / "submission-top10.txt"
    packed.unlink(missing_ok=True)
    subprocess.run([
        sys.executable, str(packer), str(submission),
        "--candidates", str(find_file(data_dir, "test")),
        "--output", str(packed),
    ], check=True)
    print("saved", packed, f"in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
