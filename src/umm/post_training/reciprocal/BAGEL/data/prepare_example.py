"""Convert the official BAGEL T2I parquet examples to the training manifest.

PYTHONPATH=src python -m umm.post_training.reciprocal.BAGEL.data.prepare_example \
    --source output/reciprocal/bagel_example/t2i --output output/reciprocal/data
"""

import argparse
import json
from pathlib import Path


def prepare(source, output):
    import pyarrow.parquet as pq
    output = Path(output)
    (output / "images").mkdir(parents=True, exist_ok=True)
    count = 0
    with (output / "generation.jsonl").open("w", encoding="utf-8") as stream:
        for shard in sorted(Path(source).glob("*.parquet")):
            parquet = pq.ParquetFile(shard)
            for batch in parquet.iter_batches(batch_size=32, columns=["image", "captions"]):
                for row in batch.to_pylist():
                    captions = json.loads(row["captions"]) if isinstance(row["captions"], str) else row["captions"]
                    image_name = f"images/{count:08d}.image"
                    (output / image_name).write_bytes(row["image"])
                    for caption in captions.values():
                        if isinstance(caption, str) and caption.strip():
                            stream.write(json.dumps({"image": image_name, "caption": caption}, ensure_ascii=False) + "\n")
                    count += 1
    if count == 0:
        raise ValueError(f"No BAGEL parquet images found in {source}")
    print(f"Prepared {count} images: {output / 'generation.jsonl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
