
import argparse
import io
import os
import zipfile

import cv2
import numpy as np
import pandas as pda
import webdataset as wds


def write_to_sink(sink, sample):
    sink.write(sample)


def main(opts):
    # train_set = set(pda.read_csv(os.path.join(opts.input_dir, 'train_list.txt'),
    #                              header=None, names=['idx']).idx.tolist())
    test_set = set(pda.read_csv(os.path.join(opts.input_dir, 'test_list.txt'),
                                header=None, names=['idx']).idx.tolist())

    labels = []
    for line in open(os.path.join(opts.input_dir, 'labels.txt'), 'r'):
        idx, status, _, _, x, y, w, h, label = line.strip().split(' ', 9)
        x = int(x)
        y = int(y)
        w = int(w)
        h = int(h)
        png_id, sent_id = idx.rsplit('-', 1)
        split = 'test' if png_id in test_set else 'train'
        labels.append([idx, split, png_id, sent_id, status, x, y, w, h, label])
    df_labels = pda.DataFrame(labels,
                              columns=['idx', 'split', 'png_id', 'sent_id', 'status', 'x', 'y', 'w', 'h', 'label'])

    with zipfile.ZipFile(os.path.join(opts.input_dir, 'archive.zip')) as zd:
        with wds.ShardWriter(f"{opts.output_dir}/train/%06d.tar", maxcount=opts.maxcount_per_shard) as train_sink:
            with wds.ShardWriter(f"{opts.output_dir}/test/%06d.tar", maxcount=opts.maxcount_per_shard) as test_sink:
                for f in zd.infolist():
                    with zd.open(f.filename) as fd:
                        png_id, _ = os.path.splitext(os.path.basename(f.filename))
                        imagefull = cv2.imdecode(np.frombuffer(fd.read(), np.uint8), 1)
                        for item in df_labels[df_labels.png_id == png_id].itertuples():
                            image_patch = imagefull[item.y:item.y + item.h, item.x:item.x + item.w]
                            sink = test_sink if f.filename in test_set else train_sink

                            is_success, buffer = cv2.imencode(".jpg", image_patch)

                            sample = {
                                "__key__": item.idx,
                                "jpg": io.BytesIO(buffer).getvalue(),
                                "json": {
                                    "transcript": item.operations
                                }
                            }
                            write_to_sink(sink, sample)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir',
                        default="",
                        help='JSON config files')
    parser.add_argument('--output_dir',
                        default="",
                        help='JSON config files')
    parser.add_argument('--maxcount_per_shard', type=int, default=1000, help='JSON config files')
    args = parser.parse_args()
    main(args)
