# ---------------------------------------------------------------
# Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for NVAE. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import argparse
import torch
import numpy as np
import lmdb
import os

from PIL import Image


# Train/validation split used for the experiments in the paper
DEFAULT_SPLIT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'misc', 'ffhq_split.npz')


def image_path(ffhq_img_path, i):
    """Image i in a flat folder (00000.png, ...) or in the layout of the official
    FFHQ download (00000/00000.png, ..., 69000/69999.png)."""
    flat = os.path.join(ffhq_img_path, '%05d.png' % i)
    if os.path.exists(flat):
        return flat
    return os.path.join(ffhq_img_path, '%05d' % (i // 1000 * 1000), '%05d.png' % i)


def main(split, ffhq_img_path, ffhq_lmdb_path, split_file=DEFAULT_SPLIT_FILE):
    assert split in {'train', 'validation'}
    num_images = 70000
    num_train = 63000

    # create target directory
    if not os.path.exists(ffhq_lmdb_path):
        os.makedirs(ffhq_lmdb_path, exist_ok=True)

    ind_path = os.path.join(ffhq_lmdb_path, 'train_test_ind.pt')
    if split_file:
        # fixed split: image ids of the training and validation images, in LMDB order
        ind_dat = np.load(split_file)
        train_ind = ind_dat['train']
        test_ind = ind_dat['validation']
    elif os.path.exists(ind_path):
        ind_dat = torch.load(ind_path, weights_only=False)
        train_ind = ind_dat['train']
        test_ind = ind_dat['test']
    else:
        rand = np.random.permutation(num_images)
        train_ind = rand[:num_train]
        test_ind = rand[num_train:]
        torch.save({'train': train_ind, 'test': test_ind}, ind_path)

    file_ind = train_ind if split == 'train' else test_ind
    lmdb_path = os.path.join(ffhq_lmdb_path, '%s.lmdb' % split)

    # create lmdb
    env = lmdb.open(lmdb_path, map_size=int(1e12))
    count = 0
    with env.begin(write=True) as txn:
        for i in file_ind:
            im = Image.open(image_path(ffhq_img_path, i))
            im = im.resize(size=(256, 256), resample=Image.BILINEAR)
            im = np.array(im.getdata(), dtype=np.uint8).reshape(im.size[1], im.size[0], 3)

            txn.put(str(count).encode(), im)
            count += 1
            if count % 100 == 0:
                print(count)

        print('added %d items to the LMDB dataset.' % count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser('FFHQ LMDB creator. Download images1024x1024.zip from here and unzip it \n'
                                     'https://drive.google.com/drive/folders/1WocxvZ4GEZ1DI8dOz30aSj2zT6pkATYS')
    # experimental results
    parser.add_argument('--ffhq_img_path', type=str, default='/data1/datasets/ffhq/images1024x1024',
                        help='location of images from FFHQ')
    parser.add_argument('--ffhq_lmdb_path', type=str, default='/data1/datasets/ffhq/ffhq-lmdb',
                        help='target location for storing lmdb files')
    parser.add_argument('--split', type=str, default='train',
                        help='training or validation split', choices=['train', 'validation'])
    parser.add_argument('--split_file', type=str, default=DEFAULT_SPLIT_FILE,
                        help='npz file with the image ids of the train and validation splits; the default '
                             'is the split used in the paper. Pass an empty string to draw a random split.')
    args = parser.parse_args()

    main(args.split, args.ffhq_img_path, args.ffhq_lmdb_path, args.split_file)
