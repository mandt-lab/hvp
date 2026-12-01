#this is multi-worker compatible LMDB dataset loader
import io, os, lmdb, numpy as np
from PIL import Image
from torch.utils.data import Dataset

class LMDBDataset(Dataset):
    def __init__(self, root, name="", split="train",
                 transform=None, decode_key=False, is_encoded=False):
        self.name = name
        self.transform = transform
        self.split = split
        self.is_encoded = is_encoded
        self.decode_key = decode_key

        if self.split == "train":
            self.lmdb_path = os.path.join(root, "train.lmdb")
        elif self.split == "val":
            self.lmdb_path = os.path.join(root, "validation.lmdb")
        else:
            self.lmdb_path = f"{root}.lmdb"

        # Do NOT open the env here; workers must open their own handle
        self.env = None         # opened lazily in __getitem__
        self.keys = None        # lazily loaded if decode_key=True
        self._length = None     # cached length (int)

    def _open_env(self):
        if self.env is None:
            self.env = lmdb.open(
                self.lmdb_path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=2048,   # many workers/ranks can read concurrently
            )
            if self.decode_key and self.keys is None:
                # Load keys once per worker process
                self.keys = []
                with self.env.begin(write=False) as txn:
                    for k, _ in txn.cursor():
                        self.keys.append(k)

    def __len__(self):
        # Compute length without storing an env on self (avoid pickling it)
        if self._length is None:
            env = lmdb.open(
                self.lmdb_path, readonly=True,
                lock=False, readahead=False, meminit=False, max_readers=16
            )
            with env.begin() as txn:
                self._length = txn.stat()["entries"]
            env.close()
        return self._length

    def _key_for_index(self, index):
        if self.decode_key:
            if self.keys is None:
                self._open_env()
            return self.keys[index]
        else:
            return str(index).encode()

    def __getitem__(self, index):
        self._open_env()
        with self.env.begin(write=False, buffers=True) as txn:
            key = self._key_for_index(index)
            data = txn.get(key)
            if data is None:
                raise ValueError(f"Key {key} not found in LMDB")

            if self.is_encoded:
                img = Image.open(io.BytesIO(data)).convert("RGB")
            else:
                # faster than np.asarray(bytes, dtype=...) for raw bytes
                arr = np.frombuffer(data, dtype=np.uint8)
                size = int((arr.size // 3) ** 0.5)
                img = Image.fromarray(arr.reshape(size, size, 3), mode="RGB")

        if self.transform is not None:
            img = self.transform(img)
        return img, 0, {"index": index}

    # Extra safety: strip env on pickling if something created it earlier
    def __getstate__(self):
        state = self.__dict__.copy()
        state["env"] = None
        return state

    def __del__(self):
        try:
            if self.env is not None:
                self.env.close()
        except Exception:
            pass