"""CIFAR-10 W6A6 reference. Packed 6-bit weights, 64-level activations, FP32 math."""

from functools import partial

import lowbit

prepare_int6 = partial(lowbit.prepare, bits=6)
pack_int6 = partial(lowbit.pack, bits=6)
load_int6 = partial(lowbit.load, bits=6)


if __name__ == "__main__":
    from finetune import main
    main(bits=6)
