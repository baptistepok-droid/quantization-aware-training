"""CIFAR-10 W4A4 reference. Packed 4-bit weights, 16-level activations, FP32 math."""

from functools import partial

import lowbit

prepare_int4 = partial(lowbit.prepare, bits=4)
pack_int4 = partial(lowbit.pack, bits=4)
load_int4 = partial(lowbit.load, bits=4)


if __name__ == "__main__":
    from finetune import main
    main(bits=4)
