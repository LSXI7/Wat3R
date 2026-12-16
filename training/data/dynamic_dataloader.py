# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Callable, Optional

from hydra.utils import instantiate
import random
import numpy as np
from torch.utils.data import DataLoader, DistributedSampler, Sampler
from abc import ABC
import torch.distributed as dist
from .worker_fn import get_worker_init_fn
import logging


class DynamicTorchDataset(ABC):
    def __init__(
            self,
            dataset: dict,
            common_config: dict,
            num_workers: int,
            shuffle: bool,
            pin_memory: bool,
            drop_last: bool = True,
            collate_fn: Optional[Callable] = None,
            worker_init_fn: Optional[Callable] = None,
            persistent_workers: bool = False,
            seed: int = 42,
            max_img_per_gpu: int = 48,
    ) -> None:
        self.dataset_config = dataset
        self.common_config = common_config
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.pin_memory = pin_memory
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.worker_init_fn = worker_init_fn
        self.persistent_workers = persistent_workers
        self.seed = seed
        self.max_img_per_gpu = max_img_per_gpu

        # Instantiate the dataset
        self.dataset = instantiate(dataset, common_config=common_config, _recursive_=False)

        # Extract aspect ratio and image number ranges from the configuration
        self.aspect_ratio_range = common_config.augs.aspects  # e.g., [0.5, 1.0]
        self.image_num_range = common_config.img_nums  # e.g., [2, 24]
        # self.no_label_data_probability = common_config.no_label_data_probability  # e.g.,0.5
        # self.only_depth_label_dataset_probability = common_config.only_depth_label_dataset_probability
        self.no_label_data_probability = 0.  # e.g.,0.5
        self.only_depth_label_dataset_probability = 0.

        # Validate the aspect ratio and image number ranges
        if len(self.aspect_ratio_range) != 2 or self.aspect_ratio_range[0] > self.aspect_ratio_range[1]:
            raise ValueError(f"aspect_ratio_range must be [min, max] with min <= max, got {self.aspect_ratio_range}")
        if len(self.image_num_range) != 2 or self.image_num_range[0] < 1 or self.image_num_range[0] > \
                self.image_num_range[1]:
            raise ValueError(f"image_num_range must be [min, max] with 1 <= min <= max, got {self.image_num_range}")

        # Create samplers
        self.sampler = DynamicDistributedSampler(self.dataset, seed=seed, shuffle=shuffle)
        self.datasets_has_no_label_dataset = False
        no_label_dataset_config = {
            'datasets_has_no_label_dataset': False
        }
        self.datasets_has_only_depth_label_dataset = False
        only_depth_label_dataset_config = {
            'datasets_has_only_depth_label_dataset': False
        }

        for i, ds in enumerate(self.dataset.base_dataset.datasets):
            if hasattr(ds, "no_label_dataset"):
                self.no_label_data_probability = common_config.no_label_data_probability  # e.g.,0.5
                assert ds.no_label_dataset is True, f'{ds} no_label_dataset is not init correct'
                assert 0 < self.no_label_data_probability < 1, \
                    f"no_label_data_probability must be in (0,1), got {self.no_label_data_probability}"
                # assert i == 0, print(f'lazy code, please put no label dataset in first place, but got {i + 1} place')
                no_label_dataset_config = {
                    'datasets_has_no_label_dataset': True,
                    'number_of_no_label_dataset': i,
                    'nums_no_label_dataset': len(ds),
                    'no_label_data_probability': self.no_label_data_probability,
                }

            if hasattr(ds, "only_depth_label_dataset"):
                self.only_depth_label_dataset_probability = common_config.only_depth_label_dataset_probability

                assert ds.only_depth_label_dataset is True, f'{ds} only_depth_label_dataset is not init correct'
                assert 0 < self.only_depth_label_dataset_probability < 1, \
                    f"only_depth_label_dataset_probability must be in (0,1), got {self.only_depth_label_dataset_probability}"
                # assert i == 1, print(f'lazy code, please put no label dataset in first place, but got {i + 1} place')

                only_depth_label_dataset_config = {
                    'datasets_has_only_depth_label_dataset': True,
                    'number_of_only_depth_label_dataset': i,
                    'nums_only_depth_label_dataset': len(ds),
                    'only_depth_label_dataset_probability': self.only_depth_label_dataset_probability,
                }
        if not dist.is_initialized() or dist.get_rank() == 0:
            logging.info(f'no_label_dataset_config: {no_label_dataset_config}')
            logging.info(f'only_depth_label_dataset_config: {only_depth_label_dataset_config}')
        self.batch_sampler = DynamicBatchSampler(
            self.sampler,
            self.aspect_ratio_range,
            self.image_num_range,
            seed=seed,
            max_img_per_gpu=max_img_per_gpu,
            no_label_dataset_config=no_label_dataset_config,
            only_depth_label_dataset_config=only_depth_label_dataset_config,
        )

    def get_loader(self, epoch, *, train_step=0, start_unlabel=None):
        logging.info(f"Building dynamic dataloader with epoch: {epoch}")

        # Set the epoch for the sampler
        self.sampler.set_epoch(epoch)
        self.batch_sampler.set_unlabeled_schedule(train_step, start_unlabel)
        if hasattr(self.dataset, "epoch"):
            self.dataset.epoch = epoch
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

        # Create and return the dataloader
        return DataLoader(
            self.dataset,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            batch_sampler=self.batch_sampler,
            collate_fn=self.collate_fn,
            persistent_workers=self.persistent_workers,
            worker_init_fn=get_worker_init_fn(
                seed=self.seed,
                num_workers=self.num_workers,
                epoch=epoch,
                worker_init_fn=self.worker_init_fn,
            ),
        )


class DynamicBatchSampler(Sampler):
    """
    A custom batch sampler that dynamically adjusts batch size, aspect ratio, and image number
    for each sample. Batches within a sample share the same aspect ratio and image number.
    """

    def __init__(self,
                 sampler,
                 aspect_ratio_range,
                 image_num_range,
                 epoch=0,
                 seed=42,
                 max_img_per_gpu=48,
                 no_label_dataset_config=None,
                 only_depth_label_dataset_config=None,
                 ):
        """
        Initializes the dynamic batch sampler.

        Args:
            sampler: Instance of DynamicDistributedSampler.
            aspect_ratio_range: List containing [min_aspect_ratio, max_aspect_ratio].
            image_num_range: List containing [min_images, max_images] per sample.
            epoch: Current epoch number.
            seed: Random seed for reproducibility.
            max_img_per_gpu: Maximum number of images to fit in GPU memory.
        """
        self.sampler = sampler
        self.aspect_ratio_range = aspect_ratio_range
        self.image_num_range = image_num_range
        self.rng = random.Random()

        ########################################
        self.no_label_dataset_config = no_label_dataset_config
        self.only_depth_label_dataset_config = only_depth_label_dataset_config
        self.cfg_no = no_label_dataset_config or {'datasets_has_no_label_dataset': False}
        self.cfg_only = only_depth_label_dataset_config or {'datasets_has_only_depth_label_dataset': False}
        self.p_no = float(self.cfg_no.get('no_label_data_probability', 0.0)) \
            if self.cfg_no.get('datasets_has_no_label_dataset', False) else 0.0
        self.p_only = float(self.cfg_only.get('only_depth_label_dataset_probability', 0.0)) \
            if self.cfg_only.get('datasets_has_only_depth_label_dataset', False) else 0.0

        if self.p_no + self.p_only > 1.0:
            raise ValueError(
                f"no-label and only-depth probabilities must sum to <= 1, got {self.p_no + self.p_only}"
            )
        self.p_norm = max(0.0, 1.0 - self.p_no - self.p_only)
        # A sampling probability alone must never start semi-supervised training.
        self.first_unlabeled_batch = None
        logging.info(f'\nno-label data probability {self.p_no}, \n'
                     f'only-depth data probability {self.p_only},\n'
                     f'normal data probability {self.p_norm}\n'
                     )
        ########################################
        # print('\n\n\n\n\n\nn_first', n_first, '\n\n\n\n\n')

        # Uniformly sample from the range of possible image numbers
        # For any image number, the weight is 1.0 (uniform sampling). You can set any different weights here.
        self.image_num_weights = {num_images: 1.0 for num_images in range(image_num_range[0], image_num_range[1] + 1)}

        # Possible image numbers, e.g., [2, 3, 4, ..., 24]
        self.possible_nums = np.array([n for n in self.image_num_weights.keys()
                                       if self.image_num_range[0] <= n <= self.image_num_range[1]])

        # Normalize weights for sampling
        weights = [self.image_num_weights[n] for n in self.possible_nums]
        self.normalized_weights = np.array(weights) / sum(weights)

        # Maximum image number per GPU
        self.max_img_per_gpu = max_img_per_gpu

        # Set the epoch for the sampler
        self.set_epoch(epoch + seed)

    def set_unlabeled_schedule(self, train_step: int, start_unlabel: Optional[int]):
        """Configure the next iterator before DataLoader starts prefetching."""
        self.first_unlabeled_batch = (
            None if start_unlabel is None else max(0, start_unlabel - train_step)
        )

    def _decide_group_tag(self) -> str:
        """Sample one dataset group tag for the next dynamic batch."""
        has_no = self.cfg_no.get('datasets_has_no_label_dataset', False)
        has_only = self.cfg_only.get('datasets_has_only_depth_label_dataset', False)

        if not has_no and not has_only:
            return 'normal'

        u = self.rng.random()
        if has_no and u < self.p_no:
            return 'no_label'
        if has_only and u < self.p_no + self.p_only:
            return 'only_depth'
        if self.p_norm > 0.0:
            return 'normal'
        return 'no_label' if has_no else 'only_depth'

    def set_epoch(self, epoch):
        """
        Sets the epoch for this sampler, affecting the random sequence.

        Args:
            epoch: The epoch number.
        """
        self.sampler.set_epoch(epoch)
        self.epoch = epoch
        self.rng.seed(epoch * 100)

    def __iter__(self):
        """
        Yields batches of samples with synchronized dynamic parameters.

        Returns:
            Iterator yielding batches of indices with associated parameters.
        """
        sampler_iterator = iter(self.sampler)
        first_unlabeled_batch = self.first_unlabeled_batch
        batch_index = 0

        while True:
            try:
                # Sample random image number and aspect ratio
                random_image_num = int(np.random.choice(self.possible_nums, p=self.normalized_weights))
                random_aspect_ratio = round(self.rng.uniform(self.aspect_ratio_range[0], self.aspect_ratio_range[1]), 2)

                # Update sampler parameters
                self.sampler.update_parameters(
                    aspect_ratio=random_aspect_ratio,
                    image_num=random_image_num
                )

                # Calculate batch size based on max images per GPU and current image number
                batch_size = self.max_img_per_gpu / random_image_num
                batch_size = np.floor(batch_size).astype(int)
                batch_size = max(1, batch_size)  # Ensure batch size is at least 1

                # Collect samples for the current batch
                current_batch = []
                if first_unlabeled_batch is not None and batch_index >= first_unlabeled_batch:
                    group_tag = self._decide_group_tag()
                else:
                    group_tag = 'normal'

                for _ in range(batch_size):
                    try:
                        item = next(sampler_iterator)  # item is (idx, aspect_ratio, image_num)
                        item = item + (group_tag,)
                        current_batch.append(item)
                    except StopIteration:
                        break

                if not current_batch:
                    break  # No more data to yield

                yield current_batch
                batch_index += 1

            except StopIteration:
                break  # End of sampler's iterator

    def __len__(self):
        # Return a large dummy length
        return 1000000


class DynamicDistributedSampler(DistributedSampler):
    """
    Extends PyTorch's DistributedSampler to include dynamic aspect_ratio and image_num
    parameters, which can be passed into the dataset's __getitem__ method.
    """

    def __init__(
            self,
            dataset,
            num_replicas: Optional[int] = None,
            rank: Optional[int] = None,
            shuffle: bool = False,
            seed: int = 0,
            drop_last: bool = False,
    ):
        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last
        )
        self.aspect_ratio = None
        self.image_num = None

    def __iter__(self):
        """
        Yields a sequence of (index, image_num, aspect_ratio).
        Relies on the parent class's logic for shuffling/distributing
        the indices across replicas, then attaches extra parameters.
        """
        indices_iter = super().__iter__()

        for idx in indices_iter:
            yield (idx, self.image_num, self.aspect_ratio,)

    def update_parameters(self, aspect_ratio, image_num):
        """
        Updates dynamic parameters for each new epoch or iteration.

        Args:
            aspect_ratio: The aspect ratio to set.
            image_num: The number of images to set.
        """
        self.aspect_ratio = aspect_ratio
        self.image_num = image_num
