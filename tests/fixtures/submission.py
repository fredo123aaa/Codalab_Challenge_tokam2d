"""Deterministic fixture submission for pipeline tests, not a trained model."""
import os

import torch

from tokam2d_utils import TokamDataset


class FixtureModel:
    def eval(self):
        return self

    def __call__(self, images):
        mode = os.environ['TOKAM_SMOKE_MODE']
        predictions = []
        for image in images:
            assert image.shape == (1, 8, 8)
            assert image.min() >= 2  # Training frames use a different value.
            if mode == 'empty':
                boxes = torch.empty((0, 4))
                scores = torch.empty(0)
            else:
                box = [1., 1., 5., 5.] if mode == 'perfect' else [6., 6., 7., 7.]
                boxes = torch.tensor([box])
                scores = torch.tensor([0.9])
            predictions.append({'boxes': boxes, 'scores': scores})
        return predictions


def train_model(training_dir):
    assert training_dir.name == 'train'
    assert {p.name for p in training_dir.iterdir()} == {'blob_i.h5', 'blob_i.xml'}
    dataset = TokamDataset(training_dir)
    assert len(dataset) == 2
    assert set(dataset.idx_to_frame) == {'blob_i-1', 'blob_i-2'}
    for image, target in dataset:
        assert torch.all(image == 1)
        assert target['boxes'].shape == (1, 4)
        assert target['labels'].tolist() == [1]
    return FixtureModel()
