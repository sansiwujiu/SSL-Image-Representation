import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import logging
import torch
from torch.utils.data import DataLoader
from utils.dataset import load_config
from utils.reconstruction_training import run_pretrain

class TrainingIntegrationTests(unittest.TestCase):
    def test_three_methods_export_loadable_checkpoints(self):
        images = torch.rand(4, 1, 28, 28)
        dataset = [(x, 0) for x in images]
        for method in ('ae', 'dae', 'masked_ae'):
            with self.subTest(method=method), TemporaryDirectory(dir=Path.cwd()) as directory:
                config = load_config()
                config['outputs'] = {'checkpoints_dir': directory + '/weights', 'results_dir': directory + '/results'}
                settings = dict(method=method, seed=42, epochs=1, batch_size=2, lr=.001,
                                device='cpu', split_file=None, embedding_dim=128)
                with patch('utils.reconstruction_training.load_split_manifest', return_value={'train_indices':[0,1], 'validation_indices':[2,3]}), patch('utils.reconstruction_training.build_pretrain_loader', return_value=DataLoader(images[:2], batch_size=2)), patch('utils.reconstruction_training.load_fashion_mnist', return_value=dataset):
                    result = run_pretrain(config, settings, logging.getLogger('test'))
                state = torch.load(result['checkpoint'], weights_only=True)
                self.assertEqual(state['method'], method)
                self.assertIn('label_ratio', state)
                self.assertIsNone(state['label_ratio'])
                self.assertFalse(Path(result['checkpoint']).is_absolute())
                self.assertNotIn('\\', result['checkpoint'])
                self.assertEqual(state['epoch'], 1)
                self.assertEqual(state['config']['pretrain']['epochs'], 1)
                self.assertTrue(list(Path(directory).rglob('reconstruction.png')))
                self.assertTrue(list(Path(directory).rglob('history.csv')))
                self.assertGreater(result['train_seconds'], 0)

if __name__ == '__main__':
    unittest.main()
