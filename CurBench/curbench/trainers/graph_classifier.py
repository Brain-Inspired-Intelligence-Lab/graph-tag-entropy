import os
import time
import torch
import torch_geometric as pyg
from tqdm import tqdm

from ..datasets.graph import get_dataset, get_metric
from ..backbones.graph import get_net
from ..utils import set_random, create_log_dir, get_logger
from ..utils import save_curve, save_confusion_matrix, save_history_csv



class GraphClassifier():
    def __init__(self, data_name, net_name, gpu_index, num_epochs, random_seed, algorithm_name,
                 data_prepare, model_prepare, data_curriculum, model_curriculum, loss_curriculum):
        self.random_seed = random_seed
        self.data_prepare = data_prepare
        self.model_prepare = model_prepare
        self.data_curriculum = data_curriculum
        self.model_curriculum = model_curriculum
        self.loss_curriculum = loss_curriculum

        set_random(self.random_seed)
        self._init_dataloader(data_name)
        self._init_model(net_name, gpu_index, num_epochs)
        self._init_logger(algorithm_name, data_name, net_name, num_epochs, random_seed)


    def _init_dataloader(self, data_name):
        # standard:  'nci1'
        # noise:     'nci1-noise-0.4',
        self.dataset, train_dataset, valid_dataset, test_dataset = get_dataset(data_name) # data format is a class: to shuffle and split
        self.metric, self.metric_name = get_metric(data_name)

        self.batch_size = int(os.getenv('CURBENCH_BATCH_SIZE', '50'))
        self.num_workers = int(os.getenv('CURBENCH_NUM_WORKERS', '4'))
        self.pin_memory = os.getenv('CURBENCH_PIN_MEMORY', '1').lower() in ('1', 'true', 'yes', 'on')
        self.train_loader = pyg.loader.DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True, pin_memory=self.pin_memory, num_workers=self.num_workers)
        self.valid_loader = pyg.loader.DataLoader(
            valid_dataset, batch_size=self.batch_size, shuffle=False, pin_memory=self.pin_memory, num_workers=self.num_workers)
        self.test_loader = pyg.loader.DataLoader(
            test_dataset, batch_size=self.batch_size, shuffle=False, pin_memory=self.pin_memory, num_workers=self.num_workers)

        self.data_prepare(self.train_loader)                            # curriculum part


    def _init_model(self, net_name, gpu_index, num_epochs):
        self.net = get_net(net_name, self.dataset)
        self.device = torch.device('cuda:%d' % (gpu_index) \
            if torch.cuda.is_available() else 'cpu')
        self.net.to(self.device)

        self.epochs = num_epochs
        self.criterion = torch.nn.CrossEntropyLoss(reduction='none')
        default_lr = 0.001 if self.dataset.name in ['ogbg-molhiv', 'mutag'] else 0.01
        self.learning_rate = float(os.getenv('CURBENCH_GRAPH_LR', str(default_lr)))

        self.weight_decay = float(os.getenv('CURBENCH_WEIGHT_DECAY', '0.0'))
        self.optimizer = torch.optim.Adam(
            self.net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        self.scheduler_name = os.getenv('CURBENCH_LR_SCHEDULER', 'constant').lower()
        self.cosine_eta_min = float(os.getenv('CURBENCH_COSINE_ETA_MIN', '1e-6'))
        self.warmup_epochs = int(os.getenv('CURBENCH_WARMUP_EPOCHS', '0'))
        if self.scheduler_name == 'cosine':
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=num_epochs,
                eta_min=self.cosine_eta_min,
            )
        else:
            if self.warmup_epochs > 0:
                self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                    self.optimizer,
                    lr_lambda=lambda epoch: min(1.0, float(epoch + 1) / float(self.warmup_epochs)),
                )
            else:
                self.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)

        self.model_prepare(self.net, self.device, self.epochs,          # curriculum part
            self.criterion, self.optimizer, self.lr_scheduler)


    def _init_logger(self, algorithm_name, data_name,
                     net_name, num_epochs, random_seed):
        self.log_interval = 1
        self.cm_dir = 'confusion_matrices'
        log_info = '%s-%s-%s-%d-%d' % (
            algorithm_name, data_name, net_name, num_epochs, random_seed)
        self.log_dir = create_log_dir(log_info)
        os.makedirs(os.path.join(self.log_dir, self.cm_dir), exist_ok=True)
        self.logger = get_logger(os.path.join(self.log_dir, 'train.log'), algorithm_name)
        self.logger.info(
            'Run Config | algorithm=%s | data=%s | net=%s | epochs=%d | seed=%d | batch_size=%d | num_workers=%d | pin_memory=%s'
            % (algorithm_name, data_name, net_name, num_epochs, random_seed, self.batch_size, self.num_workers, str(self.pin_memory))
        )
        self.logger.info(
            'Optimizer   | lr=%.8f | weight_decay=%.8f | scheduler=%s | cosine_eta_min=%.8f | warmup_epochs=%d'
            % (self.learning_rate, self.weight_decay, self.scheduler_name, self.cosine_eta_min, self.warmup_epochs)
        )
        env_hparams = {k: v for k, v in os.environ.items() if k.startswith('CURBENCH_')}
        if env_hparams:
            for key in sorted(env_hparams):
                self.logger.info('Env %s=%s' % (key, env_hparams[key]))
        self.history = {
            'epoch': [],
            'train_loss': [], 'valid_loss': [],
            'train_metric': [], 'valid_metric': [],
        }


    def _train(self):
        best_metric = 0.0
        for epoch in range(self.epochs):
            t = time.time()
            total = 0
            train_loss = 0.0
            predicts, targets = [], []

            loader = self.data_curriculum()                             # curriculum part
            net = self.model_curriculum()                               # curriculum part

            net.train()
            for data in tqdm(loader):
                inputs = data.to(self.device)
                labels = data.y.view(-1).to(self.device)
                indices = data.i.to(self.device)
                if len(indices) <= 1: continue # for batch norm

                self.optimizer.zero_grad()
                outputs = net(inputs)
                loss = self.loss_curriculum(outputs, labels, indices)   # curriculum part
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item() * data.num_graphs
                total += data.num_graphs
                predicts += outputs.softmax(dim=1).tolist() if self.dataset.name == 'ogbg-molhiv' \
                            else outputs.argmax(dim=1).tolist()
                targets += labels.tolist()

            self.lr_scheduler.step()
            train_metric = self.metric(torch.tensor(predicts), torch.tensor(targets),
                           task="multiclass", num_classes=self.dataset.num_classes).item()
            self.logger.info(
                '[%3d]  Train Data = %6d  Train %s = %.4f  Loss = %.4f  Time = %.2fs'
                % (epoch + 1, total, self.metric_name, train_metric, train_loss / total, time.time() - t))

            if (epoch + 1) % self.log_interval == 0:
                valid_loss, valid_metric, valid_preds, valid_targets = self._evaluate_loader(self.valid_loader, return_predictions=True)

                self.history['epoch'].append(epoch + 1)
                self.history['train_loss'].append(train_loss / total)
                self.history['valid_loss'].append(valid_loss)
                self.history['train_metric'].append(train_metric)
                self.history['valid_metric'].append(valid_metric)

                save_confusion_matrix(
                    self.log_dir,
                    valid_targets,
                    valid_preds,
                    self.dataset.num_classes,
                    os.path.join(self.cm_dir, 'valid_epoch_%03d.png' % (epoch + 1)),
                    dpi=80,
                )

                if valid_metric > best_metric:
                    best_metric = valid_metric
                    torch.save(net.state_dict(), os.path.join(self.log_dir, 'net.pkl'))
                self.logger.info(
                    '[%3d]  Valid Data = %6d  Valid %s = %.4f  Best Valid %s = %.4f'
                    % (epoch + 1, len(self.valid_loader.dataset), self.metric_name, valid_metric, self.metric_name, best_metric))


    def _evaluate_loader(self, loader, return_predictions=True):
        metric_inputs, class_predictions, targets = [], [], []
        total = 0
        total_loss = 0.0

        self.net.eval()
        with torch.no_grad():
            for data in tqdm(loader):
                inputs = data.to(self.device)
                labels = data.y.view(-1).to(self.device)

                outputs = self.net(inputs)
                loss = self.criterion(outputs, labels).mean()
                if self.dataset.name == 'ogbg-molhiv':
                    metric_inputs += outputs.softmax(dim=1).tolist()
                    class_predictions += outputs.argmax(dim=1).tolist()
                else:
                    pred = outputs.argmax(dim=1).tolist()
                    metric_inputs += pred
                    class_predictions += pred
                targets += labels.tolist()

                total += data.num_graphs
                total_loss += loss.item() * data.num_graphs

        metric = self.metric(torch.tensor(metric_inputs), torch.tensor(targets),
                             task="multiclass", num_classes=self.dataset.num_classes).item()
        avg_loss = total_loss / total
        if return_predictions:
            return avg_loss, metric, class_predictions, targets
        return avg_loss, metric, None, None


    def _valid(self, loader):
        _, metric, _, _ = self._evaluate_loader(loader, return_predictions=False)
        return metric


    def fit(self):
        set_random(self.random_seed)
        starttime = time.time()
        self._train()
        endtime = time.time()
        self.logger.info("Training Time = %ds" % (endtime - starttime))
        self.logger.info("Training Mem  = %dB" % (torch.cuda.max_memory_allocated(self.device)))


    def evaluate(self, net_dir=None):
        self._load_best_net(net_dir)
        train_loss, train_metric, train_preds, train_targets = self._evaluate_loader(self.train_loader, return_predictions=True)
        valid_loss, valid_metric, valid_preds, valid_targets = self._evaluate_loader(self.valid_loader, return_predictions=True)
        test_loss, test_metric, test_preds, test_targets = self._evaluate_loader(self.test_loader, return_predictions=True)

        save_history_csv(self.log_dir, self.history)
        save_curve(
            self.log_dir,
            self.history['epoch'],
            {'train': self.history['train_loss'], 'valid': self.history['valid_loss']},
            'Loss Curve',
            'Loss',
            'loss_curve.png',
            dpi=100,
        )
        save_curve(
            self.log_dir,
            self.history['epoch'],
            {'train': self.history['train_metric'], 'valid': self.history['valid_metric']},
            '%s Curve' % self.metric_name,
            self.metric_name,
            'metric_curve.png',
            dpi=100,
        )
        save_confusion_matrix(self.log_dir, train_targets, train_preds, self.dataset.num_classes, 'confusion_matrix_train.png', dpi=80)
        save_confusion_matrix(self.log_dir, valid_targets, valid_preds, self.dataset.num_classes, 'confusion_matrix_valid.png', dpi=80)
        save_confusion_matrix(self.log_dir, test_targets, test_preds, self.dataset.num_classes, 'confusion_matrix_test.png', dpi=80)

        self.logger.info('Valid Data = %6d  Best Valid %s = %.4f' % (len(self.valid_loader.dataset), self.metric_name, valid_metric))
        self.logger.info('Test Data  = %6d  Final Test %s = %.4f' % (len(self.test_loader.dataset), self.metric_name, test_metric))
        self.logger.info('Final Train Loss = %.4f  %s = %.4f' % (train_loss, self.metric_name, train_metric))
        self.logger.info('Final Valid Loss = %.4f  %s = %.4f' % (valid_loss, self.metric_name, valid_metric))
        self.logger.info('Final Test  Loss = %.4f  %s = %.4f' % (test_loss, self.metric_name, test_metric))
        return test_metric


    def export(self, net_dir=None):
        self._load_best_net(net_dir)
        return self.net


    def _load_best_net(self, net_dir):
        if net_dir is None: net_dir = self.log_dir
        net_file = os.path.join(net_dir, 'net.pkl')
        assert os.path.exists(net_file), 'Assert Error: the net file does not exist'
        self.net.load_state_dict(torch.load(net_file))
